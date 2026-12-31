/**
 * db.ts - Cross-runtime SQLite compatibility layer
 *
 * Provides a unified Database export that works under both Bun (bun:sqlite)
 * and Node.js (better-sqlite3). The APIs are nearly identical — the main
 * difference is the import path.
 *
 * On macOS, Apple's system SQLite is compiled with SQLITE_OMIT_LOAD_EXTENSION,
 * which prevents loading native extensions like sqlite-vec. When running under
 * Bun we call Database.setCustomSQLite() to swap in Homebrew's full-featured
 * SQLite build before creating any database instances.
 */

import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import {
  resolveSqliteBusyTimeoutMs,
  resolveSqliteSynchronous,
  type SqliteSynchronousMode,
} from "./settings.js";

export const isBun = "Bun" in globalThis;

export type SQLiteValue = string | number | bigint | Buffer | Uint8Array | Float32Array | null;
type SQLiteParams = readonly SQLiteValue[];

type DatabaseConstructor = {
  new (path: string, options?: { readonly?: boolean }): Database;
  deserialize?: (data: Uint8Array, options?: { readonly?: boolean }) => SnapshotDatabase;
};
type LoadableSqliteDatabase = Pick<Database, "loadExtension">;

let _Database: DatabaseConstructor;
let _sqliteVecLoad: ((db: LoadableSqliteDatabase) => void) | null;

if (isBun) {
  // Dynamic string prevents tsc from resolving bun:sqlite on Node.js builds
  const bunSqlite = "bun:" + "sqlite";
  const BunDatabase = (await import(/* @vite-ignore */ bunSqlite)).Database;

  // See: https://bun.com/docs/runtime/sqlite#setcustomsqlite
  if (process.platform === "darwin") {
    const homebrewPaths = [
      "/opt/homebrew/opt/sqlite/lib/libsqlite3.dylib",  // Apple Silicon
      "/usr/local/opt/sqlite/lib/libsqlite3.dylib",     // Intel
    ];
    for (const p of homebrewPaths) {
      try {
        BunDatabase.setCustomSQLite(p);
        break;
      } catch {}
    }
  }

  _Database = BunDatabase;

  // setCustomSQLite may have silently failed — test that extensions actually work.
  try {
    const { getLoadablePath } = await import("sqlite-vec");
    const vecPath = getLoadablePath();
    const testDb = new BunDatabase(":memory:");
    testDb.loadExtension(vecPath);
    testDb.close();
    _sqliteVecLoad = (db: LoadableSqliteDatabase) => db.loadExtension(vecPath);
  } catch {
    // Vector search won't work, but BM25 and other operations are unaffected.
    _sqliteVecLoad = null;
  }
} else {
  // Dual-runtime: better-sqlite3 matches Database at runtime; published types do not share an interface with bun:sqlite.
  _Database = (await import("better-sqlite3")).default as DatabaseConstructor;
  const sqliteVec = await import("sqlite-vec");
  _sqliteVecLoad = (db: LoadableSqliteDatabase) => sqliteVec.load(db as Parameters<typeof sqliteVec.load>[0]);
}

function isBusyError(err: unknown): boolean {
  if (typeof err !== "object" || err === null) return false;
  const code = (err as { code?: unknown }).code;
  if (code === "SQLITE_BUSY" || code === "SQLITE_BUSY_SNAPSHOT") return true;
  const message = (err as { message?: unknown }).message;
  return typeof message === "string" && /database is locked|database is busy|SQLITE_BUSY/i.test(message);
}

function sleepSync(ms: number): void {
  Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, ms);
}

/**
 * Switch a connection to WAL, retrying on `SQLITE_BUSY` within the busy-timeout
 * budget. Unlike ordinary writes, migrating the journal needs a brief exclusive
 * lock and does NOT invoke the busy handler, so concurrent first-time opens of a
 * cold database throw "database is locked" even with `busy_timeout` set. Once the
 * database is already WAL the pragma is a cheap no-op that does not contend.
 */
function enableWal(db: Database, budgetMs: number): void {
  const deadline = Date.now() + Math.max(budgetMs, 0);
  for (let attempt = 0; ; attempt++) {
    try {
      db.exec("PRAGMA journal_mode = WAL");
      return;
    } catch (err) {
      if (!isBusyError(err) || Date.now() >= deadline) throw err;
      sleepSync(Math.min(5 + attempt, 25));
    }
  }
}

/**
 * Open a SQLite database. Works with both bun:sqlite and better-sqlite3.
 *
 * `bun:sqlite` and `better-sqlite3` both default `busy_timeout` to 0, so
 * concurrent writers throw `SQLITE_BUSY` instead of waiting. WAL improves
 * read-while-write concurrency but does not serialise writers. Setting the
 * timeout at connection open makes parallel processes (e.g. an `update` or
 * `query` racing a long `embed`, or a first-open schema migration racing any
 * routine command) queue at batch boundaries instead of failing on contact.
 *
 * WAL is enabled here too (with a bounded retry) so connection-level pragmas
 * live in one place and the cold-database journal migration survives concurrent
 * opens.
 *
 * Default 120_000 ms outlasts the worst-case batch commit on a multi-GB
 * index. Override with `QMD_SQLITE_BUSY_TIMEOUT` (value in milliseconds; `0`
 * restores the upstream fail-fast behaviour). See
 * https://bun.sh/docs/api/sqlite#busy-timeout.
 */
export interface OpenDatabaseOptions {
  /** Override SQLite PRAGMA synchronous mode (defaults to QMD_SQLITE_SYNCHRONOUS or NORMAL). */
  synchronous?: SqliteSynchronousMode;
}

export function openDatabase(path: string, options?: OpenDatabaseOptions): Database {
  const db = new _Database(path) as Database;
  const busyTimeoutMs = resolveSqliteBusyTimeoutMs();
  db.exec(`PRAGMA busy_timeout = ${busyTimeoutMs}`);
  enableWal(db, busyTimeoutMs);
  const syncMode = resolveSqliteSynchronous({ call: options?.synchronous });
  db.exec(`PRAGMA synchronous = ${syncMode}`);
  return db;
}

/** Use the writer's SQLite library for live WAL locks; do not change journal mode or synchronous mode. */
export function openReadOnlyDatabase(path: string): Database {
  const db = new _Database(path, { readonly: true }) as Database;
  db.exec(`PRAGMA busy_timeout = ${resolveSqliteBusyTimeoutMs()}`);
  return db;
}

type SnapshotDatabase = {
  exec(sql: string): void;
  prepare(sql: string): { all(...params: string[]): unknown[]; get(...params: string[]): unknown };
  close(): void;
};

export function openSnapshotDatabase(path: string, uri: URL, idle: boolean): SnapshotDatabase {
  if (isBun) {
    try {
      return new _Database(uri.href, { readonly: true });
    } catch {
      if (!idle) return new _Database(path, { readonly: true });
      // Linux Bun's bundled SQLite lacks SQLITE_USE_URI; deserialize the idle checkpointed
      // file in memory with WAL header bytes 18-19 switched to legacy mode so zero sidecars are created.
      const bytes = readFileSync(path);
      if (bytes.length >= 20 && bytes[18] === 2 && bytes[19] === 2) {
        bytes[18] = 1;
        bytes[19] = 1;
      }
      if (!_Database.deserialize) throw new Error("bun:sqlite Database.deserialize unavailable for read-only snapshot");
      return _Database.deserialize(bytes, { readonly: true });
    }
  }
  // Live WAL files may already be open in this process via better-sqlite3; reuse the same
  // SQLite library so closing the snapshot never drops another connection's POSIX locks on macOS.
  if (!idle) return new _Database(path, { readonly: true });
  // Idle checkpointed WAL files: node:sqlite honors ?immutable=1 so opening creates zero sidecars.
  const { DatabaseSync }: typeof import("node:sqlite") = createRequire(import.meta.url)("node:sqlite");
  return new DatabaseSync(uri.href, { readOnly: true });
}

/**
 * Common subset of the Database interface used throughout QMD.
 */
export interface Database {
  exec(sql: string): void;
  prepare(sql: string): Statement;
  loadExtension(path: string): void;
  // Both drivers return the wrapped function with variant methods attached
  // (better-sqlite3 and bun:sqlite each expose .immediate/.deferred/.exclusive).
  transaction<T extends (...args: SQLiteValue[]) => unknown>(fn: T): T & { immediate: T };
  close(): void;
}

interface Statement {
  run(...params: SQLiteValue[]): { changes: number; lastInsertRowid: number | bigint };
  get<T = unknown>(...params: SQLiteValue[]): T | undefined;
  all<T = unknown>(...params: SQLiteValue[]): T[];
  iterate<T = unknown>(...params: SQLiteValue[]): IterableIterator<T>;
}

/**
 * Load the sqlite-vec extension into a database.
 *
 * Throws with platform-specific fix instructions when the extension is
 * unavailable.
 */
export function loadSqliteVec(db: Database): void {
  if (!_sqliteVecLoad) {
    const hint = isBun && process.platform === "darwin"
      ? "On macOS with Bun, install Homebrew SQLite: brew install sqlite\n" +
        "Or install qmd with npm instead: npm install -g github:unblocklabs-ai/qmd"
      : "Ensure the sqlite-vec native module is installed correctly.";
    throw new Error(`sqlite-vec extension is unavailable. ${hint}`);
  }
  _sqliteVecLoad(db);
}
