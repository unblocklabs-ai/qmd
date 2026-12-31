/**
 * db.test.ts - openDatabase configuration
 */

import { describe, test, expect, afterEach } from "vitest";
import { openDatabase, openReadOnlyDatabase } from "../src/db.js";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

const DEFAULT_BUSY_TIMEOUT_MS = 120_000;

function readBusyTimeout(db: ReturnType<typeof openDatabase>): number {
  const row = db.prepare("PRAGMA busy_timeout").get() as Record<string, number>;
  const value = Object.values(row)[0];
  return typeof value === "number" ? value : Number(value);
}

function readSynchronous(db: ReturnType<typeof openDatabase>): number {
  const row = db.prepare("PRAGMA synchronous").get() as Record<string, number>;
  const value = Object.values(row)[0];
  return typeof value === "number" ? value : Number(value);
}

describe("openDatabase", () => {
  const originalEnv = process.env.QMD_SQLITE_BUSY_TIMEOUT;
  const originalBusyMsEnv = process.env.QMD_SQLITE_BUSY_TIMEOUT_MS;
  const originalSyncEnv = process.env.QMD_SQLITE_SYNCHRONOUS;
  afterEach(() => {
    if (originalEnv === undefined) delete process.env.QMD_SQLITE_BUSY_TIMEOUT;
    else process.env.QMD_SQLITE_BUSY_TIMEOUT = originalEnv;
    if (originalBusyMsEnv === undefined) delete process.env.QMD_SQLITE_BUSY_TIMEOUT_MS;
    else process.env.QMD_SQLITE_BUSY_TIMEOUT_MS = originalBusyMsEnv;
    if (originalSyncEnv === undefined) delete process.env.QMD_SQLITE_SYNCHRONOUS;
    else process.env.QMD_SQLITE_SYNCHRONOUS = originalSyncEnv;
  });

  test("sets the default busy_timeout so concurrent writers wait for the lock", () => {
    delete process.env.QMD_SQLITE_BUSY_TIMEOUT;
    const db = openDatabase(":memory:");
    try {
      expect(readBusyTimeout(db)).toBe(DEFAULT_BUSY_TIMEOUT_MS);
    } finally {
      db.close();
    }
  });

  test("applies the busy_timeout to each independently opened connection", async () => {
    delete process.env.QMD_SQLITE_BUSY_TIMEOUT;
    const dir = await mkdtemp(join(tmpdir(), "qmd-busy-"));
    const dbPath = join(dir, "shared.sqlite");
    try {
      const a = openDatabase(dbPath);
      const b = openDatabase(dbPath);
      try {
        expect(readBusyTimeout(a)).toBe(DEFAULT_BUSY_TIMEOUT_MS);
        expect(readBusyTimeout(b)).toBe(DEFAULT_BUSY_TIMEOUT_MS);
      } finally {
        a.close();
        b.close();
      }
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  test("QMD_SQLITE_BUSY_TIMEOUT overrides the default", () => {
    process.env.QMD_SQLITE_BUSY_TIMEOUT = "750";
    const db = openDatabase(":memory:");
    try {
      expect(readBusyTimeout(db)).toBe(750);
    } finally {
      db.close();
    }
  });

  test("QMD_SQLITE_BUSY_TIMEOUT=0 restores fail-fast", () => {
    process.env.QMD_SQLITE_BUSY_TIMEOUT = "0";
    const db = openDatabase(":memory:");
    try {
      expect(readBusyTimeout(db)).toBe(0);
    } finally {
      db.close();
    }
  });

  test("ignores unparseable QMD_SQLITE_BUSY_TIMEOUT and falls back to the default", () => {
    process.env.QMD_SQLITE_BUSY_TIMEOUT = "not-a-number";
    const db = openDatabase(":memory:");
    try {
      expect(readBusyTimeout(db)).toBe(DEFAULT_BUSY_TIMEOUT_MS);
    } finally {
      db.close();
    }
  });

  test("SQLite honors the configured busy_timeout when another connection holds the write lock", async () => {
    const dir = await mkdtemp(join(tmpdir(), "qmd-busy-"));
    const dbPath = join(dir, "contention.sqlite");
    try {
      const setup = openDatabase(dbPath);
      setup.exec("PRAGMA journal_mode = WAL");
      setup.exec("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)");
      setup.close();

      const holder = openDatabase(dbPath);
      const waiter = openDatabase(dbPath);
      try {
        // The synchronous SQLite API blocks the thread while it waits for the
        // lock, so the test can't release the holder mid-wait. Shorten the
        // waiter's timeout so the test finishes quickly; openDatabase already
        // proved (above) that the default is the full 120_000ms.
        waiter.exec("PRAGMA busy_timeout = 250");

        holder.exec("BEGIN IMMEDIATE");
        holder.prepare("INSERT INTO t (v) VALUES ('holder')").run();

        const start = Date.now();
        let threw: unknown = null;
        try {
          waiter.exec("BEGIN IMMEDIATE");
        } catch (err) {
          threw = err;
        }
        const elapsed = Date.now() - start;

        expect(threw).toBeTruthy();
        expect(elapsed).toBeGreaterThanOrEqual(200);
        expect(elapsed).toBeLessThan(2000);

        holder.exec("ROLLBACK");
      } finally {
        holder.close();
        waiter.close();
      }
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });

  test("sets PRAGMA synchronous to NORMAL (1) by default and respects QMD_SQLITE_SYNCHRONOUS=FULL (2)", async () => {
    delete process.env.QMD_SQLITE_SYNCHRONOUS;
    const dir = await mkdtemp(join(tmpdir(), "qmd-sync-"));
    const dbPath = join(dir, "sync.sqlite");
    try {
      const defaultDb = openDatabase(dbPath);
      try {
        expect(readSynchronous(defaultDb)).toBe(1); // NORMAL
      } finally {
        defaultDb.close();
      }

      process.env.QMD_SQLITE_SYNCHRONOUS = "FULL";
      const fullEnvDb = openDatabase(dbPath);
      try {
        expect(readSynchronous(fullEnvDb)).toBe(2); // FULL
      } finally {
        fullEnvDb.close();
      }

      const explicitOverrideDb = openDatabase(dbPath, { synchronous: "NORMAL" });
      try {
        expect(readSynchronous(explicitOverrideDb)).toBe(1); // explicit call option overrides env
      } finally {
        explicitOverrideDb.close();
      }

      // Read-only connections must not run PRAGMA synchronous (even when QMD_SQLITE_SYNCHRONOUS=OFF).
      process.env.QMD_SQLITE_SYNCHRONOUS = "OFF";
      const roDb = openReadOnlyDatabase(dbPath);
      try {
        expect(readSynchronous(roDb)).not.toBe(0);
      } finally {
        roDb.close();
      }
    } finally {
      await rm(dir, { recursive: true, force: true });
    }
  });
});
