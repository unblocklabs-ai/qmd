/**
 * sync/reconcile.ts — SourceSnapshot, CollectionReconciler, and ConfigHookFreeze.
 *
 * Core safety invariants:
 * - #3 / U2: Never deactivate documents when a collection root is missing,
 *   not a directory, or unreadable. Perform zero DB writes and surface an
 *   explicit `unavailable` status instead.
 * - Existing, accessible empty directories still return `status: "complete"`
 *   with `files: []` so legitimate deletions reconcile to 0 active documents.
 * - Individual file read errors keep the path in `seenPaths` so transient
 *   I/O errors never soft-delete live documents (#460).
 * - F9: Freeze the verified config snapshot and verify config integrity before
 *   each subsequent `update:` hook so mid-run mutations cannot inject hooks.
 */

import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { setImmediate as yieldToEventLoop } from "node:timers/promises";
import { glob } from "tinyglobby";
import type { Database } from "../db.js";
import type { CollectionConfig } from "../collections.js";
import { resolveChangeDetection, type ChangeDetectionMode } from "../settings.js";

export type SourceUnavailableReason = "root_missing" | "not_directory" | "unreadable";

export type SourceUnavailable = {
  collection: string;
  reason: SourceUnavailableReason;
  detail: string;
};

type SourceSnapshot =
  | {
      status: "complete";
      rootPath: string;
      files: string[];
    }
  | {
      status: "unavailable";
      rootPath: string;
      reason: SourceUnavailableReason;
      detail: string;
    };

export type ReindexProgress = {
  file: string;
  current: number;
  total: number;
};

type ReindexSkippedFile = {
  file: string;
  code: string;
};

export type ReindexResult = {
  indexed: number;
  updated: number;
  unchanged: number;
  removed: number;
  orphanedCleaned: number;
  skipped: number;
  skippedFiles: ReindexSkippedFile[];
  unavailable?: SourceUnavailable[];
};

const EXCLUDE_DIRS = ["node_modules", ".git", ".cache", "vendor", "dist", "build"];

/** Upper bound on files written per reindex transaction, independent of yield cadence. */
const MAX_REINDEX_WRITE_GROUP = 64;

/** Bump whenever normalizeContentForIndex or extractTitle semantics change. */
const NORMALIZER_VERSION = "v1";

/** Skip stat-only shortcut for files modified within this window to avoid same-second racy writes. */
const RACY_MTIME_GUARD_MS = 2000;

/** Maximum paths per batched SQL deactivation statement. */
const DEACTIVATE_BATCH_SIZE = 500;

function fsErrorCode(err: unknown): string {
  if (err && typeof err === "object" && "code" in err) {
    const code = (err as { code: unknown }).code;
    if (typeof code === "string" && code.length > 0) return code;
  }
  return "ERROR";
}

function classifyFsError(err: unknown, rootPath: string): { reason: SourceUnavailableReason; detail: string } {
  const code = fsErrorCode(err);
  const message = err instanceof Error ? err.message : String(err);
  if (code === "ENOENT") {
    return { reason: "root_missing", detail: `Collection root does not exist: ${rootPath}` };
  }
  if (code === "ENOTDIR") {
    return { reason: "not_directory", detail: `Collection root is not a directory: ${rootPath}` };
  }
  return { reason: "unreadable", detail: `Collection root is unreadable (${code}): ${message}` };
}

/**
 * Verify that a collection root exists, is a directory, and can be read before
 * any globbing or DB deactivation occurs.
 */
function probeCollectionRoot(rootPath: string): { ok: true } | { ok: false; reason: SourceUnavailableReason; detail: string } {
  let stat: ReturnType<typeof statSync>;
  try {
    stat = statSync(rootPath);
  } catch (err) {
    return { ok: false, ...classifyFsError(err, rootPath) };
  }

  if (!stat.isDirectory()) {
    return {
      ok: false,
      reason: "not_directory",
      detail: `Collection root is not a directory: ${rootPath}`,
    };
  }

  try {
    readdirSync(rootPath);
  } catch (err) {
    return { ok: false, ...classifyFsError(err, rootPath) };
  }

  return { ok: true };
}

/**
 * Capture a complete file list for a collection root, or return an explicit
 * `unavailable` snapshot when the root is missing, not a directory, or unreadable.
 *
 * An existing, accessible empty directory returns `{ status: "complete", files: [] }`.
 */
async function captureSourceSnapshot(
  rootPath: string,
  globPatterns: string[],
  ignorePatterns?: string[],
): Promise<SourceSnapshot> {
  const probe = probeCollectionRoot(rootPath);
  if (!probe.ok) {
    return {
      status: "unavailable",
      rootPath,
      reason: probe.reason,
      detail: probe.detail,
    };
  }

  const allIgnore = [
    ...EXCLUDE_DIRS.map(d => `**/${d}/**`),
    ...(ignorePatterns || []),
  ];

  let allFiles: string[];
  try {
    allFiles = await glob(globPatterns, {
      cwd: rootPath,
      expandDirectories: false,
      onlyFiles: true,
      followSymbolicLinks: false,
      dot: false,
      ignore: allIgnore,
    });
  } catch (err) {
    return {
      status: "unavailable",
      rootPath,
      ...classifyFsError(err, rootPath),
    };
  }

  // Filter hidden files/folders (dot: false handles top-level but not nested)
  const files = allFiles.filter(file => {
    const parts = file.split("/");
    return !parts.some(part => part.startsWith("."));
  });

  return {
    status: "complete",
    rootPath,
    files,
  };
}

export type ReconcileCollectionDeps = {
  db: Database;
  splitGlobMask: (mask: string) => string[];
  getStoreCollection: (db: Database, name: string) => { projected?: boolean } | null;
  getRealPath: (path: string) => string;
  resolvePath: (...parts: string[]) => string;
  normalizePathSeparators: (path: string) => string;
  isPathInsideDir: (dir: string, target: string) => boolean;
  normalizeContentForIndex: (content: string, filename: string) => string;
  hashContent: (content: string) => Promise<string>;
  extractTitle: (content: string, filename: string) => string;
  findOrMigrateLegacyDocument: (
    db: Database,
    collectionName: string,
    path: string,
    livePaths?: ReadonlySet<string>,
  ) => { id: number; hash: string; title: string } | null;
  updateDocumentTitle: (db: Database, id: number, title: string, now: string) => void;
  insertContent: (db: Database, hash: string, content: string, now: string) => void;
  updateDocument: (db: Database, id: number, title: string, hash: string, modifiedAt: string, body?: string) => void;
  insertDocument: (
    db: Database,
    collectionName: string,
    path: string,
    title: string,
    hash: string,
    createdAt: string,
    modifiedAt: string,
    body?: string,
  ) => number;
  bumpCollectionGeneration: (db: Database, collectionName: string, now: string) => void;
  getActiveDocumentPaths: (db: Database, collectionName: string) => string[];
  cleanupOrphanedContent: (db: Database) => number;
  cleanupOrphanedVectors?: (db: Database) => number;
};

export type ReconcileCollectionOptions = {
  ignorePatterns?: string[];
  onProgress?: (info: ReindexProgress) => void;
  /** Files per batch before yielding to the event loop (default 8; 0 disables). */
  yieldEveryFiles?: number;
  /** Filesystem change detection strategy: 'stat' (default) skips reading unchanged files; 'hash' always hashes. */
  changeDetection?: ChangeDetectionMode;
};

/**
 * Single source of truth for reconciling a filesystem collection into SQLite.
 * Shared by SDK `store.update()`, CLI `qmd update`, and CLI `qmd collection add`.
 */
export async function reconcileCollection(
  deps: ReconcileCollectionDeps,
  collectionPath: string,
  globPattern: string,
  collectionName: string,
  options?: ReconcileCollectionOptions,
): Promise<ReindexResult> {
  const { db } = deps;
  const initialCollection = deps.getStoreCollection(db, collectionName);
  if (initialCollection?.projected) {
    return { indexed: 0, updated: 0, unchanged: 0, removed: 0, orphanedCleaned: 0, skipped: 0, skippedFiles: [] };
  }

  const snapshot = await captureSourceSnapshot(
    collectionPath,
    deps.splitGlobMask(globPattern),
    options?.ignorePatterns,
  );
  if (snapshot.status === "unavailable") {
    // Invariant (#3, U2): perform ZERO DB writes when the collection root is unavailable.
    return {
      indexed: 0,
      updated: 0,
      unchanged: 0,
      removed: 0,
      orphanedCleaned: 0,
      skipped: 0,
      skippedFiles: [],
      unavailable: [{
        collection: collectionName,
        reason: snapshot.reason,
        detail: snapshot.detail,
      }],
    };
  }

  const now = new Date().toISOString();
  const scanStartedAtMs = Date.now();
  const changeDetection = resolveChangeDetection({ call: options?.changeDetection });
  const files = snapshot.files;
  const total = files.length;
  const rawYieldEvery = options?.yieldEveryFiles;
  const yieldEvery = rawYieldEvery === undefined ? 8 : (Number.isFinite(rawYieldEvery) ? Math.max(0, Math.floor(rawYieldEvery)) : 8);
  let indexed = 0, updated = 0, unchanged = 0, processed = 0;
  const skippedFiles: ReindexSkippedFile[] = [];
  const seenPaths = new Set<string>();
  // Literal paths of every file in this scan. Passed to the legacy-path
  // migration so it never adopts a row that still belongs to a live file.
  const livePaths = new Set(files.map(f => deps.normalizePathSeparators(f)));

  type ObservedDocRow = {
    id: number;
    path: string;
    size_bytes: number | null;
    mtime_ns: string | null;
    normalizer_version: string | null;
  };
  const existingObservations = new Map<string, ObservedDocRow>();
  if (changeDetection === "stat") {
    const rows = db.prepare(`
      SELECT d.id, d.path, fo.size_bytes, fo.mtime_ns, fo.normalizer_version
      FROM documents d
      LEFT JOIN file_observations fo ON fo.document_id = d.id
      WHERE d.collection = ? AND d.active = 1
    `).all<ObservedDocRow>(collectionName);
    for (const row of rows) {
      existingObservations.set(row.path, row);
    }
  }

  type FileObservation = { sizeBytes: number; mtimeNs: string };
  type ReadFile =
    | { relativeFile: string; skipped: true }
    | { relativeFile: string; empty: true }
    | { relativeFile: string; path: string; statUnchanged: true }
    | {
        relativeFile: string;
        path: string;
        content: string;
        hash: string;
        title: string;
        createdAt: string;
        modifiedAt: string;
        observation?: FileObservation;
      };

  const statBigInt = (filepath: string): { sizeBytes: number; mtimeNs: string; mtimeMs: number; birthtimeMs: number } | undefined => {
    try {
      const stat = statSync(filepath, { bigint: true });
      const sizeBytes = Number(stat.size);
      const mtimeNs = typeof stat.mtimeNs === "bigint" ? stat.mtimeNs.toString() : String(stat.mtimeMs);
      const mtimeMs = typeof stat.mtimeNs === "bigint" ? Number(stat.mtimeNs / 1_000_000n) : Number(stat.mtimeMs);
      const birthtimeMs = typeof stat.birthtimeNs === "bigint" ? Number(stat.birthtimeNs / 1_000_000n) : Number(stat.birthtimeMs);
      return { sizeBytes, mtimeNs, mtimeMs, birthtimeMs };
    } catch {
      return undefined;
    }
  };

  // Writes commit in bounded groups so a large yield cadence never buffers
  // thousands of files in one write transaction; groups never straddle a yield.
  const groupSize = yieldEvery > 0 ? Math.min(yieldEvery, MAX_REINDEX_WRITE_GROUP) : 8;
  let nextYieldAt = yieldEvery;
  let removed = 0;
  let orphanVectorsCleaned = false;
  try {
    for (let groupStart = 0; groupStart < files.length;) {
      if (yieldEvery > 0 && groupStart >= nextYieldAt) {
        await yieldToEventLoop();
        nextYieldAt = groupStart + yieldEvery;
      }
      const groupEnd = Math.min(files.length, groupStart + groupSize, yieldEvery > 0 ? nextYieldAt : Infinity);

      // Read, stat and hash outside SQLite, then apply the group's writes in one transaction.
      const group: ReadFile[] = [];
      let groupHasWrites = false;
      for (const relativeFile of files.slice(groupStart, groupEnd)) {
        const filepath = deps.getRealPath(deps.resolvePath(collectionPath, relativeFile));
        // Store the literal relative path so the filesystem path can always be
        // reconstructed as: resolve(collection.path, storedPath).
        // handelize() is NOT applied at index time — it is display-only.
        const path = deps.normalizePathSeparators(relativeFile);
        // Glob `../` segments, absolute patterns, and file symlinks can resolve
        // outside the collection root. Do not ingest those files, and do not mark
        // them seen so a previous escaped row is deactivated on this pass.
        if (!deps.isPathInsideDir(collectionPath, filepath)) {
          skippedFiles.push({ file: relativeFile, code: "OUTSIDE_COLLECTION" });
          group.push({ relativeFile, skipped: true });
          continue;
        }

        const preStat = statBigInt(filepath);
        if (changeDetection === "stat" && preStat !== undefined) {
          const observed = existingObservations.get(path);
          if (
            observed !== undefined
            && observed.size_bytes === preStat.sizeBytes
            && observed.mtime_ns === preStat.mtimeNs
            && observed.normalizer_version === NORMALIZER_VERSION
            && preStat.mtimeMs < scanStartedAtMs - RACY_MTIME_GUARD_MS
          ) {
            seenPaths.add(path);
            unchanged++;
            group.push({ relativeFile, path, statUnchanged: true });
            continue;
          }
        }

        let content: string;
        try {
          content = readFileSync(filepath, "utf-8");
        } catch (err) {
          // Skip files that can't be read (ETIMEDOUT on APFS compressed files,
          // EAGAIN on iCloud evicted files, EACCES, etc.) instead of aborting
          // the rest of the collection (#460). A previously indexed row stays seen.
          seenPaths.add(path);
          skippedFiles.push({ file: relativeFile, code: fsErrorCode(err) });
          group.push({ relativeFile, skipped: true });
          continue;
        }
        content = deps.normalizeContentForIndex(content, relativeFile);
        if (!content.trim()) {
          group.push({ relativeFile, empty: true });
          continue;
        }
        // A file removed after the read keeps its content; only its timestamps fall back.
        // Only persist a file_observations row when mtime is outside the racy-write guard window;
        // inside the window, leave observation absent so the next scan after settling re-hashes once.
        const fileStat = preStat ?? statBigInt(filepath);
        const canPersistObservation = fileStat !== undefined
          && fileStat.mtimeMs < scanStartedAtMs - RACY_MTIME_GUARD_MS;
        groupHasWrites = true;
        group.push({
          relativeFile,
          path,
          content,
          hash: await deps.hashContent(content),
          title: deps.extractTitle(content, relativeFile),
          createdAt: fileStat ? new Date(fileStat.birthtimeMs).toISOString() : now,
          modifiedAt: fileStat ? new Date(fileStat.mtimeMs).toISOString() : now,
          ...(canPersistObservation ? { observation: { sizeBytes: fileStat.sizeBytes, mtimeNs: fileStat.mtimeNs } } : {}),
        });
      }

      const live = deps.getStoreCollection(db, collectionName);
      if ((initialCollection && !live) || live?.projected) {
        return { indexed, updated, unchanged, removed: 0, orphanedCleaned: 0, skipped: skippedFiles.length, skippedFiles };
      }
      if (groupHasWrites) {
        const upsertObservation = db.prepare(`
          INSERT INTO file_observations (document_id, size_bytes, mtime_ns, normalizer_version)
          VALUES (?, ?, ?, ?)
          ON CONFLICT(document_id) DO UPDATE SET
            size_bytes = excluded.size_bytes,
            mtime_ns = excluded.mtime_ns,
            normalizer_version = excluded.normalizer_version
        `);
        const deleteObservation = db.prepare(`DELETE FROM file_observations WHERE document_id = ?`);
        db.transaction(() => {
          for (const file of group) {
            if ("skipped" in file || "empty" in file || "statUnchanged" in file) continue;
            const { path, content, hash, title, createdAt, modifiedAt, observation } = file;
            seenPaths.add(path);
            const existing = deps.findOrMigrateLegacyDocument(db, collectionName, path, livePaths);
            if (existing) {
              if (existing.hash === hash) {
                if (existing.title !== title) {
                  deps.updateDocumentTitle(db, existing.id, title, now);
                  updated++;
                } else {
                  unchanged++;
                }
              } else {
                deps.insertContent(db, hash, content, now);
                deps.updateDocument(db, existing.id, title, hash, modifiedAt, content);
                deps.bumpCollectionGeneration(db, collectionName, now);
                updated++;
              }
              if (observation) {
                upsertObservation.run(existing.id, observation.sizeBytes, observation.mtimeNs, NORMALIZER_VERSION);
              } else {
                deleteObservation.run(existing.id);
              }
            } else {
              indexed++;
              deps.insertContent(db, hash, content, now);
              const docId = deps.insertDocument(db, collectionName, path, title, hash, createdAt, modifiedAt, content);
              if (docId > 0) {
                if (observation) {
                  upsertObservation.run(docId, observation.sizeBytes, observation.mtimeNs, NORMALIZER_VERSION);
                } else {
                  deleteObservation.run(docId);
                }
              }
              deps.bumpCollectionGeneration(db, collectionName, now);
            }
          }
        }).immediate();
      }

      for (const file of group) {
        processed++;
        if ("empty" in file) continue;
        options?.onProgress?.({ file: file.relativeFile, current: processed, total });
      }
      groupStart = groupEnd;
    }

    // Re-probe the collection root right before deactivation in case it vanished
    // or became unreadable mid-scan (#3, U2).
    const postScanProbe = probeCollectionRoot(collectionPath);
    if (!postScanProbe.ok) {
      return {
        indexed,
        updated,
        unchanged,
        removed: 0,
        orphanedCleaned: 0,
        skipped: skippedFiles.length,
        skippedFiles,
        unavailable: [{
          collection: collectionName,
          reason: postScanProbe.reason,
          detail: postScanProbe.detail,
        }],
      };
    }

    // tinyglobby suppresses fdir directory read errors by default. Before
    // deactivating any missing path, verify its parent directory chain inside the
    // collection root is readable (ENOENT/ENOTDIR => genuinely deleted; EACCES/EIO
    // => unreadable subdirectory, preserve active documents instead of wiping).
    type DirStatus = { state: "readable" } | { state: "missing" } | { state: "unreadable"; code: string };
    const dirStatusCache = new Map<string, DirStatus>();
    const checkRelDir = (relDir: string): DirStatus => {
      const cached = dirStatusCache.get(relDir);
      if (cached) return cached;
      const absDir = deps.resolvePath(collectionPath, relDir);
      let result: DirStatus;
      try {
        const stat = statSync(absDir);
        if (!stat.isDirectory()) {
          result = { state: "missing" };
        } else {
          readdirSync(absDir);
          result = { state: "readable" };
        }
      } catch (err) {
        const code = fsErrorCode(err);
        if (code === "ENOENT" || code === "ENOTDIR") {
          result = { state: "missing" };
        } else {
          result = { state: "unreadable", code };
        }
      }
      dirStatusCache.set(relDir, result);
      return result;
    };

    const unreadableAncestorCode = (relFile: string): string | null => {
      const parts = relFile.split("/");
      if (parts.length <= 1) return null;
      let current = "";
      for (let i = 0; i < parts.length - 1; i++) {
        current = current ? `${current}/${parts[i]}` : parts[i]!;
        const status = checkRelDir(current);
        if (status.state === "unreadable") return status.code;
        if (status.state === "missing") return null;
      }
      return null;
    };

    // Deactivate documents that no longer exist (only reached on a complete snapshot).
    const allActive = deps.getActiveDocumentPaths(db, collectionName);
    const toDeactivate: string[] = [];
    for (const path of allActive) {
      if (!seenPaths.has(path)) {
        const unreadableCode = unreadableAncestorCode(path);
        if (unreadableCode !== null) {
          skippedFiles.push({ file: path, code: unreadableCode });
          continue;
        }
        toDeactivate.push(path);
      }
    }

    if (toDeactivate.length > 0) {
      const deactivateBatch = db.transaction(() => {
        let totalRemoved = 0;
        for (let i = 0; i < toDeactivate.length; i += DEACTIVATE_BATCH_SIZE) {
          const batch = toDeactivate.slice(i, i + DEACTIVATE_BATCH_SIZE);
          const placeholders = batch.map(() => "?").join(", ");
          db.prepare(`
            DELETE FROM file_observations
            WHERE document_id IN (
              SELECT id FROM documents
              WHERE collection = ? AND active = 1 AND path IN (${placeholders})
            )
          `).run(collectionName, ...batch);
          const res = db.prepare(`
            UPDATE documents
            SET active = 0
            WHERE collection = ? AND active = 1 AND path IN (${placeholders})
          `).run(collectionName, ...batch);
          totalRemoved += res.changes;
        }
        return totalRemoved;
      });
      removed = deactivateBatch.immediate();
    }

    if (updated > 0 || removed > 0) {
      deps.cleanupOrphanedVectors?.(db);
      orphanVectorsCleaned = true;
    }
    const orphanedCleaned = deps.cleanupOrphanedContent(db);
    if (removed) deps.bumpCollectionGeneration(db, collectionName, now);

    return { indexed, updated, unchanged, removed, orphanedCleaned, skipped: skippedFiles.length, skippedFiles };
  } finally {
    if (!orphanVectorsCleaned && (updated > 0 || removed > 0)) {
      try {
        deps.cleanupOrphanedVectors?.(db);
      } catch {
        // Best-effort cleanup on interrupted reindex must not mask the primary error.
      }
    }
  }
}

// =============================================================================
// Config Hook Freeze (F9)
// =============================================================================

export type ConfigHookFreeze = {
  configPath: string;
  config: CollectionConfig;
  rawFileHash: string | null;
  sensitiveDigest: string;
};

/** Compute SHA-256 of the raw config file bytes, or null when not backed by a file on disk. */
function hashConfigFileBytes(configPath: string): string | null {
  if (!configPath || configPath === "<inline>" || !existsSync(configPath)) {
    return null;
  }
  const bytes = readFileSync(configPath);
  return createHash("sha256").update(bytes).digest("hex");
}

/**
 * Freeze a trust-verified config snapshot so `qmd update` executes only the
 * verified `update:` commands and detects mid-run config tampering (F9).
 */
export function captureConfigHookFreeze(
  configPath: string,
  config: CollectionConfig,
  sensitiveDigest: string,
): ConfigHookFreeze {
  return {
    configPath,
    config,
    rawFileHash: hashConfigFileBytes(configPath),
    sensitiveDigest,
  };
}

/**
 * Verify that the config file bytes and trust-sensitive digest have not changed
 * since trust verification. Must be called before executing each update hook.
 */
export function verifyConfigHookFreeze(
  freeze: ConfigHookFreeze,
  computeCurrentSensitiveDigest: () => string,
): { ok: true } | { ok: false; reason: string } {
  const currentRawHash = hashConfigFileBytes(freeze.configPath);
  if (currentRawHash !== freeze.rawFileHash) {
    return {
      ok: false,
      reason: `Config file ${freeze.configPath} changed during update after trust verification`,
    };
  }
  const currentSensitiveDigest = computeCurrentSensitiveDigest();
  if (currentSensitiveDigest !== freeze.sensitiveDigest) {
    return {
      ok: false,
      reason: `Config trust digest for ${freeze.configPath} changed during update`,
    };
  }
  return { ok: true };
}
