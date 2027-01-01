import { afterEach, describe, expect, test } from "vitest";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { loadSqliteVec, openDatabase, openReadOnlyDatabase, type Database } from "../src/db.js";
import { EmbedError, QmdError } from "../src/errors.js";
import {
  LEDGER_SCHEMA_VERSION,
  assertSchemaVersionSupported,
  checkLedgerDrift,
  commitDocumentManifest,
  ensureEmbedSpace,
  ensureLedgerTables,
  findEmbedSpace,
  gcEmbeddingLedger,
  getDocumentAttemptCounts,
  getLedgerSchemaVersion,
  getServingManifestSpans,
  hasLedgerTables,
  migrateToEmbeddingLedger,
  pruneSupersededDimensionSpaces,
  recordDocumentManifestFailure,
  removePreMigrationBackup,
  scanLedgerSpaceVectors,
  spaceVecTableName,
  syncLegacyMirrorForSpace,
} from "../src/embedding/ledger.js";

const tempDirs: string[] = [];
const openDbs: Database[] = [];

async function makeTempDir(prefix: string): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), `qmd-phase4-ledger-${prefix}-`));
  tempDirs.push(dir);
  return dir;
}

function createV1BaseDb(path = ":memory:", options?: { loadVec?: boolean }): Database {
  const db = openDatabase(path);
  openDbs.push(db);
  if (options?.loadVec !== false) {
    loadSqliteVec(db);
  }
  db.exec("PRAGMA foreign_keys = ON");
  db.exec("PRAGMA user_version = 1");

  db.exec(`
    CREATE TABLE content (
      hash TEXT PRIMARY KEY,
      doc TEXT NOT NULL,
      created_at TEXT NOT NULL,
      byte_length INTEGER
    )
  `);
  db.exec(`
    CREATE TABLE documents (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      collection TEXT NOT NULL,
      path TEXT NOT NULL,
      title TEXT NOT NULL,
      hash TEXT NOT NULL REFERENCES content(hash) ON DELETE CASCADE,
      created_at TEXT NOT NULL,
      modified_at TEXT NOT NULL,
      active INTEGER NOT NULL DEFAULT 1,
      UNIQUE(collection, path)
    )
  `);
  db.exec(`
    CREATE TABLE content_vectors (
      hash TEXT NOT NULL,
      seq INTEGER NOT NULL DEFAULT 0,
      pos INTEGER NOT NULL DEFAULT 0,
      chunk_len INTEGER NOT NULL DEFAULT 0,
      model TEXT NOT NULL,
      embed_fingerprint TEXT NOT NULL DEFAULT '',
      total_chunks INTEGER NOT NULL DEFAULT 1,
      embedded_at TEXT NOT NULL,
      PRIMARY KEY (hash, seq)
    )
  `);
  db.exec(`
    CREATE TABLE content_embedding_empty (
      hash TEXT NOT NULL REFERENCES content(hash) ON DELETE CASCADE,
      model TEXT NOT NULL,
      embed_fingerprint TEXT NOT NULL,
      PRIMARY KEY (hash, model, embed_fingerprint)
    )
  `);
  return db;
}

function insertDoc(
  db: Database,
  params: { hash: string; doc: string; collection?: string; path: string; title?: string; active?: number },
): void {
  const now = "2026-12-31T00:00:00.000Z";
  db.prepare(`
    INSERT OR IGNORE INTO content (hash, doc, created_at, byte_length)
    VALUES (?, ?, ?, ?)
  `).run(params.hash, params.doc, now, Buffer.byteLength(params.doc, "utf8"));
  db.prepare(`
    INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active)
    VALUES (?, ?, ?, ?, ?, ?, ?)
  `).run(
    params.collection ?? "notes",
    params.path,
    params.title ?? params.path,
    params.hash,
    now,
    now,
    params.active ?? 1,
  );
}

function unitVec(values: readonly number[]): Float32Array {
  let norm = 0;
  for (const v of values) norm += v * v;
  const inv = norm > 0 ? 1 / Math.sqrt(norm) : 1;
  return new Float32Array(values.map(v => v * inv));
}

afterEach(async () => {
  while (openDbs.length > 0) {
    const db = openDbs.pop()!;
    try {
      db.close();
    } catch {
      // Ignore already-closed test DB handles.
    }
  }
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    await rm(dir, { recursive: true, force: true });
  }
});

describe("Phase 4 Embedding Ledger — Schema Handshake & Read-Only Safety", () => {
  test("assertSchemaVersionSupported accepts <= v2 and throws QmdError(schema_too_new) for user_version = 99", () => {
    const db = createV1BaseDb();
    expect(LEDGER_SCHEMA_VERSION).toBe(2);
    expect(() => assertSchemaVersionSupported(db)).not.toThrow();

    db.exec("PRAGMA user_version = 2");
    expect(getLedgerSchemaVersion(db)).toBe(2);
    expect(() => assertSchemaVersionSupported(db)).not.toThrow();

    db.exec("PRAGMA user_version = 99");
    expect(getLedgerSchemaVersion(db)).toBe(99);

    let caught: unknown;
    try {
      assertSchemaVersionSupported(db);
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(QmdError);
    expect((caught as QmdError).code).toBe("schema_too_new");

    // All write entrypoints also refuse schema_too_new.
    expect(() => ensureLedgerTables(db)).toThrow(QmdError);
    expect(() => migrateToEmbeddingLedger(db)).toThrow(QmdError);
    expect(() => gcEmbeddingLedger(db)).toThrow(QmdError);
  });

  test("read-only v1 database falls back cleanly without attempting writes", async () => {
    const dir = await makeTempDir("readonly-v1");
    const dbPath = join(dir, "v1.sqlite");
    const writer = createV1BaseDb(dbPath);
    insertDoc(writer, { hash: "h-ro", doc: "Read only doc", path: "ro.md" });
    writer.close();

    const ro = openReadOnlyDatabase(dbPath);
    openDbs.push(ro);

    expect(hasLedgerTables(ro)).toBe(false);
    expect(findEmbedSpace(ro, "hf:test/model.gguf")).toBeNull();
    expect(getDocumentAttemptCounts(ro, 1, "regex-v1").size).toBe(0);
    expect(getServingManifestSpans(ro, "h-ro")).toBeNull();
    expect(checkLedgerDrift(ro)).toEqual({
      ledgerPresent: false,
      schemaVersion: 1,
      hasDrift: false,
      legacyOnlyHashes: [],
      ledgerOnlyHashes: [],
      mismatchedHashes: [],
    });
  });
});

describe("Phase 4 Embedding Ledger — Space Management, Dimension Transitions & Pruning", () => {
  test("spaceVecTableName validates positive safe integers", () => {
    expect(spaceVecTableName(1)).toBe("vec_s1");
    expect(spaceVecTableName(42)).toBe("vec_s42");
    expect(() => spaceVecTableName(0)).toThrow(QmdError);
    expect(() => spaceVecTableName(-3)).toThrow(QmdError);
    expect(() => spaceVecTableName(1.5)).toThrow(QmdError);
    expect(() => spaceVecTableName(Number.NaN)).toThrow(QmdError);
  });

  test("ensureEmbedSpace supports non-destructive 3d -> 4d spaces, exact/newest lookup, and pruneSupersededDimensionSpaces", () => {
    const db = createV1BaseDb();
    insertDoc(db, { hash: "doc-dim", doc: "Dimension upgrade doc", path: "dim.md" });

    const modelId = "hf:test/embed-a.gguf";
    const formatFp = "v1-aaaa";

    // Reject invalid dimensions with EmbedError("backend_unavailable").
    let invalidErr: unknown;
    try {
      ensureEmbedSpace(db, { modelId, formatFp, dimensions: 0 });
    } catch (err) {
      invalidErr = err;
    }
    expect(invalidErr).toBeInstanceOf(EmbedError);
    expect((invalidErr as EmbedError).code).toBe("backend_unavailable");

    const space3d = ensureEmbedSpace(db, {
      modelId,
      formatFp,
      dimensions: 3,
      now: "2026-12-31T01:00:00.000Z",
    });
    expect(space3d.id).toBe(1);
    expect(space3d.dimensions).toBe(3);
    expect(hasLedgerTables(db)).toBe(true);

    // Idempotent call returns identical space.
    expect(ensureEmbedSpace(db, { modelId, formatFp, dimensions: 3 }).id).toBe(space3d.id);

    // Commit live serving manifest into 3d space.
    commitDocumentManifest(db, {
      docHash: "doc-dim",
      spaceId: space3d.id,
      chunkerFp: "v2-regex",
      state: "complete",
      chunks: [{ seq: 0, pos: 0, len: 21, inputHash: "ih-3d", embedding: unitVec([1, 0, 0]) }],
    });

    // Create 4d space for the SAME (modelId, formatFp) — non-destructive!
    const space4d = ensureEmbedSpace(db, {
      modelId,
      formatFp,
      dimensions: 4,
      now: "2026-12-31T02:00:00.000Z",
    });
    expect(space4d.id).toBeGreaterThan(space3d.id);
    expect(space4d.dimensions).toBe(4);

    // 3d serving manifest is completely preserved while 4d is still empty.
    expect(getServingManifestSpans(db, "doc-dim", space3d.id)).toEqual([{ seq: 0, pos: 0, len: 21 }]);
    // Exact dimension lookups resolve each space cleanly.
    expect(findEmbedSpace(db, modelId, formatFp, 3)?.id).toBe(space3d.id);
    expect(findEmbedSpace(db, modelId, formatFp, 4)?.id).toBe(space4d.id);
    // Without dimensions, populated live 3d space is preferred over empty 4d space.
    expect(findEmbedSpace(db, modelId, formatFp)?.id).toBe(space3d.id);
    expect(findEmbedSpace(db, "hf:test/missing.gguf")).toBeNull();

    // Commit serving manifest into 4d space; now findEmbedSpace without dims prefers newest populated (4d).
    commitDocumentManifest(db, {
      docHash: "doc-dim",
      spaceId: space4d.id,
      chunkerFp: "v2-regex",
      state: "complete",
      chunks: [{ seq: 0, pos: 0, len: 21, inputHash: "ih-4d", embedding: unitVec([1, 0, 0, 0]) }],
    });
    expect(findEmbedSpace(db, modelId, formatFp)?.id).toBe(space4d.id);
    expect(findEmbedSpace(db, modelId)?.id).toBe(space4d.id);

    // Prune superseded dimension spaces after forced migration completes cleanly.
    const pruned = pruneSupersededDimensionSpaces(db, space4d.id, modelId, formatFp);
    expect(pruned).toBe(1);
    expect(findEmbedSpace(db, modelId, formatFp, 3)).toBeNull();
    expect(findEmbedSpace(db, modelId, formatFp, 4)?.id).toBe(space4d.id);
    expect(
      db.prepare(`SELECT 1 FROM sqlite_master WHERE type='table' AND name=?`).get(spaceVecTableName(space3d.id)),
    ).toBeFalsy();
    expect(
      db.prepare(`SELECT 1 FROM sqlite_master WHERE type='table' AND name=?`).get(spaceVecTableName(space4d.id)),
    ).toBeTruthy();
    expect(getServingManifestSpans(db, "doc-dim", space4d.id)).toEqual([{ seq: 0, pos: 0, len: 21 }]);
  });
});

describe("Phase 4 Embedding Ledger — Atomic Serving Flip, Failure Isolation & Legacy Mirroring", () => {
  test("v1 stays serving=1 while v2 fails, then flips atomically when v2 commits with legacy mirror", () => {
    const db = createV1BaseDb();
    insertDoc(db, {
      hash: "doc-1",
      doc: "First chunk content. Second chunk content. Third chunk content.",
      path: "guide.md",
    });

    const model = "hf:test/embed.gguf";
    const space = ensureEmbedSpace(db, {
      modelId: model,
      formatFp: "v1-space-a",
      dimensions: 4,
    });

    const ensureLegacyVecTable = (dims: number) => {
      const exists = db.prepare(`SELECT 1 FROM sqlite_master WHERE type='table' AND name='vectors_vec'`).get();
      if (!exists) {
        db.exec(`CREATE VIRTUAL TABLE vectors_vec USING vec0(hash_seq TEXT PRIMARY KEY, embedding float[${dims}] distance_metric=cosine)`);
      }
    };

    // 1. Commit v1 manifest with 2 chunks and legacy mirroring.
    const commit1 = commitDocumentManifest(db, {
      docHash: "doc-1",
      spaceId: space.id,
      chunkerFp: "v2-regex1",
      state: "complete",
      now: "2026-12-31T01:00:00.000Z",
      chunks: [
        { seq: 0, pos: 0, len: 20, inputHash: "ih-v1-0", embedding: unitVec([1, 0, 0, 0]) },
        { seq: 1, pos: 21, len: 21, inputHash: "ih-v1-1", embedding: unitVec([0, 1, 0, 0]) },
      ],
      mirrorLegacy: {
        model,
        embedFingerprint: "v2-regex1",
        ensureLegacyVecTable,
      },
    });

    expect(commit1.committed).toBe(true);
    expect(commit1.manifestId).toBeGreaterThan(0);
    expect(commit1.vectorsInserted).toBe(2);
    expect(commit1.vectorsReused).toBe(0);
    expect(getServingManifestSpans(db, "doc-1", space.id)).toEqual([
      { seq: 0, pos: 0, len: 20 },
      { seq: 1, pos: 21, len: 21 },
    ]);

    // 2. Record two failures for v2 ("v2-sem2") — v1 MUST stay serving = 1!
    recordDocumentManifestFailure(db, {
      docHash: "doc-1",
      spaceId: space.id,
      chunkerFp: "v2-sem2",
      error: "transient backend timeout",
      retryAfter: "2026-12-31T01:05:00.000Z",
      now: "2026-12-31T01:01:00.000Z",
    });
    recordDocumentManifestFailure(db, {
      docHash: "doc-1",
      spaceId: space.id,
      chunkerFp: "v2-sem2",
      error: "second timeout",
      retryAfter: "2026-12-31T01:10:00.000Z",
      now: "2026-12-31T01:02:00.000Z",
    });

    // Also test failure recorded on the currently serving chunkerFp (e.g. --force failure):
    // must NEVER demote serving = 1 or overwrite state = 'complete'.
    recordDocumentManifestFailure(db, {
      docHash: "doc-1",
      spaceId: space.id,
      chunkerFp: "v2-regex1",
      error: "force retry transient error",
      now: "2026-12-31T01:02:30.000Z",
    });

    expect(getServingManifestSpans(db, "doc-1", space.id)).toEqual([
      { seq: 0, pos: 0, len: 20 },
      { seq: 1, pos: 21, len: 21 },
    ]);

    const attemptsV2 = getDocumentAttemptCounts(db, space.id, "v2-sem2");
    expect(attemptsV2.get("doc-1")).toEqual({
      attempts: 2,
      retryAfter: "2026-12-31T01:10:00.000Z",
      lastError: "second timeout",
    });

    const v1RowDuringFail = db.prepare(`
      SELECT state, serving, attempts, last_error
      FROM doc_manifests
      WHERE doc_hash = 'doc-1' AND space_id = ? AND chunker_fp = 'v2-regex1'
    `).get<{ state: string; serving: number; attempts: number; last_error: string | null }>(space.id);
    expect(v1RowDuringFail).toEqual({
      state: "complete",
      serving: 1,
      attempts: 1,
      last_error: "force retry transient error",
    });

    // 3. Now commit v2 successfully (reusing chunk 0's inputHash + adding 2 new chunks).
    const commit2 = commitDocumentManifest(db, {
      docHash: "doc-1",
      spaceId: space.id,
      chunkerFp: "v2-sem2",
      state: "complete",
      now: "2026-12-31T01:15:00.000Z",
      chunks: [
        { seq: 0, pos: 0, len: 20, inputHash: "ih-v1-0", embedding: unitVec([1, 0, 0, 0]) },
        { seq: 1, pos: 21, len: 18, inputHash: "ih-v2-1", embedding: unitVec([0, 0, 1, 0]) },
        { seq: 2, pos: 40, len: 22, inputHash: "ih-v2-2", embedding: unitVec([0, 0, 0, 1]) },
      ],
      mirrorLegacy: {
        model,
        embedFingerprint: "v2-sem2",
        ensureLegacyVecTable,
      },
    });

    expect(commit2.committed).toBe(true);
    expect(commit2.vectorsReused).toBe(1);
    expect(commit2.vectorsInserted).toBe(2);

    // Superseded v1 manifest is removed; only v2 remains with serving = 1 and attempts = 0.
    const manifests = db.prepare(`
      SELECT chunker_fp, state, serving, attempts, last_error, retry_after
      FROM doc_manifests
      WHERE doc_hash = 'doc-1' AND space_id = ?
    `).all<{
      chunker_fp: string;
      state: string;
      serving: number;
      attempts: number;
      last_error: string | null;
      retry_after: string | null;
    }>(space.id);

    expect(manifests).toEqual([
      {
        chunker_fp: "v2-sem2",
        state: "complete",
        serving: 1,
        attempts: 0,
        last_error: null,
        retry_after: null,
      },
    ]);

    expect(getServingManifestSpans(db, "doc-1", space.id)).toEqual([
      { seq: 0, pos: 0, len: 20 },
      { seq: 1, pos: 21, len: 18 },
      { seq: 2, pos: 40, len: 22 },
    ]);

    // Legacy content_vectors and vectors_vec mirror v2 cleanly with zero drift.
    const legacyRows = db.prepare(`
      SELECT seq, pos, chunk_len, model, embed_fingerprint, total_chunks
      FROM content_vectors
      WHERE hash = 'doc-1'
      ORDER BY seq ASC
    `).all<{
      seq: number;
      pos: number;
      chunk_len: number;
      model: string;
      embed_fingerprint: string;
      total_chunks: number;
    }>();
    expect(legacyRows).toEqual([
      { seq: 0, pos: 0, chunk_len: 20, model, embed_fingerprint: "v2-sem2", total_chunks: 3 },
      { seq: 1, pos: 21, chunk_len: 18, model, embed_fingerprint: "v2-sem2", total_chunks: 3 },
      { seq: 2, pos: 40, chunk_len: 22, model, embed_fingerprint: "v2-sem2", total_chunks: 3 },
    ]);

    const legacyVecCount = db.prepare(`SELECT COUNT(*) AS count FROM vectors_vec`).get<{ count: number }>();
    expect(legacyVecCount?.count).toBe(3);

    expect(checkLedgerDrift(db).hasDrift).toBe(false);

    // 4. Commit empty manifest with legacy mirror: sets content_embedding_empty & removes content_vectors.
    const commitEmpty = commitDocumentManifest(db, {
      docHash: "doc-1",
      spaceId: space.id,
      chunkerFp: "v2-sem-empty",
      state: "empty",
      chunks: [],
      mirrorLegacy: {
        model,
        embedFingerprint: "v2-sem-empty",
        ensureLegacyVecTable,
      },
    });
    expect(commitEmpty.committed).toBe(true);
    expect(getServingManifestSpans(db, "doc-1", space.id)).toBeNull();
    expect(db.prepare(`SELECT COUNT(*) AS count FROM content_vectors WHERE hash = 'doc-1'`).get<{ count: number }>()?.count).toBe(0);
    expect(db.prepare(`SELECT COUNT(*) AS count FROM content_embedding_empty WHERE hash = 'doc-1'`).get<{ count: number }>()?.count).toBe(1);
  });

  test("requireActiveDocument skips commit when doc was retracted mid-inference", () => {
    const db = createV1BaseDb();
    insertDoc(db, { hash: "doc-retracted", doc: "Temporary doc", path: "temp.md", active: 0 });
    const space = ensureEmbedSpace(db, {
      modelId: "hf:test/embed.gguf",
      formatFp: "v1-retract",
      dimensions: 4,
    });

    const result = commitDocumentManifest(db, {
      docHash: "doc-retracted",
      spaceId: space.id,
      chunkerFp: "v2-regex",
      state: "complete",
      requireActiveDocument: true,
      chunks: [
        { seq: 0, pos: 0, len: 13, inputHash: "ih-retracted", embedding: unitVec([1, 0, 0, 0]) },
      ],
    });

    expect(result).toEqual({
      committed: false,
      manifestId: null,
      vectorsInserted: 0,
      vectorsReused: 0,
    });
    expect(db.prepare(`SELECT COUNT(*) AS c FROM chunk_vectors`).get<{ c: number }>()?.c).toBe(0);
    expect(db.prepare(`SELECT COUNT(*) AS c FROM vec_s${space.id}`).get<{ c: number }>()?.c).toBe(0);
    expect(db.prepare(`SELECT COUNT(*) AS c FROM doc_manifests`).get<{ c: number }>()?.c).toBe(0);
  });

  test("mirrorLegacy repairs missing legacy content_vectors columns before mirroring", () => {
    const db = openDatabase(":memory:");
    openDbs.push(db);
    loadSqliteVec(db);
    db.exec("PRAGMA foreign_keys = ON");
    db.exec("PRAGMA user_version = 2");

    db.exec(`CREATE TABLE content (hash TEXT PRIMARY KEY, doc TEXT NOT NULL, created_at TEXT NOT NULL)`);
    db.exec(`
      CREATE TABLE documents (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        collection TEXT NOT NULL,
        path TEXT NOT NULL,
        title TEXT NOT NULL,
        hash TEXT NOT NULL REFERENCES content(hash) ON DELETE CASCADE,
        created_at TEXT NOT NULL,
        modified_at TEXT NOT NULL,
        active INTEGER NOT NULL DEFAULT 1,
        UNIQUE(collection, path)
      )
    `);
    // Minimal old content_vectors table missing chunk_len, embed_fingerprint, total_chunks!
    db.exec(`
      CREATE TABLE content_vectors (
        hash TEXT NOT NULL,
        seq INTEGER NOT NULL DEFAULT 0,
        pos INTEGER NOT NULL DEFAULT 0,
        model TEXT NOT NULL,
        embedded_at TEXT NOT NULL,
        PRIMARY KEY (hash, seq)
      )
    `);

    db.prepare(`INSERT INTO content (hash, doc, created_at) VALUES ('doc-old-cv', 'Legacy columns doc', '2026-12-31T00:00:00Z')`).run();
    db.prepare(`
      INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active)
      VALUES ('notes', 'old.md', 'old.md', 'doc-old-cv', '2026-12-31T00:00:00Z', '2026-12-31T00:00:00Z', 1)
    `).run();

    const space = ensureEmbedSpace(db, {
      modelId: "hf:test/embed.gguf",
      formatFp: "v1-old-cv",
      dimensions: 4,
    });

    const res = commitDocumentManifest(db, {
      docHash: "doc-old-cv",
      spaceId: space.id,
      chunkerFp: "v2-regex",
      state: "complete",
      chunks: [{ seq: 0, pos: 0, len: 18, inputHash: "ih-old-cv", embedding: unitVec([1, 0, 0, 0]) }],
      mirrorLegacy: {
        model: "hf:test/embed.gguf",
        embedFingerprint: "v2-regex",
      },
    });

    expect(res.committed).toBe(true);
    const row = db.prepare(`
      SELECT chunk_len, embed_fingerprint, total_chunks
      FROM content_vectors
      WHERE hash = 'doc-old-cv' AND seq = 0
    `).get<{ chunk_len: number; embed_fingerprint: string; total_chunks: number }>();
    expect(row).toEqual({ chunk_len: 18, embed_fingerprint: "v2-regex", total_chunks: 1 });
  });

  test("mirrorLegacy skips vectors_vec when legacy dimensions differ, and handles duplicate inputHash + subarray views", () => {
    const db = createV1BaseDb();
    db.exec(`CREATE VIRTUAL TABLE vectors_vec USING vec0(hash_seq TEXT PRIMARY KEY, embedding float[8] distance_metric=cosine)`);
    insertDoc(db, { hash: "doc-sub", doc: "Repeat block. Repeat block.", path: "sub.md" });

    const space = ensureEmbedSpace(db, {
      modelId: "hf:test/embed-4d.gguf",
      formatFp: "v1-4d",
      dimensions: 4,
    });

    // Build a Float32Array subarray with non-zero byteOffset.
    const backing = new Float32Array([9, 9, 9, 9, 1, 0, 0, 0, 0, 1, 0, 0]);
    const subVec = backing.subarray(4, 8);
    expect(subVec.byteOffset).toBe(16);

    const res = commitDocumentManifest(db, {
      docHash: "doc-sub",
      spaceId: space.id,
      chunkerFp: "v2-regex",
      state: "complete",
      chunks: [
        { seq: 0, pos: 0, len: 13, inputHash: "dup-chunk", embedding: subVec },
        { seq: 1, pos: 14, len: 13, inputHash: "dup-chunk", embedding: subVec },
      ],
      mirrorLegacy: {
        model: "hf:test/embed-4d.gguf",
        embedFingerprint: "v2-regex",
      },
    });

    expect(res.committed).toBe(true);
    expect(res.vectorsInserted).toBe(1);
    expect(res.vectorsReused).toBe(1);
    expect(db.prepare(`SELECT COUNT(*) AS c FROM content_vectors WHERE hash = 'doc-sub'`).get<{ c: number }>()?.c).toBe(2);
    expect(db.prepare(`SELECT COUNT(*) AS c FROM vectors_vec`).get<{ c: number }>()?.c).toBe(0);

    const hits = scanLedgerSpaceVectors(db, {
      spaceId: space.id,
      queryEmbedding: subVec,
      k: 5,
    });
    expect(hits).toHaveLength(1);
    expect(hits[0]!.distance).toBeCloseTo(0, 5);
  });
});

describe("Phase 4 Embedding Ledger — Deduplication & Garbage Collection", () => {
  test("shared input_hash reuses ONE chunk_vectors row and survives until ALL owners retract", () => {
    const db = createV1BaseDb();
    insertDoc(db, { hash: "tx-v1", doc: "Turn 1\nTurn 2", path: "session.md", collection: "sessions" });
    insertDoc(db, { hash: "tx-v2", doc: "Turn 1\nTurn 2\nTurn 3", path: "session-copy.md", collection: "sessions" });

    const space = ensureEmbedSpace(db, {
      modelId: "hf:test/embed.gguf",
      formatFp: "v1-dedup",
      dimensions: 4,
    });
    const vecTable = spaceVecTableName(space.id);

    const r1 = commitDocumentManifest(db, {
      docHash: "tx-v1",
      spaceId: space.id,
      chunkerFp: "v2-regex",
      state: "complete",
      chunks: [
        { seq: 0, pos: 0, len: 6, inputHash: "shared-prefix", embedding: unitVec([1, 0, 0, 0]) },
        { seq: 1, pos: 7, len: 6, inputHash: "only-doc1", embedding: unitVec([0, 1, 0, 0]) },
      ],
    });
    expect(r1.vectorsInserted).toBe(2);
    expect(r1.vectorsReused).toBe(0);

    const r2 = commitDocumentManifest(db, {
      docHash: "tx-v2",
      spaceId: space.id,
      chunkerFp: "v2-regex",
      state: "complete",
      chunks: [
        { seq: 0, pos: 0, len: 6, inputHash: "shared-prefix", embedding: unitVec([1, 0, 0, 0]) },
        { seq: 1, pos: 7, len: 13, inputHash: "only-doc2", embedding: unitVec([0, 0, 1, 0]) },
      ],
    });
    expect(r2.vectorsInserted).toBe(1);
    expect(r2.vectorsReused).toBe(1);

    // Total deduplicated vectors: 3 (shared-prefix, only-doc1, only-doc2).
    expect(db.prepare(`SELECT COUNT(*) AS c FROM chunk_vectors`).get<{ c: number }>()?.c).toBe(3);
    expect(db.prepare(`SELECT COUNT(*) AS c FROM ${vecTable}`).get<{ c: number }>()?.c).toBe(3);

    // Retract doc 1 and GC: only-doc1 disappears, shared-prefix stays alive!
    db.prepare(`UPDATE documents SET active = 0 WHERE hash = 'tx-v1'`).run();
    const gc1 = gcEmbeddingLedger(db);
    expect(gc1).toEqual({ manifestsRemoved: 1, vectorsRemoved: 1 });
    expect(db.prepare(`SELECT COUNT(*) AS c FROM chunk_vectors`).get<{ c: number }>()?.c).toBe(2);
    expect(db.prepare(`SELECT COUNT(*) AS c FROM ${vecTable}`).get<{ c: number }>()?.c).toBe(2);

    // Verify shared-prefix is still searchable in vec_s<id>.
    const hits = scanLedgerSpaceVectors(db, {
      spaceId: space.id,
      queryEmbedding: unitVec([1, 0, 0, 0]),
      k: 5,
    });
    expect(hits.length).toBe(2);
    expect(hits[0]!.distance).toBeCloseTo(0, 5);

    // Retract doc 2 and GC: BOTH chunk_vectors AND vec_s<id> drop to 0!
    db.prepare(`UPDATE documents SET active = 0 WHERE hash = 'tx-v2'`).run();
    const gc2 = gcEmbeddingLedger(db);
    expect(gc2).toEqual({ manifestsRemoved: 1, vectorsRemoved: 2 });
    expect(db.prepare(`SELECT COUNT(*) AS c FROM chunk_vectors`).get<{ c: number }>()?.c).toBe(0);
    expect(db.prepare(`SELECT COUNT(*) AS c FROM ${vecTable}`).get<{ c: number }>()?.c).toBe(0);
  });

  test("scoped gcEmbeddingLedger(collection) protects hashes shared with another active collection", () => {
    const db = createV1BaseDb();
    insertDoc(db, { hash: "shared-hash", doc: "Shared body", collection: "colA", path: "shared.md" });
    insertDoc(db, { hash: "shared-hash", doc: "Shared body", collection: "colB", path: "shared-in-b.md" });
    insertDoc(db, { hash: "only-a-hash", doc: "Exclusive A", collection: "colA", path: "only-a.md" });

    const space = ensureEmbedSpace(db, {
      modelId: "hf:test/embed.gguf",
      formatFp: "v1-scoped-gc",
      dimensions: 4,
    });

    commitDocumentManifest(db, {
      docHash: "shared-hash",
      spaceId: space.id,
      chunkerFp: "v2-regex",
      state: "complete",
      chunks: [{ seq: 0, pos: 0, len: 11, inputHash: "ih-shared", embedding: unitVec([1, 0, 0, 0]) }],
    });
    commitDocumentManifest(db, {
      docHash: "only-a-hash",
      spaceId: space.id,
      chunkerFp: "v2-regex",
      state: "complete",
      chunks: [{ seq: 0, pos: 0, len: 11, inputHash: "ih-only-a", embedding: unitVec([0, 1, 0, 0]) }],
    });

    const gc = gcEmbeddingLedger(db, { collection: "colA" });
    expect(gc).toEqual({ manifestsRemoved: 1, vectorsRemoved: 1 });
    expect(getServingManifestSpans(db, "shared-hash", space.id)).toEqual([{ seq: 0, pos: 0, len: 11 }]);
    expect(getServingManifestSpans(db, "only-a-hash", space.id)).toBeNull();
  });
});

describe("Phase 4 Embedding Ledger — v1 -> v2 Backfill Migration, Backup Validation & KNN", () => {
  test("migrateToEmbeddingLedger defers cleanly when sqlite-vec is unavailable, then migrates on next vec-capable open", async () => {
    const dir = await makeTempDir("vecless-defer");
    const dbPath = join(dir, "index.sqlite");
    const seed = createV1BaseDb(dbPath, { loadVec: true });

    const model = "hf:test/v1-defer.gguf";
    const fp = "v2-defer1";
    const embeddedAt = "2026-12-30T12:00:00.000Z";

    seed.exec(`CREATE VIRTUAL TABLE vectors_vec USING vec0(hash_seq TEXT PRIMARY KEY, embedding float[4] distance_metric=cosine)`);
    insertDoc(seed, { hash: "defer-doc", doc: "Defer me cleanly.", path: "defer.md" });
    insertDoc(seed, { hash: "defer-empty", doc: "   ", path: "empty.md" });

    seed.prepare(`
      INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at)
      VALUES ('defer-doc', 0, 0, 17, ?, ?, 1, ?)
    `).run(model, fp, embeddedAt);
    seed.prepare(`INSERT INTO vectors_vec (hash_seq, embedding) VALUES ('defer-doc_0', ?)`).run(unitVec([1, 0, 0, 0]));
    seed.prepare(`
      INSERT INTO content_embedding_empty (hash, model, embed_fingerprint)
      VALUES ('defer-empty', ?, ?)
    `).run(model, fp);
    seed.close();

    // Open WITHOUT loading sqlite-vec: migration MUST defer without throwing or bumping user_version!
    const vecLess = openDatabase(dbPath);
    openDbs.push(vecLess);
    const deferred = migrateToEmbeddingLedger(vecLess, { dbPath });
    expect(deferred).toEqual({
      migrated: false,
      backupPath: null,
      spacesMigrated: 0,
      manifestsMigrated: 0,
      vectorsMigrated: 0,
    });
    expect(getLedgerSchemaVersion(vecLess)).toBe(1);
    expect(existsSync(`${dbPath}.pre-v2.bak`)).toBe(false);
    vecLess.close();

    // Next vec-capable open migrates everything cleanly!
    const vecCapable = openDatabase(dbPath);
    openDbs.push(vecCapable);
    loadSqliteVec(vecCapable);
    const migrated = migrateToEmbeddingLedger(vecCapable, { dbPath });
    expect(migrated.migrated).toBe(true);
    expect(migrated.spacesMigrated).toBe(1);
    expect(migrated.manifestsMigrated).toBe(2);
    expect(migrated.vectorsMigrated).toBe(1);
    expect(getLedgerSchemaVersion(vecCapable)).toBe(LEDGER_SCHEMA_VERSION);
  });

  test("migrateToEmbeddingLedger overwrites 0-byte/stale .pre-v2.bak, enforces non-semantic coverage, bumps user_version = 2, and removePreMigrationBackup purges snapshots", async () => {
    const dir = await makeTempDir("migrate-v1-v2");
    const dbPath = join(dir, "index.sqlite");
    const db = createV1BaseDb(dbPath);

    const model = "hf:test/v1-embed.gguf";
    const fp = "v2-abc123";
    const semanticFp = "v2-sem-custom";
    const embeddedAt = "2026-12-30T12:00:00.000Z";

    // Plant a bogus 0-byte .pre-v2.bak and a leftover .tmp file to verify fresh replacement & purge.
    const backupPath = `${dbPath}.pre-v2.bak`;
    const leftoverTmp = `${backupPath}.tmp-99999-0`;
    writeFileSync(backupPath, "");
    writeFileSync(leftoverTmp, "junk");

    db.exec(`CREATE VIRTUAL TABLE vectors_vec USING vec0(hash_seq TEXT PRIMARY KEY, embedding float[4] distance_metric=cosine)`);

    insertDoc(db, { hash: "complete-doc", doc: "Alpha paragraph.\n\nBeta paragraph.", path: "alpha.md" });
    insertDoc(db, { hash: "partial-doc", doc: "Incomplete doc with missing chunk 1.", path: "partial.md" });
    insertDoc(db, { hash: "truncated-doc", doc: "0123456789", path: "truncated.md" });
    insertDoc(db, { hash: "gapped-doc", doc: "Hello world again", path: "gapped.md" });
    insertDoc(db, { hash: "semantic-gap-doc", doc: "Noise\n\nReal content\n\nTail", path: "sem.md" });
    insertDoc(db, { hash: "empty-doc", doc: "   ---   ", path: "empty.md" });

    // Complete 2-chunk doc in v1 tables.
    const alphaVec = unitVec([1, 0, 0, 0]);
    const betaVec = unitVec([0, 1, 0, 0]);
    db.prepare(`
      INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    `).run("complete-doc", 0, 0, 16, model, fp, 2, embeddedAt);
    db.prepare(`
      INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    `).run("complete-doc", 1, 18, 15, model, fp, 2, embeddedAt);
    db.prepare(`INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)`).run("complete-doc_0", alphaVec);
    db.prepare(`INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)`).run("complete-doc_1", betaVec);

    // Partial/corrupt doc (seq 0 of total_chunks 2) — MUST be skipped.
    db.prepare(`
      INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    `).run("partial-doc", 0, 0, 10, model, fp, 2, embeddedAt);
    db.prepare(`INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)`).run("partial-doc_0", unitVec([0, 0, 1, 0]));

    // Truncated non-semantic doc: 5-char span on 10-char body with total_chunks=1 — MUST be skipped (Astra #7)!
    db.prepare(`
      INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    `).run("truncated-doc", 0, 0, 5, model, fp, 1, embeddedAt);
    db.prepare(`INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)`).run("truncated-doc_0", unitVec([0, 0, 0, 1]));

    // Gapped non-semantic doc: uncovered "world" gap in the middle — MUST be skipped (Astra #7)!
    db.prepare(`
      INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    `).run("gapped-doc", 0, 0, 5, model, fp, 2, embeddedAt);
    db.prepare(`
      INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    `).run("gapped-doc", 1, 12, 5, model, fp, 2, embeddedAt);
    db.prepare(`INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)`).run("gapped-doc_0", unitVec([0.5, 0.5, 0, 0]));
    db.prepare(`INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)`).run("gapped-doc_1", unitVec([0, 0.5, 0.5, 0]));

    // Semantic chunking doc omitting structural noise — MUST be allowed!
    const semVec = unitVec([0, 0, 1, 0]);
    db.prepare(`
      INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    `).run("semantic-gap-doc", 0, 7, 12, model, semanticFp, 1, embeddedAt);
    db.prepare(`INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)`).run("semantic-gap-doc_0", semVec);

    // Empty marker doc.
    db.prepare(`
      INSERT INTO content_embedding_empty (hash, model, embed_fingerprint)
      VALUES (?, ?, ?)
    `).run("empty-doc", model, fp);

    const migration = migrateToEmbeddingLedger(db, {
      dbPath,
      isSemanticFingerprint: (_m, candidateFp) => candidateFp === semanticFp,
    });
    expect(migration.migrated).toBe(true);
    expect(migration.backupPath).toBe(backupPath);
    expect(existsSync(backupPath)).toBe(true);
    expect(migration.spacesMigrated).toBe(1);
    expect(migration.manifestsMigrated).toBe(3); // complete-doc + semantic-gap-doc + empty-doc
    expect(migration.vectorsMigrated).toBe(3);
    expect(getLedgerSchemaVersion(db)).toBe(LEDGER_SCHEMA_VERSION);

    // Verify backup snapshot replaced the 0-byte file with a valid SQLite v1 DB!
    const rawHeader = readFileSync(backupPath).subarray(0, 16).toString("ascii");
    expect(rawHeader).toBe("SQLite format 3\0");
    const backupDb = openReadOnlyDatabase(backupPath);
    openDbs.push(backupDb);
    expect(getLedgerSchemaVersion(backupDb)).toBe(1);
    expect(hasLedgerTables(backupDb)).toBe(false);
    backupDb.close();

    // Verify migrated spans & skipped invalid docs.
    const space = findEmbedSpace(db, model);
    expect(space).not.toBeNull();
    expect(space!.dimensions).toBe(4);
    expect(getServingManifestSpans(db, "complete-doc", space!.id)).toEqual([
      { seq: 0, pos: 0, len: 16 },
      { seq: 1, pos: 18, len: 15 },
    ]);
    expect(getServingManifestSpans(db, "semantic-gap-doc", space!.id)).toEqual([
      { seq: 0, pos: 7, len: 12 },
    ]);
    expect(getServingManifestSpans(db, "partial-doc", space!.id)).toBeNull();
    expect(getServingManifestSpans(db, "truncated-doc", space!.id)).toBeNull();
    expect(getServingManifestSpans(db, "gapped-doc", space!.id)).toBeNull();

    const emptyManifest = db.prepare(`
      SELECT state, serving FROM doc_manifests WHERE doc_hash = 'empty-doc' AND space_id = ?
    `).get<{ state: string; serving: number }>(space!.id);
    expect(emptyManifest).toEqual({ state: "empty", serving: 1 });

    // Verify scanLedgerSpaceVectors returns exact cosine match on migrated vec_s<id>.
    const allHits = scanLedgerSpaceVectors(db, {
      spaceId: space!.id,
      queryEmbedding: betaVec,
      k: 5,
    });
    expect(allHits.length).toBe(3);
    expect(allHits[0]!.distance).toBeCloseTo(0, 5);

    // Filtered KNN via allowedVectorIds restricts cleanly to the allowed rowid.
    const nonBestVectorId = allHits[1]!.vectorId;
    const filteredHits = scanLedgerSpaceVectors(db, {
      spaceId: space!.id,
      queryEmbedding: betaVec,
      k: 5,
      allowedVectorIds: [nonBestVectorId],
    });
    expect(filteredHits).toHaveLength(1);
    expect(filteredHits[0]!.vectorId).toBe(nonBestVectorId);

    // Empty allowlist must never broaden into an unfiltered scan.
    expect(scanLedgerSpaceVectors(db, {
      spaceId: space!.id,
      queryEmbedding: betaVec,
      k: 5,
      allowedVectorIds: [],
    })).toEqual([]);

    // Re-running migration is an idempotent no-op.
    const secondRun = migrateToEmbeddingLedger(db, { dbPath });
    expect(secondRun).toEqual({
      migrated: false,
      backupPath: null,
      spacesMigrated: 0,
      manifestsMigrated: 0,
      vectorsMigrated: 0,
    });

    // Privacy-purge helper removes both .pre-v2.bak and leftover .tmp files.
    expect(removePreMigrationBackup(dbPath)).toBe(true);
    expect(existsSync(backupPath)).toBe(false);
    expect(existsSync(leftoverTmp)).toBe(false);
    expect(removePreMigrationBackup(dbPath)).toBe(false);
    expect(removePreMigrationBackup(":memory:")).toBe(false);
  });

  test("migrateToEmbeddingLedger migrates heavily chunked large documents per-hash without joining content.doc across chunks", async () => {
    const dir = await makeTempDir("migrate-large-per-hash");
    const dbPath = join(dir, "index.sqlite");
    const db = createV1BaseDb(dbPath);

    const model = "hf:test/v1-embed.gguf";
    const fp = "v2-large-chunked";
    const embeddedAt = "2026-12-30T12:00:00.000Z";

    db.exec(`CREATE VIRTUAL TABLE vectors_vec USING vec0(hash_seq TEXT PRIMARY KEY, embedding float[4] distance_metric=cosine)`);

    // 400 chunks covering a 400 KB document — joining c.doc across chunks would duplicate 160 MB
    // in SQLite's sorter; per-hash migration reads content.doc once and stays O(1 doc).
    const chunkLen = 1000;
    const chunkCount = 400;
    const largeDoc = Array.from({ length: chunkCount }, (_, i) => `${String(i).padStart(4, "0")}${"x".repeat(chunkLen - 4)}`).join("");
    insertDoc(db, { hash: "large-doc", doc: largeDoc, path: "large-transcript.md" });

    // Also include an orphan content_vectors hash with no matching content row to confirm it is skipped.
    const insertCv = db.prepare(`
      INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    `);
    const insertVec = db.prepare(`INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)`);
    const vec = unitVec([1, 0, 0, 0]);
    db.transaction(() => {
      for (let seq = 0; seq < chunkCount; seq++) {
        insertCv.run("large-doc", seq, seq * chunkLen, chunkLen, model, fp, chunkCount, embeddedAt);
        insertVec.run(`large-doc_${seq}`, vec);
      }
      insertCv.run("orphan-hash", 0, 0, 10, model, fp, 1, embeddedAt);
      insertVec.run("orphan-hash_0", vec);
    })();

    const migration = migrateToEmbeddingLedger(db, { dbPath, createBackup: false });
    expect(migration.migrated).toBe(true);
    expect(migration.spacesMigrated).toBe(1);
    expect(migration.manifestsMigrated).toBe(1);
    // Identical vectors dedupe into 1 chunk_vectors row while preserving all 400 manifest_chunks spans.
    expect(migration.vectorsMigrated).toBe(1);

    const space = findEmbedSpace(db, model);
    expect(space).not.toBeNull();
    const spans = getServingManifestSpans(db, "large-doc", space!.id);
    expect(spans).toHaveLength(chunkCount);
    expect(spans![0]).toEqual({ seq: 0, pos: 0, len: chunkLen });
    expect(spans![chunkCount - 1]).toEqual({ seq: chunkCount - 1, pos: (chunkCount - 1) * chunkLen, len: chunkLen });
    expect(getServingManifestSpans(db, "orphan-hash", space!.id)).toBeNull();
  });
});

describe("Phase 4 Embedding Ledger — Active-Doc Drift Detection & Legacy Mirror Sync", () => {
  test("checkLedgerDrift ignores inactive orphans and catches active 3.4.3 out-of-band drift", () => {
    const db = createV1BaseDb();
    db.exec(`PRAGMA user_version = ${LEDGER_SCHEMA_VERSION}`);
    insertDoc(db, { hash: "doc-synced", doc: "Synced content", path: "synced.md" });
    insertDoc(db, { hash: "doc-oob", doc: "Out-of-band 3.4.3 content", path: "oob.md" });
    insertDoc(db, { hash: "doc-inactive-orphan", doc: "Old deleted doc", path: "deleted.md", active: 0 });

    const model = "hf:test/embed.gguf";
    const fp = "v2-regex";
    const space = ensureEmbedSpace(db, { modelId: model, formatFp: "v1-drift", dimensions: 4 });

    commitDocumentManifest(db, {
      docHash: "doc-synced",
      spaceId: space.id,
      chunkerFp: fp,
      state: "complete",
      chunks: [{ seq: 0, pos: 0, len: 14, inputHash: "ih-synced", embedding: unitVec([1, 0, 0, 0]) }],
      mirrorLegacy: { model, embedFingerprint: fp },
    });

    // Insert an orphaned legacy row for an INACTIVE doc — must NOT trigger false drift!
    db.prepare(`
      INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at)
      VALUES ('doc-inactive-orphan', 0, 0, 15, ?, ?, 1, '2026-12-31T02:00:00.000Z')
    `).run(model, fp);

    expect(checkLedgerDrift(db)).toEqual({
      ledgerPresent: true,
      schemaVersion: LEDGER_SCHEMA_VERSION,
      hasDrift: false,
      legacyOnlyHashes: [],
      ledgerOnlyHashes: [],
      mismatchedHashes: [],
    });

    // 1. Simulate an older 3.4.3 binary writing an active hash directly to content_vectors.
    db.prepare(`
      INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at)
      VALUES ('doc-oob', 0, 0, 25, ?, ?, 1, '2026-12-31T02:00:00.000Z')
    `).run(model, fp);

    const drift1 = checkLedgerDrift(db);
    expect(drift1.hasDrift).toBe(true);
    expect(drift1.legacyOnlyHashes).toEqual(["doc-oob"]);
    expect(drift1.ledgerOnlyHashes).toEqual([]);
    expect(drift1.mismatchedHashes).toEqual([]);

    // 2. Simulate an older 3.4.3 binary mutating chunk_len on doc-synced outside the ledger.
    db.prepare(`UPDATE content_vectors SET chunk_len = 99 WHERE hash = 'doc-synced'`).run();
    const drift2 = checkLedgerDrift(db);
    expect(drift2.hasDrift).toBe(true);
    expect(drift2.mismatchedHashes).toEqual(["doc-synced"]);

    // 3. Simulate an older 3.4.3 binary deleting doc-synced from content_vectors.
    db.prepare(`DELETE FROM content_vectors WHERE hash = 'doc-synced'`).run();
    const drift3 = checkLedgerDrift(db);
    expect(drift3.hasDrift).toBe(true);
    expect(drift3.ledgerOnlyHashes).toEqual(["doc-synced"]);
  });

  test("activeSpaceId drift detection catches A -> B -> A stale legacy mirrors and syncLegacyMirrorForSpace repairs them", () => {
    const db = createV1BaseDb();
    db.exec(`PRAGMA user_version = ${LEDGER_SCHEMA_VERSION}`);
    db.exec(`CREATE VIRTUAL TABLE vectors_vec USING vec0(hash_seq TEXT PRIMARY KEY, embedding float[4] distance_metric=cosine)`);

    insertDoc(db, { hash: "doc-aba", doc: "Model switching document", path: "aba.md" });

    const modelA = "hf:test/model-a.gguf";
    const modelB = "hf:test/model-b.gguf";
    const fpA = "v2-fp-a";
    const fpB = "v2-fp-b";

    const spaceA = ensureEmbedSpace(db, { modelId: modelA, formatFp: "v1-a", dimensions: 4 });
    const spaceB = ensureEmbedSpace(db, { modelId: modelB, formatFp: "v1-b", dimensions: 4 });

    const vecA = unitVec([1, 0, 0, 0]);
    const vecB = unitVec([0, 1, 0, 0]);

    // Step 1: Embed with model A (mirrored to legacy).
    commitDocumentManifest(db, {
      docHash: "doc-aba",
      spaceId: spaceA.id,
      chunkerFp: fpA,
      state: "complete",
      chunks: [{ seq: 0, pos: 0, len: 24, inputHash: "ih-a", embedding: vecA }],
      mirrorLegacy: { model: modelA, embedFingerprint: fpA },
    });

    // Step 2: Switch to model B (mirrored to legacy — content_vectors + vectors_vec now hold model B).
    commitDocumentManifest(db, {
      docHash: "doc-aba",
      spaceId: spaceB.id,
      chunkerFp: fpB,
      state: "complete",
      chunks: [{ seq: 0, pos: 0, len: 24, inputHash: "ih-b", embedding: vecB }],
      mirrorLegacy: { model: modelB, embedFingerprint: fpB },
    });

    // Step 3: Switch active space back to A! Without activeSpaceId, global check sees spaceB matches;
    // WITH activeSpaceId: spaceA.id, drift is caught immediately!
    const driftBefore = checkLedgerDrift(db, { activeSpaceId: spaceA.id });
    expect(driftBefore.hasDrift).toBe(true);
    expect(driftBefore.mismatchedHashes).toEqual(["doc-aba"]);

    // Reconcile legacy mirror back to space A in one atomic transaction.
    const sync1 = syncLegacyMirrorForSpace(db, {
      spaceId: spaceA.id,
      model: modelA,
      embedFingerprint: fpA,
    });
    expect(sync1).toEqual({ syncedDocs: 1 });

    // Legacy content_vectors and vectors_vec now match space A cleanly!
    expect(checkLedgerDrift(db, { activeSpaceId: spaceA.id }).hasDrift).toBe(false);
    const cvRow = db.prepare(`SELECT model, embed_fingerprint FROM content_vectors WHERE hash = 'doc-aba'`).get<{
      model: string;
      embed_fingerprint: string;
    }>();
    expect(cvRow).toEqual({ model: modelA, embed_fingerprint: fpA });

    const vecHit = db.prepare(`
      SELECT hash_seq, distance FROM vectors_vec WHERE embedding MATCH ? AND k = 1
    `).get<{ hash_seq: string; distance: number }>(vecA);
    expect(vecHit?.hash_seq).toBe("doc-aba_0");
    expect(vecHit?.distance).toBeCloseTo(0, 5);

    // Calling syncLegacyMirrorForSpace again when already in sync is a no-op.
    const sync2 = syncLegacyMirrorForSpace(db, {
      spaceId: spaceA.id,
      model: modelA,
      embedFingerprint: fpA,
    });
    expect(sync2).toEqual({ syncedDocs: 0 });
  });
});
