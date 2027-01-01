/**
 * embedding/ledger.ts — Phase 4 Full Embedding Ledger (schema v2).
 *
 * Implements content-addressed embedding spaces (`embed_spaces`), deduplicated
 * chunk vectors (`chunk_vectors`) paired with per-space integer-rowid `vec0`
 * virtual tables (`vec_s<space_id>`), and atomic document manifests
 * (`doc_manifests` + `manifest_chunks`) with single-serving guarantees:
 *
 * - Zero dark window: `commitDocumentManifest` flips `serving = 1` atomically
 *   in a single `IMMEDIATE` transaction while optionally mirroring legacy
 *   `content_vectors` / `vectors_vec` / `content_embedding_empty`.
 * - Non-destructive dimension transitions: `embed_spaces` is keyed by
 *   `(model_id, format_fp, dimensions)` so a model dimension change builds a
 *   fresh `vec_s<newId>` alongside the live space until
 *   `pruneSupersededDimensionSpaces` retires the old space after a clean pass.
 * - Failure isolation: `recordDocumentManifestFailure` records attempts and
 *   `retry_after` without ever mutating an existing `serving = 1` manifest.
 * - Forward-compatibility handshake: `assertSchemaVersionSupported` refuses
 *   writes on databases created by newer QMD binaries (`QmdError("schema_too_new")`).
 * - Safe v1 -> v2 backfill: `migrateToEmbeddingLedger` defers without stamping
 *   `user_version = 2` if `sqlite-vec` is unavailable and legacy rows exist,
 *   writes a validated SQLite snapshot to `<dbPath>.pre-v2.bak` via `VACUUM INTO`,
 *   backfills complete legacy vectors (verifying non-semantic source coverage)
 *   and empty markers, leaves legacy tables intact for one minor, and stamps
 *   `PRAGMA user_version = 2` atomically.
 */

import { createHash } from "node:crypto";
import {
  closeSync,
  existsSync,
  openSync,
  readdirSync,
  readSync,
  renameSync,
  rmSync,
  statSync,
} from "node:fs";
import { basename, dirname, join } from "node:path";
import type { Database } from "../db.js";
import { EmbedError, QmdError } from "../errors.js";
import {
  EMBED_CONTEXT_SIZE,
  formatDocForEmbedding,
  formatQueryForEmbedding,
} from "../llm.js";
import { SEMANTIC_CHUNKING_VERSION } from "../semantic-chunking.js";
import { computeEmbeddingSpaceFingerprint } from "./input-cache.js";

export const LEDGER_SCHEMA_VERSION = 2;

const SQL_IN_BATCH_SIZE = 400;
const SQLITE_VEC_MAX_K = 4096;
const SQLITE_MAGIC_HEADER = Buffer.from("SQLite format 3\0", "ascii");
const SQLITE_MIN_HEADER_BYTES = 100;

export type ChunkStrategy = "auto" | "regex" | "semantic";

export const CHUNK_SIZE_TOKENS = 900;
export const CHUNK_OVERLAP_TOKENS = Math.floor(CHUNK_SIZE_TOKENS * 0.15);

const EMBED_FINGERPRINT_PROBE_QUERY = "__qmd_embedding_query_probe__";
const EMBED_FINGERPRINT_PROBE_TITLE = "__qmd_embedding_title_probe__";
const EMBED_FINGERPRINT_PROBE_DOC = "__qmd_embedding_document_probe__";

export const LEGACY_CONTENT_VECTOR_COLUMNS: ReadonlyArray<{ name: string; definition: string }> = [
  { name: "seq", definition: "INTEGER NOT NULL DEFAULT 0" },
  { name: "pos", definition: "INTEGER NOT NULL DEFAULT 0" },
  { name: "chunk_len", definition: "INTEGER NOT NULL DEFAULT 0" },
  { name: "model", definition: "TEXT NOT NULL DEFAULT ''" },
  { name: "embed_fingerprint", definition: "TEXT NOT NULL DEFAULT ''" },
  { name: "total_chunks", definition: "INTEGER NOT NULL DEFAULT 1" },
  { name: "embedded_at", definition: "TEXT NOT NULL DEFAULT ''" },
];

const repairedLegacyContentVectorDbs = new WeakSet<Database>();

export type EmbedSpaceRow = {
  id: number;
  modelId: string;
  formatFp: string;
  dimensions: number;
  createdAt: string;
};

export type LedgerChunkInput = {
  seq: number;
  pos: number;
  len: number;
  inputHash: string;
  embedding: Float32Array;
};

export type MirrorLegacyOptions = {
  model: string;
  embedFingerprint: string;
  ensureLegacyVecTable?: (dims: number) => void;
};

export type CommitDocumentManifestParams = {
  docHash: string;
  spaceId: number;
  chunkerFp: string;
  state: "complete" | "empty";
  chunks: readonly LedgerChunkInput[];
  now?: string;
  requireActiveDocument?: boolean;
  mirrorLegacy?: MirrorLegacyOptions;
};

export type CommitManifestResult = {
  committed: boolean;
  manifestId: number | null;
  vectorsInserted: number;
  vectorsReused: number;
};

export type RecordManifestFailureParams = {
  docHash: string;
  spaceId: number;
  chunkerFp: string;
  error: string;
  retryAfter?: string | null;
  now?: string;
};

export type DocumentAttemptInfo = {
  attempts: number;
  retryAfter: string | null;
  lastError: string | null;
};

export type MigrationOptions = {
  dbPath?: string;
  createBackup?: boolean;
  now?: string;
  resolveFormatFp?: (modelId: string) => string;
  isSemanticFingerprint?: (modelId: string, embedFingerprint: string) => boolean;
};

export type MigrationResult = {
  migrated: boolean;
  backupPath: string | null;
  spacesMigrated: number;
  manifestsMigrated: number;
  vectorsMigrated: number;
};

export type GcLedgerResult = {
  manifestsRemoved: number;
  vectorsRemoved: number;
};

export type ServingManifestSpan = {
  seq: number;
  pos: number;
  len: number;
};

export type CheckLedgerDriftOptions = {
  activeSpaceId?: number;
};

export type LedgerDriftReport = {
  ledgerPresent: boolean;
  schemaVersion: number;
  hasDrift: boolean;
  legacyOnlyHashes: string[];
  ledgerOnlyHashes: string[];
  mismatchedHashes: string[];
};

export type SyncLegacyMirrorParams = {
  spaceId: number;
  model: string;
  embedFingerprint: string;
  ensureLegacyVecTable?: (dims: number) => void;
  now?: string;
};

export type SyncLegacyMirrorResult = {
  syncedDocs: number;
};

export type ScanLedgerVectorsParams = {
  spaceId: number;
  queryEmbedding: Float32Array;
  k: number;
  allowedVectorIds?: readonly number[];
};

export type LedgerVectorMatch = {
  vectorId: number;
  distance: number;
};

type RawSpaceRow = {
  id: number;
  model_id: string;
  format_fp: string;
  dimensions: number;
  created_at: string;
};

function mapSpaceRow(row: RawSpaceRow): EmbedSpaceRow {
  return {
    id: Number(row.id),
    modelId: row.model_id,
    formatFp: row.format_fp,
    dimensions: Number(row.dimensions),
    createdAt: row.created_at,
  };
}

function encodeEmbeddingBlob(embedding: Float32Array): Uint8Array {
  return new Uint8Array(embedding.buffer, embedding.byteOffset, embedding.byteLength);
}

function toContiguousFloat32(embedding: Float32Array): Float32Array {
  if (embedding.byteOffset === 0 && embedding.byteLength === embedding.buffer.byteLength) {
    return embedding;
  }
  return new Float32Array(embedding);
}

function decodeEmbeddingBlob(raw: Uint8Array, expectedDimensions?: number): Float32Array | null {
  if (raw.byteLength === 0 || raw.byteLength % 4 !== 0) return null;
  const dims = raw.byteLength / 4;
  if (expectedDimensions !== undefined && dims !== expectedDimensions) return null;
  const copy = new Uint8Array(raw.byteLength);
  copy.set(raw);
  return new Float32Array(copy.buffer);
}

function getErrorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

function isAlreadyExistsError(err: unknown): boolean {
  return /already exists/i.test(getErrorMessage(err));
}

function isMissingVecModuleError(err: unknown): boolean {
  return /no such module:\s*vec0/i.test(getErrorMessage(err));
}

function tableExists(db: Database, name: string): boolean {
  const row = db.prepare(
    `SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?`,
  ).get(name);
  return row != null;
}

function isSqliteVecLoaded(db: Database): boolean {
  try {
    db.prepare(`SELECT vec_version()`).get();
    return true;
  } catch {
    return false;
  }
}

export function getVecTableDimensions(
  db: Database,
  tableName: string,
  options?: { requiredSubstrings?: readonly string[] },
): number | null {
  const row = db.prepare(
    `SELECT sql FROM sqlite_master WHERE type = 'table' AND name = ?`,
  ).get<{ sql?: string }>(tableName);
  if (!row?.sql) return null;
  if (options?.requiredSubstrings?.some(sub => !row.sql!.includes(sub))) return null;
  const match = row.sql.match(/float\[(\d+)\]/i);
  if (!match?.[1]) return null;
  const parsed = Number.parseInt(match[1], 10);
  return Number.isInteger(parsed) && parsed > 0 ? parsed : null;
}

function getColumnSet(db: Database, tableName: string): Set<string> {
  const cols = db.prepare(`PRAGMA table_info(${tableName})`).all<{ name?: string }>();
  return new Set(cols.map(c => (c.name ?? "").toLowerCase()).filter(Boolean));
}

/**
 * Idempotently ensure legacy `content_vectors` has every column expected by
 * mirror writes (`seq`, `pos`, `chunk_len`, `model`, `embed_fingerprint`,
 * `total_chunks`, `embedded_at`). Cached per Database instance unless `force` is set.
 */
export function ensureLegacyContentVectorColumns(
  db: Database,
  options?: { force?: boolean },
): void {
  if (!options?.force && repairedLegacyContentVectorDbs.has(db)) return;
  if (!tableExists(db, "content_vectors")) return;

  const existing = getColumnSet(db, "content_vectors");
  for (const column of LEGACY_CONTENT_VECTOR_COLUMNS) {
    if (existing.has(column.name)) continue;
    try {
      db.exec(`ALTER TABLE content_vectors ADD COLUMN ${column.name} ${column.definition}`);
    } catch (err) {
      if (!/duplicate column name/i.test(getErrorMessage(err))) {
        throw err;
      }
    }
  }
  repairedLegacyContentVectorDbs.add(db);
}

export function computeEmbeddingFingerprint(
  modelId: string,
  chunkStrategy: ChunkStrategy = "regex",
): string {
  const significant = [
    `model:${modelId}`,
    `context_tokens:${EMBED_CONTEXT_SIZE}`,
    `query:${formatQueryForEmbedding(EMBED_FINGERPRINT_PROBE_QUERY, modelId)}`,
    `doc:${formatDocForEmbedding(EMBED_FINGERPRINT_PROBE_DOC, EMBED_FINGERPRINT_PROBE_TITLE, modelId)}`,
    `chunk_tokens:${CHUNK_SIZE_TOKENS}`,
    `chunk_overlap_tokens:${CHUNK_OVERLAP_TOKENS}`,
  ];
  // Regex is the default; other chunking strategies add their own identity.
  if (chunkStrategy !== "regex") significant.push(`chunk_strategy:${chunkStrategy}`);
  if (chunkStrategy === "semantic") significant.push(`semantic_chunking_version:${SEMANTIC_CHUNKING_VERSION}`);
  // Namespace full-input vectors separately from the old unversioned hashes.
  return `v2-${createHash("sha256").update(significant.join("\n")).digest("hex").slice(0, 6)}`;
}

function ensureSpaceVecTable(db: Database, spaceId: number, dimensions: number): string {
  const tableName = spaceVecTableName(spaceId);
  if (!Number.isInteger(dimensions) || dimensions < 1) {
    throw new EmbedError(
      "backend_unavailable",
      `Invalid embedding dimensions for space ${spaceId}: ${String(dimensions)}`,
    );
  }
  const existingDims = getVecTableDimensions(db, tableName);
  if (existingDims !== null) {
    if (existingDims !== dimensions) {
      throw new EmbedError(
        "backend_unavailable",
        `Embedding dimension mismatch for ${tableName}: existing table has ${existingDims}d, expected ${dimensions}d.`,
      );
    }
    return tableName;
  }

  try {
    db.exec(
      `CREATE VIRTUAL TABLE IF NOT EXISTS ${tableName} USING vec0(embedding float[${dimensions}] distance_metric=cosine)`,
    );
  } catch (err) {
    if (isAlreadyExistsError(err) && tableExists(db, tableName)) {
      const racedDims = getVecTableDimensions(db, tableName);
      if (racedDims !== null && racedDims !== dimensions) {
        throw new EmbedError(
          "backend_unavailable",
          `Embedding dimension mismatch for ${tableName}: existing table has ${racedDims}d, expected ${dimensions}d.`,
        );
      }
      return tableName;
    }
    if (isMissingVecModuleError(err)) {
      throw new EmbedError(
        "backend_unavailable",
        `sqlite-vec extension is not loaded; cannot create ${tableName}.`,
        { cause: err },
      );
    }
    throw err;
  }
  return tableName;
}

function upsertSpaceVecRow(
  db: Database,
  tableName: string,
  vectorId: number,
  embedding: Float32Array,
  overwrite = false,
): void {
  // sqlite-vec requires BigInt for integer primary key bindings under better-sqlite3,
  // and ignores INSERT OR IGNORE / OR REPLACE clauses (throws UNIQUE constraint failed).
  const rowid = BigInt(vectorId);
  const exists = db.prepare(`SELECT 1 FROM ${tableName} WHERE rowid = ?`).get(rowid);
  if (exists != null) {
    if (!overwrite) return;
    db.prepare(`DELETE FROM ${tableName} WHERE rowid = ?`).run(rowid);
  }
  db.prepare(`INSERT INTO ${tableName} (rowid, embedding) VALUES (?, ?)`).run(
    rowid,
    toContiguousFloat32(embedding),
  );
}

// =============================================================================
// 1. Schema Version & Forward-Compatibility Handshake
// =============================================================================

/**
 * Read SQLite's `PRAGMA user_version` as an integer.
 */
export function getLedgerSchemaVersion(db: Database): number {
  const row = db.prepare(`PRAGMA user_version`).get() as Record<string, number> | undefined;
  const value = row ? Object.values(row)[0] : 0;
  return typeof value === "number" ? value : Number(value) || 0;
}

/**
 * Forward-compatibility handshake: refuse writes on databases created by a
 * newer QMD binary whose schema version exceeds `maxVersion`.
 */
export function assertSchemaVersionSupported(
  db: Database,
  maxVersion: number = LEDGER_SCHEMA_VERSION,
): void {
  const version = getLedgerSchemaVersion(db);
  if (version > maxVersion) {
    throw new QmdError(
      "schema_too_new",
      `Database schema version ${version} is newer than this QMD binary supports (max supported: ${maxVersion}). Upgrade QMD before writing to this database.`,
    );
  }
}

/**
 * Fast read-only check for whether the v2 embedding ledger tables exist.
 */
export function hasLedgerTables(db: Database): boolean {
  const row = db.prepare(`
    SELECT COUNT(*) AS count
    FROM sqlite_master
    WHERE type = 'table'
      AND name IN ('embed_spaces', 'chunk_vectors', 'doc_manifests', 'manifest_chunks')
  `).get<{ count: number }>();
  return Number(row?.count ?? 0) === 4;
}

/**
 * Idempotently create the v2 embedding ledger tables and indexes.
 */
export function ensureLedgerTables(db: Database): void {
  assertSchemaVersionSupported(db);

  db.exec(`
    CREATE TABLE IF NOT EXISTS embed_spaces (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      model_id TEXT NOT NULL,
      format_fp TEXT NOT NULL,
      dimensions INTEGER NOT NULL,
      created_at TEXT NOT NULL,
      UNIQUE(model_id, format_fp, dimensions)
    )
  `);

  db.exec(`
    CREATE TABLE IF NOT EXISTS chunk_vectors (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      space_id INTEGER NOT NULL REFERENCES embed_spaces(id) ON DELETE CASCADE,
      input_hash TEXT NOT NULL,
      embedding BLOB NOT NULL,
      used_at TEXT NOT NULL,
      UNIQUE(space_id, input_hash)
    )
  `);

  db.exec(`
    CREATE TABLE IF NOT EXISTS doc_manifests (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      doc_hash TEXT NOT NULL REFERENCES content(hash) ON DELETE CASCADE,
      space_id INTEGER NOT NULL REFERENCES embed_spaces(id) ON DELETE CASCADE,
      chunker_fp TEXT NOT NULL,
      state TEXT NOT NULL CHECK (state IN ('complete', 'empty', 'failed')),
      serving INTEGER NOT NULL DEFAULT 0,
      attempts INTEGER NOT NULL DEFAULT 0,
      last_error TEXT,
      retry_after TEXT,
      updated_at TEXT NOT NULL,
      UNIQUE(doc_hash, space_id, chunker_fp)
    )
  `);

  db.exec(`
    CREATE UNIQUE INDEX IF NOT EXISTS idx_doc_manifests_one_serving
    ON doc_manifests(doc_hash, space_id) WHERE serving = 1
  `);

  db.exec(`
    CREATE INDEX IF NOT EXISTS idx_doc_manifests_serving_space
    ON doc_manifests(space_id, serving, state)
  `);

  db.exec(`
    CREATE TABLE IF NOT EXISTS manifest_chunks (
      manifest_id INTEGER NOT NULL REFERENCES doc_manifests(id) ON DELETE CASCADE,
      seq INTEGER NOT NULL,
      pos INTEGER NOT NULL,
      len INTEGER NOT NULL,
      vector_id INTEGER NOT NULL REFERENCES chunk_vectors(id),
      PRIMARY KEY (manifest_id, seq)
    ) WITHOUT ROWID
  `);

  db.exec(`
    CREATE INDEX IF NOT EXISTS idx_manifest_chunks_by_vector
    ON manifest_chunks(vector_id)
  `);
}

// =============================================================================
// 2. Space Management & Per-Space Integer-Rowid vec0 Tables
// =============================================================================

/**
 * Deterministic SQL identifier for a space's integer-rowid `vec0` table.
 */
export function spaceVecTableName(spaceId: number): string {
  if (!Number.isSafeInteger(spaceId) || spaceId < 1) {
    throw new QmdError(
      "invalid_space_id",
      `Embedding space ID must be a positive safe integer, got: ${String(spaceId)}`,
    );
  }
  return `vec_s${spaceId}`;
}

/**
 * Fetch or create an embedding space `(model_id, format_fp, dimensions)` and its
 * backing `vec_s<id>` virtual table. Distinct dimensions for the same model URI
 * receive distinct spaces so forced dimension upgrades never wipe live vectors
 * before the replacement space finishes building.
 */
export function ensureEmbedSpace(
  db: Database,
  params: { modelId: string; formatFp: string; dimensions: number; now?: string },
): EmbedSpaceRow {
  ensureLedgerTables(db);
  if (!Number.isInteger(params.dimensions) || params.dimensions < 1) {
    throw new EmbedError(
      "backend_unavailable",
      `Invalid embedding dimensions for model ${params.modelId}: ${String(params.dimensions)}`,
    );
  }
  const now = params.now ?? new Date().toISOString();

  return db.transaction(() => {
    const existing = db.prepare(`
      SELECT id, model_id, format_fp, dimensions, created_at
      FROM embed_spaces
      WHERE model_id = ? AND format_fp = ? AND dimensions = ?
    `).get<RawSpaceRow>(params.modelId, params.formatFp, params.dimensions);

    if (existing) {
      const mapped = mapSpaceRow(existing);
      ensureSpaceVecTable(db, mapped.id, mapped.dimensions);
      return mapped;
    }

    db.prepare(`
      INSERT INTO embed_spaces (model_id, format_fp, dimensions, created_at)
      VALUES (?, ?, ?, ?)
    `).run(params.modelId, params.formatFp, params.dimensions, now);

    const inserted = db.prepare(`
      SELECT id, model_id, format_fp, dimensions, created_at
      FROM embed_spaces
      WHERE model_id = ? AND format_fp = ? AND dimensions = ?
    `).get<RawSpaceRow>(params.modelId, params.formatFp, params.dimensions);
    if (!inserted) {
      throw new QmdError(
        "space_create_failed",
        `Failed to create embedding space for (${params.modelId}, ${params.formatFp}, ${params.dimensions}d)`,
      );
    }
    const mapped = mapSpaceRow(inserted);
    ensureSpaceVecTable(db, mapped.id, mapped.dimensions);
    return mapped;
  }).immediate();
}

/**
 * Read-only lookup for an embedding space without creating any tables.
 * - When `dimensions` is supplied, matches exact `(modelId, formatFp?, dimensions)`.
 * - When `dimensions` is omitted, prefers populated spaces with serving manifests
 *   and breaks ties by newest space (`id DESC`).
 */
export function findEmbedSpace(
  db: Database,
  modelId: string,
  formatFp?: string,
  dimensions?: number,
): EmbedSpaceRow | null {
  if (!hasLedgerTables(db)) return null;

  if (formatFp !== undefined && dimensions !== undefined) {
    const row = db.prepare(`
      SELECT id, model_id, format_fp, dimensions, created_at
      FROM embed_spaces
      WHERE model_id = ? AND format_fp = ? AND dimensions = ?
      LIMIT 1
    `).get<RawSpaceRow>(modelId, formatFp, dimensions);
    return row ? mapSpaceRow(row) : null;
  }

  if (formatFp !== undefined) {
    const row = db.prepare(`
      SELECT s.id, s.model_id, s.format_fp, s.dimensions, s.created_at
      FROM embed_spaces s
      WHERE s.model_id = ? AND s.format_fp = ?
      ORDER BY
        EXISTS (
          SELECT 1 FROM doc_manifests m
          WHERE m.space_id = s.id AND m.serving = 1 AND m.state = 'complete'
        ) DESC,
        s.id DESC
      LIMIT 1
    `).get<RawSpaceRow>(modelId, formatFp);
    return row ? mapSpaceRow(row) : null;
  }

  if (dimensions !== undefined) {
    const row = db.prepare(`
      SELECT s.id, s.model_id, s.format_fp, s.dimensions, s.created_at
      FROM embed_spaces s
      WHERE s.model_id = ? AND s.dimensions = ?
      ORDER BY
        EXISTS (
          SELECT 1 FROM doc_manifests m
          WHERE m.space_id = s.id AND m.serving = 1 AND m.state = 'complete'
        ) DESC,
        s.id DESC
      LIMIT 1
    `).get<RawSpaceRow>(modelId, dimensions);
    return row ? mapSpaceRow(row) : null;
  }

  const row = db.prepare(`
    SELECT s.id, s.model_id, s.format_fp, s.dimensions, s.created_at
    FROM embed_spaces s
    WHERE s.model_id = ?
    ORDER BY
      EXISTS (
        SELECT 1 FROM doc_manifests m
        WHERE m.space_id = s.id AND m.serving = 1 AND m.state = 'complete'
      ) DESC,
      s.id DESC
    LIMIT 1
  `).get<RawSpaceRow>(modelId);
  return row ? mapSpaceRow(row) : null;
}

/**
 * Retire superseded dimension spaces for `(modelId, formatFp)` whose `id != keepSpaceId`.
 * Intended to be called ONLY after a forced dimension migration completes with 0 failures.
 */
export function pruneSupersededDimensionSpaces(
  db: Database,
  keepSpaceId: number,
  modelId: string,
  formatFp: string,
): number {
  assertSchemaVersionSupported(db);
  spaceVecTableName(keepSpaceId);
  if (!hasLedgerTables(db)) return 0;

  return db.transaction(() => {
    const superseded = db.prepare(`
      SELECT id FROM embed_spaces
      WHERE model_id = ? AND format_fp = ? AND id != ?
      ORDER BY id ASC
    `).all<{ id: number }>(modelId, formatFp, keepSpaceId);

    if (superseded.length === 0) return 0;

    for (const row of superseded) {
      const oldSpaceId = Number(row.id);
      const vecTable = spaceVecTableName(oldSpaceId);

      // Explicitly remove child rows so cleanup works even if foreign_keys pragma is OFF.
      db.prepare(`
        DELETE FROM manifest_chunks
        WHERE manifest_id IN (
          SELECT id FROM doc_manifests WHERE space_id = ?
        )
      `).run(oldSpaceId);
      db.prepare(`DELETE FROM doc_manifests WHERE space_id = ?`).run(oldSpaceId);
      db.prepare(`DELETE FROM chunk_vectors WHERE space_id = ?`).run(oldSpaceId);
      if (tableExists(db, vecTable)) {
        db.exec(`DROP TABLE IF EXISTS ${vecTable}`);
      }
      db.prepare(`DELETE FROM embed_spaces WHERE id = ?`).run(oldSpaceId);
    }

    return superseded.length;
  }).immediate();
}

// =============================================================================
// 3. Atomic commitDocumentManifest (Zero Dark Window)
// =============================================================================

function mirrorManifestToLegacyTables(
  db: Database,
  params: {
    docHash: string;
    state: "complete" | "empty";
    chunks: readonly LedgerChunkInput[];
    dimensions: number;
    now: string;
    mirror: MirrorLegacyOptions;
  },
): void {
  const hasContentVectors = tableExists(db, "content_vectors");
  if (hasContentVectors) {
    ensureLegacyContentVectorColumns(db);
  }

  let hasEmptyTable = tableExists(db, "content_embedding_empty");
  if (!hasEmptyTable && params.state === "empty") {
    db.exec(`
      CREATE TABLE IF NOT EXISTS content_embedding_empty (
        hash TEXT NOT NULL REFERENCES content(hash) ON DELETE CASCADE,
        model TEXT NOT NULL,
        embed_fingerprint TEXT NOT NULL,
        PRIMARY KEY (hash, model, embed_fingerprint)
      )
    `);
    hasEmptyTable = true;
  }

  let legacyVecDims = getVecTableDimensions(db, "vectors_vec");
  if (
    params.state === "complete"
    && legacyVecDims === null
    && params.mirror.ensureLegacyVecTable
  ) {
    params.mirror.ensureLegacyVecTable(params.dimensions);
    legacyVecDims = getVecTableDimensions(db, "vectors_vec");
  }
  const canWriteLegacyVec = legacyVecDims !== null && legacyVecDims === params.dimensions;

  if (hasContentVectors) {
    const existingSeqs = db.prepare(
      `SELECT seq FROM content_vectors WHERE hash = ?`,
    ).all<{ seq: number }>(params.docHash);

    if (canWriteLegacyVec && existingSeqs.length > 0) {
      const delVec = db.prepare(`DELETE FROM vectors_vec WHERE hash_seq = ?`);
      for (const row of existingSeqs) {
        delVec.run(`${params.docHash}_${row.seq}`);
      }
    }

    db.prepare(`DELETE FROM content_vectors WHERE hash = ?`).run(params.docHash);

    if (params.state === "complete") {
      const totalChunks = params.chunks.length;
      const insertContentVector = db.prepare(`
        INSERT INTO content_vectors (
          hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
      `);
      const deleteVec = canWriteLegacyVec
        ? db.prepare(`DELETE FROM vectors_vec WHERE hash_seq = ?`)
        : null;
      const insertVec = canWriteLegacyVec
        ? db.prepare(`INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)`)
        : null;

      for (const chunk of params.chunks) {
        insertContentVector.run(
          params.docHash,
          chunk.seq,
          chunk.pos,
          chunk.len,
          params.mirror.model,
          params.mirror.embedFingerprint,
          totalChunks,
          params.now,
        );
        if (deleteVec && insertVec) {
          const hashSeq = `${params.docHash}_${chunk.seq}`;
          deleteVec.run(hashSeq);
          insertVec.run(hashSeq, toContiguousFloat32(chunk.embedding));
        }
      }
    }
  }

  if (hasEmptyTable) {
    if (params.state === "empty") {
      db.prepare(`
        INSERT OR IGNORE INTO content_embedding_empty (hash, model, embed_fingerprint)
        VALUES (?, ?, ?)
      `).run(params.docHash, params.mirror.model, params.mirror.embedFingerprint);
    } else {
      db.prepare(`
        DELETE FROM content_embedding_empty
        WHERE hash = ? AND model = ? AND embed_fingerprint = ?
      `).run(params.docHash, params.mirror.model, params.mirror.embedFingerprint);
    }
  }
}

/**
 * Atomically commit a document's new serving manifest in a single `IMMEDIATE`
 * transaction:
 * 1. Verifies `content` (and active `documents` when `requireActiveDocument` is set).
 * 2. Upserts deduplicated `chunk_vectors` + `vec_s<spaceId>` rows.
 * 3. Flips `serving = 1` from any prior manifest for `(doc_hash, space_id)` to
 *    the new manifest, replaces its `manifest_chunks`, and removes superseded
 *    non-serving manifests.
 * 4. Optionally mirrors into legacy `content_vectors` / `vectors_vec` /
 *    `content_embedding_empty` inside the same transaction.
 */
export function commitDocumentManifest(
  db: Database,
  params: CommitDocumentManifestParams,
): CommitManifestResult {
  ensureLedgerTables(db);
  const vecTable = spaceVecTableName(params.spaceId);

  if (params.state === "complete" && params.chunks.length === 0) {
    throw new QmdError(
      "invalid_manifest",
      "Cannot commit a 'complete' manifest with zero chunks; pass state: 'empty' instead.",
    );
  }
  if (params.state === "empty" && params.chunks.length > 0) {
    throw new QmdError(
      "invalid_manifest",
      "Cannot commit an 'empty' manifest with non-empty chunks.",
    );
  }

  const orderedChunks = [...params.chunks].sort((a, b) => a.seq - b.seq);
  for (let i = 0; i < orderedChunks.length; i++) {
    const chunk = orderedChunks[i]!;
    if (chunk.seq !== i) {
      throw new QmdError(
        "invalid_manifest",
        `Manifest chunks must have contiguous seq 0..${orderedChunks.length - 1}; found seq=${chunk.seq} at index ${i}.`,
      );
    }
    if (!Number.isInteger(chunk.pos) || chunk.pos < 0 || !Number.isInteger(chunk.len) || chunk.len <= 0) {
      throw new QmdError(
        "invalid_manifest",
        `Invalid chunk span at seq=${chunk.seq}: pos=${chunk.pos}, len=${chunk.len}.`,
      );
    }
  }

  const now = params.now ?? new Date().toISOString();

  return db.transaction(() => {
    const space = db.prepare(`
      SELECT id, model_id, format_fp, dimensions, created_at
      FROM embed_spaces
      WHERE id = ?
    `).get<RawSpaceRow>(params.spaceId);
    if (!space) {
      throw new QmdError("space_not_found", `Embedding space ${params.spaceId} does not exist.`);
    }
    const spaceDims = Number(space.dimensions);
    for (const chunk of orderedChunks) {
      if (chunk.embedding.length !== spaceDims) {
        throw new EmbedError(
          "backend_unavailable",
          `Chunk ${chunk.seq} embedding dimension ${chunk.embedding.length} does not match space ${params.spaceId} (${spaceDims}d).`,
        );
      }
    }

    const contentExists = db.prepare(
      `SELECT 1 FROM content WHERE hash = ? LIMIT 1`,
    ).get(params.docHash);
    if (contentExists == null) {
      return { committed: false, manifestId: null, vectorsInserted: 0, vectorsReused: 0 };
    }

    if (params.requireActiveDocument) {
      const activeDoc = db.prepare(
        `SELECT 1 FROM documents WHERE hash = ? AND active = 1 LIMIT 1`,
      ).get(params.docHash);
      if (activeDoc == null) {
        return { committed: false, manifestId: null, vectorsInserted: 0, vectorsReused: 0 };
      }
    }

    if (orderedChunks.length > 0) {
      ensureSpaceVecTable(db, params.spaceId, spaceDims);
    }

    const findChunkVector = db.prepare(`
      SELECT id, embedding FROM chunk_vectors WHERE space_id = ? AND input_hash = ?
    `);
    const isVectorPinnedByOtherServingDoc = db.prepare(`
      SELECT 1
      FROM manifest_chunks mc
      JOIN doc_manifests m ON m.id = mc.manifest_id
      WHERE mc.vector_id = ?
        AND m.serving = 1
        AND m.doc_hash != ?
      LIMIT 1
    `);
    const archiveSupersededChunkHash = db.prepare(`
      UPDATE chunk_vectors SET input_hash = ? WHERE id = ?
    `);
    const insertChunkVector = db.prepare(`
      INSERT INTO chunk_vectors (space_id, input_hash, embedding, used_at)
      VALUES (?, ?, ?, ?)
    `);
    const touchChunkVector = db.prepare(`
      UPDATE chunk_vectors SET used_at = ? WHERE id = ?
    `);
    const overwriteChunkVector = db.prepare(`
      UPDATE chunk_vectors SET embedding = ?, used_at = ? WHERE id = ?
    `);

    const resolvedVectorIds: number[] = [];
    let vectorsInserted = 0;
    let vectorsReused = 0;

    for (const chunk of orderedChunks) {
      const existingVec = findChunkVector.get<{ id: number; embedding: Uint8Array }>(
        params.spaceId,
        chunk.inputHash,
      );
      const newBlob = encodeEmbeddingBlob(chunk.embedding);
      let vectorId: number;
      let shouldOverwriteVecRow = false;
      if (existingVec) {
        const existingId = Number(existingVec.id);
        const existingBytes = existingVec.embedding instanceof Uint8Array ? existingVec.embedding : null;
        const bytesMatch = existingBytes !== null
          && existingBytes.byteLength === newBlob.byteLength
          && Buffer.compare(existingBytes, newBlob) === 0;
        if (bytesMatch) {
          vectorId = existingId;
          touchChunkVector.run(now, vectorId);
          vectorsReused += 1;
        } else if (isVectorPinnedByOtherServingDoc.get(existingId, params.docHash) != null) {
          // Copy-on-write supersede (Astra R4 #1): another document still serves `existingId`.
          // Archive its `input_hash` in place so its `id` and `vec_s<spaceId>` row remain untouched
          // for the sibling's serving manifest, then insert a fresh vector row for the new generation.
          // Once the sibling commits its replacement, `gcEmbeddingLedger` reclaims the archived row.
          archiveSupersededChunkHash.run(`${chunk.inputHash}#superseded:${existingId}`, existingId);
          const info = insertChunkVector.run(params.spaceId, chunk.inputHash, newBlob, now);
          vectorId = Number(info.lastInsertRowid);
          vectorsInserted += 1;
        } else {
          vectorId = existingId;
          overwriteChunkVector.run(newBlob, now, vectorId);
          shouldOverwriteVecRow = true;
          vectorsReused += 1;
        }
      } else {
        const info = insertChunkVector.run(params.spaceId, chunk.inputHash, newBlob, now);
        vectorId = Number(info.lastInsertRowid);
        vectorsInserted += 1;
      }
      upsertSpaceVecRow(db, vecTable, vectorId, chunk.embedding, shouldOverwriteVecRow);
      resolvedVectorIds.push(vectorId);
    }

    // Demote any existing serving manifest for (doc_hash, space_id) before promoting the new one.
    db.prepare(`
      UPDATE doc_manifests
      SET serving = 0, updated_at = ?
      WHERE doc_hash = ? AND space_id = ? AND serving = 1
    `).run(now, params.docHash, params.spaceId);

    db.prepare(`
      INSERT INTO doc_manifests (
        doc_hash, space_id, chunker_fp, state, serving, attempts, last_error, retry_after, updated_at
      ) VALUES (?, ?, ?, ?, 1, 0, NULL, NULL, ?)
      ON CONFLICT(doc_hash, space_id, chunker_fp) DO UPDATE SET
        state = excluded.state,
        serving = 1,
        attempts = 0,
        last_error = NULL,
        retry_after = NULL,
        updated_at = excluded.updated_at
    `).run(params.docHash, params.spaceId, params.chunkerFp, params.state, now);

    const manifestRow = db.prepare(`
      SELECT id FROM doc_manifests
      WHERE doc_hash = ? AND space_id = ? AND chunker_fp = ?
    `).get<{ id: number }>(params.docHash, params.spaceId, params.chunkerFp);
    if (!manifestRow) {
      throw new QmdError(
        "manifest_commit_failed",
        `Failed to load committed manifest for (${params.docHash}, space=${params.spaceId}, chunker=${params.chunkerFp}).`,
      );
    }
    const manifestId = Number(manifestRow.id);

    db.prepare(`DELETE FROM manifest_chunks WHERE manifest_id = ?`).run(manifestId);

    if (orderedChunks.length > 0) {
      const insertManifestChunk = db.prepare(`
        INSERT INTO manifest_chunks (manifest_id, seq, pos, len, vector_id)
        VALUES (?, ?, ?, ?, ?)
      `);
      for (let i = 0; i < orderedChunks.length; i++) {
        const chunk = orderedChunks[i]!;
        insertManifestChunk.run(manifestId, chunk.seq, chunk.pos, chunk.len, resolvedVectorIds[i]!);
      }
    }

    // Remove superseded non-serving manifests for (doc_hash, space_id).
    // Also clean their manifest_chunks explicitly in case foreign_keys pragma is OFF.
    db.prepare(`
      DELETE FROM manifest_chunks
      WHERE manifest_id IN (
        SELECT id FROM doc_manifests
        WHERE doc_hash = ? AND space_id = ? AND id != ? AND serving = 0
      )
    `).run(params.docHash, params.spaceId, manifestId);

    db.prepare(`
      DELETE FROM doc_manifests
      WHERE doc_hash = ? AND space_id = ? AND id != ? AND serving = 0
    `).run(params.docHash, params.spaceId, manifestId);

    if (params.mirrorLegacy) {
      mirrorManifestToLegacyTables(db, {
        docHash: params.docHash,
        state: params.state,
        chunks: orderedChunks,
        dimensions: spaceDims,
        now,
        mirror: params.mirrorLegacy,
      });
    }

    return {
      committed: true,
      manifestId,
      vectorsInserted,
      vectorsReused,
    };
  }).immediate();
}

// =============================================================================
// 4. Failure Recording & Attempts-Ordered Pending Selection
// =============================================================================

/**
 * Record an embedding failure for `(doc_hash, space_id, chunker_fp)` without
 * ever disturbing any existing `serving = 1` manifest for that document.
 */
export function recordDocumentManifestFailure(
  db: Database,
  params: RecordManifestFailureParams,
): void {
  ensureLedgerTables(db);
  const now = params.now ?? new Date().toISOString();

  db.transaction(() => {
    const contentExists = db.prepare(
      `SELECT 1 FROM content WHERE hash = ? LIMIT 1`,
    ).get(params.docHash);
    if (contentExists == null) return;

    db.prepare(`
      INSERT INTO doc_manifests (
        doc_hash, space_id, chunker_fp, state, serving, attempts, last_error, retry_after, updated_at
      ) VALUES (?, ?, ?, 'failed', 0, 1, ?, ?, ?)
      ON CONFLICT(doc_hash, space_id, chunker_fp) DO UPDATE SET
        state = CASE WHEN doc_manifests.serving = 1 THEN doc_manifests.state ELSE 'failed' END,
        serving = doc_manifests.serving,
        attempts = doc_manifests.attempts + 1,
        last_error = excluded.last_error,
        retry_after = excluded.retry_after,
        updated_at = excluded.updated_at
    `).run(
      params.docHash,
      params.spaceId,
      params.chunkerFp,
      params.error,
      params.retryAfter ?? null,
      now,
    );
  }).immediate();
}

/**
 * Fetch attempt counts and backoff deadlines for `(space_id, chunker_fp)` so
 * `EmbedJob` can sort pending docs by `attempts ASC, path ASC` (poison docs last).
 */
export function getDocumentAttemptCounts(
  db: Database,
  spaceId: number,
  chunkerFp: string,
): Map<string, DocumentAttemptInfo> {
  const result = new Map<string, DocumentAttemptInfo>();
  if (!hasLedgerTables(db)) return result;

  const rows = db.prepare(`
    SELECT doc_hash, attempts, retry_after, last_error
    FROM doc_manifests
    WHERE space_id = ? AND chunker_fp = ? AND attempts > 0
  `).all<{ doc_hash: string; attempts: number; retry_after: string | null; last_error: string | null }>(spaceId, chunkerFp);

  for (const row of rows) {
    result.set(row.doc_hash, {
      attempts: Number(row.attempts),
      retryAfter: row.retry_after ?? null,
      lastError: row.last_error ?? null,
    });
  }
  return result;
}

// =============================================================================
// 5. Pre-Migration Snapshot & v1 -> v2 Backfill Migration
// =============================================================================

function validateSqliteBackupFile(filePath: string): void {
  const stat = statSync(filePath, { throwIfNoEntry: false });
  if (!stat || stat.size < SQLITE_MIN_HEADER_BYTES) {
    throw new QmdError(
      "backup_invalid",
      `Pre-migration SQLite backup at ${filePath} is empty or truncated (${stat?.size ?? 0} bytes).`,
    );
  }
  const header = Buffer.alloc(SQLITE_MAGIC_HEADER.length);
  const fd = openSync(filePath, "r");
  try {
    const bytesRead = readSync(fd, header, 0, header.length, 0);
    if (bytesRead < SQLITE_MAGIC_HEADER.length || !header.equals(SQLITE_MAGIC_HEADER)) {
      throw new QmdError(
        "backup_invalid",
        `Pre-migration SQLite backup at ${filePath} does not have a valid SQLite header.`,
      );
    }
  } finally {
    closeSync(fd);
  }
}

function createPreMigrationBackup(db: Database, dbPath: string): string {
  const backupPath = `${dbPath}.pre-v2.bak`;
  const tempPath = `${backupPath}.tmp-${process.pid}-${Date.now()}`;
  try {
    // Always generate a fresh validated backup and atomically replace any stale/0-byte target.
    db.prepare(`VACUUM INTO ?`).run(tempPath);
    validateSqliteBackupFile(tempPath);
    renameSync(tempPath, backupPath);
    return backupPath;
  } catch (err) {
    try {
      if (existsSync(tempPath)) rmSync(tempPath, { force: true });
    } catch {
      // Ignore temp cleanup errors; surface original backup error.
    }
    throw err;
  }
}

/**
 * Safely remove `${dbPath}.pre-v2.bak` (and any leftover `.pre-v2.bak.tmp-*`
 * staging files) during privacy purges so deleted content does not linger in
 * pre-migration snapshots. Returns true if any backup file was removed.
 */
export function removePreMigrationBackup(dbPath?: string): boolean {
  if (!dbPath || dbPath === ":memory:" || dbPath.startsWith("file::memory:")) {
    return false;
  }
  let removed = false;
  const backupPath = `${dbPath}.pre-v2.bak`;
  if (existsSync(backupPath)) {
    rmSync(backupPath, { force: true });
    removed = true;
  }

  const dir = dirname(dbPath);
  const tmpPrefix = `${basename(dbPath)}.pre-v2.bak.tmp-`;
  if (existsSync(dir)) {
    try {
      for (const entry of readdirSync(dir)) {
        if (!entry.startsWith(tmpPrefix)) continue;
        rmSync(join(dir, entry), { force: true });
        removed = true;
      }
    } catch {
      // Best-effort cleanup of temp staging files.
    }
  }

  return removed;
}

function isOnDiskDbPath(dbPath: string | undefined): dbPath is string {
  if (!dbPath) return false;
  if (dbPath === ":memory:" || dbPath.startsWith("file::memory:")) return false;
  return existsSync(dbPath);
}

function computeMigratedInputHash(embedding: Float32Array): string {
  const digest = createHash("sha256").update(encodeEmbeddingBlob(embedding)).digest("hex");
  return `migrated:${digest}`;
}

function hasCompleteNonSemanticCoverage(
  doc: string,
  spans: ReadonlyArray<{ pos: number; len: number }>,
): boolean {
  const ordered = [...spans].sort((a, b) => a.pos - b.pos);
  let coveredEnd = 0;
  for (const span of ordered) {
    if (span.pos > coveredEnd && doc.slice(coveredEnd, span.pos).trim().length > 0) {
      return false;
    }
    const spanEnd = span.pos + span.len;
    if (spanEnd > coveredEnd) coveredEnd = spanEnd;
  }
  if (doc.slice(coveredEnd).trim().length > 0) {
    return false;
  }
  return true;
}

/**
 * Migrate a v1 database to v2 (`LEDGER_SCHEMA_VERSION = 2`):
 * - Refuses databases whose `user_version > LEDGER_SCHEMA_VERSION`.
 * - Defers cleanly (without throwing or bumping `user_version`) when legacy
 *   embeddings or empty markers exist and `sqlite-vec` is unavailable.
 * - For on-disk DBs with existing legacy embedding rows, writes a fresh
 *   validated SQLite snapshot to `<dbPath>.pre-v2.bak` via `VACUUM INTO`.
 * - Backfills complete `content_vectors` + `vectors_vec` groups (verifying
 *   non-semantic source coverage) and `content_embedding_empty` markers into
 *   `embed_spaces`, `chunk_vectors`, `vec_s<id>`, `doc_manifests (serving = 1)`,
 *   and `manifest_chunks`.
 * - Leaves legacy tables intact for one minor and stamps `PRAGMA user_version = 2`
 *   inside one atomic `IMMEDIATE` transaction.
 */
export function migrateToEmbeddingLedger(
  db: Database,
  options: MigrationOptions = {},
): MigrationResult {
  assertSchemaVersionSupported(db);

  if (getLedgerSchemaVersion(db) >= LEDGER_SCHEMA_VERSION) {
    ensureLedgerTables(db);
    return {
      migrated: false,
      backupPath: null,
      spacesMigrated: 0,
      manifestsMigrated: 0,
      vectorsMigrated: 0,
    };
  }

  const hasContentVectors = tableExists(db, "content_vectors");
  const hasContentVectorsRows = hasContentVectors
    && db.prepare(`SELECT 1 FROM content_vectors LIMIT 1`).get() != null;
  const hasEmptyTable = tableExists(db, "content_embedding_empty");
  const hasEmptyRows = hasEmptyTable
    && db.prepare(`SELECT 1 FROM content_embedding_empty LIMIT 1`).get() != null;

  const hasVectorsVec = tableExists(db, "vectors_vec");
  const vecLoaded = isSqliteVecLoaded(db);
  let canReadVectorsVec = false;
  if (hasVectorsVec && vecLoaded) {
    try {
      db.prepare(`SELECT 1 FROM vectors_vec LIMIT 0`).get();
      canReadVectorsVec = true;
    } catch {
      canReadVectorsVec = false;
    }
  }

  // Defer v1 -> v2 migration without stamping user_version = 2 when legacy rows exist
  // and sqlite-vec is unavailable so BM25/get keep working and the next vec-capable open migrates cleanly.
  if (
    (hasContentVectorsRows || hasEmptyRows)
    && (!vecLoaded || (hasVectorsVec && !canReadVectorsVec))
  ) {
    return {
      migrated: false,
      backupPath: null,
      spacesMigrated: 0,
      manifestsMigrated: 0,
      vectorsMigrated: 0,
    };
  }

  let backupPath: string | null = null;
  if (
    options.createBackup !== false
    && isOnDiskDbPath(options.dbPath)
    && (hasContentVectorsRows || hasEmptyRows)
  ) {
    backupPath = createPreMigrationBackup(db, options.dbPath);
  }

  const now = options.now ?? new Date().toISOString();
  const resolveFormatFp = options.resolveFormatFp ?? computeEmbeddingSpaceFingerprint;
  const semanticFpCache = new Map<string, string>();
  const isSemanticFp = options.isSemanticFingerprint ?? ((modelId: string, embedFingerprint: string) => {
    if (!embedFingerprint) return false;
    let semanticFp = semanticFpCache.get(modelId);
    if (semanticFp === undefined) {
      semanticFp = computeEmbeddingFingerprint(modelId, "semantic");
      semanticFpCache.set(modelId, semanticFp);
    }
    return embedFingerprint === semanticFp;
  });

  ensureLedgerTables(db);

  return db.transaction(() => {
    // Re-check inside the IMMEDIATE lock in case another process won the race.
    if (getLedgerSchemaVersion(db) >= LEDGER_SCHEMA_VERSION) {
      return {
        migrated: false,
        backupPath,
        spacesMigrated: 0,
        manifestsMigrated: 0,
        vectorsMigrated: 0,
      };
    }

    let spacesMigrated = 0;
    let manifestsMigrated = 0;
    let vectorsMigrated = 0;

    const spaceCache = new Map<string, EmbedSpaceRow>();
    const getOrCreateSpace = (modelId: string, formatFp: string, dimensions: number): EmbedSpaceRow => {
      const key = `${modelId}\0${formatFp}\0${dimensions}`;
      const cached = spaceCache.get(key);
      if (cached) return cached;

      const existing = db.prepare(`
        SELECT id, model_id, format_fp, dimensions, created_at
        FROM embed_spaces
        WHERE model_id = ? AND format_fp = ? AND dimensions = ?
      `).get<RawSpaceRow>(modelId, formatFp, dimensions);

      if (existing) {
        const mapped = mapSpaceRow(existing);
        ensureSpaceVecTable(db, mapped.id, mapped.dimensions);
        spaceCache.set(key, mapped);
        return mapped;
      }

      db.prepare(`
        INSERT INTO embed_spaces (model_id, format_fp, dimensions, created_at)
        VALUES (?, ?, ?, ?)
      `).run(modelId, formatFp, dimensions, now);

      const inserted = db.prepare(`
        SELECT id, model_id, format_fp, dimensions, created_at
        FROM embed_spaces
        WHERE model_id = ? AND format_fp = ? AND dimensions = ?
      `).get<RawSpaceRow>(modelId, formatFp, dimensions);
      if (!inserted) {
        throw new QmdError(
          "space_create_failed",
          `Failed to create migrated embedding space for (${modelId}, ${formatFp}, ${dimensions}d).`,
        );
      }
      const mapped = mapSpaceRow(inserted);
      ensureSpaceVecTable(db, mapped.id, mapped.dimensions);
      spaceCache.set(key, mapped);
      spacesMigrated += 1;
      return mapped;
    };

    const legacyVecDims = hasVectorsVec ? getVecTableDimensions(db, "vectors_vec") : null;
    const hadLegacyContentVectors =
      hasContentVectors &&
      db.prepare(`SELECT 1 FROM content_vectors LIMIT 1`).get() != null;

    const findChunkVectorStmt = db.prepare(`
      SELECT id FROM chunk_vectors WHERE space_id = ? AND input_hash = ?
    `);
    const insertChunkVectorStmt = db.prepare(`
      INSERT INTO chunk_vectors (space_id, input_hash, embedding, used_at)
      VALUES (?, ?, ?, ?)
    `);
    const insertManifestChunkStmt = db.prepare(`
      INSERT INTO manifest_chunks (manifest_id, seq, pos, len, vector_id)
      VALUES (?, ?, ?, ?, ?)
    `);

    if (hasContentVectors && canReadVectorsVec && tableExists(db, "content")) {
      const cols = getColumnSet(db, "content_vectors");
      const hasChunkLen = cols.has("chunk_len");
      const hasEmbedFp = cols.has("embed_fingerprint");
      const hasTotalChunks = cols.has("total_chunks");
      const hasEmbeddedAt = cols.has("embedded_at");
      const hasPos = cols.has("pos");
      const hasSeq = cols.has("seq");
      const hasModel = cols.has("model");

      if (hasModel) {
        type LegacyCvRow = {
          seq: number;
          pos: number;
          chunk_len: number;
          model: string;
          embed_fingerprint: string;
          total_chunks: number;
          embedded_at: string;
        };

        // Iterate one distinct content hash at a time instead of joining `content.doc`
        // across every chunk row before sorting: a single multi-MB transcript with
        // thousands of chunks would otherwise multiply `c.doc` by chunk count in SQLite's
        // temp sorter and V8 heap (tens of GB on production DBs).
        const distinctHashes = db.prepare(`
          SELECT DISTINCT hash FROM content_vectors ORDER BY hash ASC
        `).all<{ hash: string }>();

        const readDocStmt = db.prepare(`SELECT doc FROM content WHERE hash = ?`);
        const readCvForHashStmt = db.prepare(`
          SELECT
            ${hasSeq ? "seq" : "0"} AS seq,
            ${hasPos ? "pos" : "0"} AS pos,
            ${hasChunkLen ? "chunk_len" : "0"} AS chunk_len,
            model,
            ${hasEmbedFp ? "embed_fingerprint" : "''"} AS embed_fingerprint,
            ${hasTotalChunks ? "total_chunks" : "1"} AS total_chunks,
            ${hasEmbeddedAt ? "embedded_at" : "''"} AS embedded_at
          FROM content_vectors
          WHERE hash = ?
          ORDER BY model ASC, embed_fingerprint ASC, seq ASC
        `);
        const readVecStmt = db.prepare(`SELECT embedding FROM vectors_vec WHERE hash_seq = ?`);
        const existingServingStmt = db.prepare(`
          SELECT 1 FROM doc_manifests
          WHERE doc_hash = ? AND space_id = ? AND serving = 1
          LIMIT 1
        `);
        const upsertManifestStmt = db.prepare(`
          INSERT INTO doc_manifests (
            doc_hash, space_id, chunker_fp, state, serving, attempts, last_error, retry_after, updated_at
          ) VALUES (?, ?, ?, 'complete', 1, 0, NULL, NULL, ?)
          ON CONFLICT(doc_hash, space_id, chunker_fp) DO UPDATE SET
            state = 'complete',
            serving = 1,
            attempts = 0,
            last_error = NULL,
            retry_after = NULL,
            updated_at = excluded.updated_at
        `);
        const selectManifestIdStmt = db.prepare(`
          SELECT id FROM doc_manifests
          WHERE doc_hash = ? AND space_id = ? AND chunker_fp = ?
        `);
        const deleteManifestChunksStmt = db.prepare(`
          DELETE FROM manifest_chunks WHERE manifest_id = ?
        `);

        type GroupEntry = {
          model: string;
          embedFingerprint: string;
          embeddedAt: string;
          rows: Array<{
            seq: number;
            pos: number;
            len: number;
            totalChunks: number;
            embedding: Float32Array;
          }>;
        };

        for (const { hash } of distinctHashes) {
          const contentRow = readDocStmt.get<{ doc: string }>(hash);
          if (!contentRow) continue;
          const doc = contentRow.doc;
          const cvRows = readCvForHashStmt.all<LegacyCvRow>(hash);
          if (cvRows.length === 0) continue;

          const groups = new Map<string, GroupEntry>();
          const brokenGroupKeys = new Set<string>();

          for (const row of cvRows) {
            if (!row.model) continue;
            const groupKey = `${row.model}\0${row.embed_fingerprint}`;
            if (brokenGroupKeys.has(groupKey)) continue;

            const vecRow = readVecStmt.get<{ embedding?: Uint8Array }>(`${hash}_${row.seq}`);
            if (!vecRow?.embedding || !(vecRow.embedding instanceof Uint8Array)) {
              brokenGroupKeys.add(groupKey);
              groups.delete(groupKey);
              continue;
            }
            const decoded = decodeEmbeddingBlob(vecRow.embedding, legacyVecDims ?? undefined);
            if (!decoded) {
              brokenGroupKeys.add(groupKey);
              groups.delete(groupKey);
              continue;
            }

            let group = groups.get(groupKey);
            if (!group) {
              group = {
                model: row.model,
                embedFingerprint: row.embed_fingerprint,
                embeddedAt: row.embedded_at || now,
                rows: [],
              };
              groups.set(groupKey, group);
            }
            if (row.embedded_at && row.embedded_at > group.embeddedAt) {
              group.embeddedAt = row.embedded_at;
            }
            group.rows.push({
              seq: Number(row.seq),
              pos: Number(row.pos),
              len: Number(row.chunk_len),
              totalChunks: Number(row.total_chunks),
              embedding: decoded,
            });
          }

          // Keep only complete, contiguous groups with valid source coverage, choosing at most
          // one serving manifest per (doc_hash, space_key) (latest embedded_at wins).
          const bestBySpace = new Map<string, GroupEntry>();

          for (const group of groups.values()) {
            if (group.rows.length === 0) continue;
            group.rows.sort((a, b) => a.seq - b.seq);

            const expectedDims = group.rows[0]!.embedding.length;
            let maxTotalChunks = 0;
            let explicitTotalChunks: number | null = null;
            let valid = true;

            for (let i = 0; i < group.rows.length; i++) {
              const item = group.rows[i]!;
              if (item.seq !== i) {
                valid = false;
                break;
              }
              if (item.embedding.length !== expectedDims) {
                valid = false;
                break;
              }
              if (item.totalChunks > 1) {
                if (explicitTotalChunks !== null && explicitTotalChunks !== item.totalChunks) {
                  valid = false;
                  break;
                }
                explicitTotalChunks = item.totalChunks;
              }
              if (item.totalChunks > maxTotalChunks) maxTotalChunks = item.totalChunks;

              if (hasChunkLen) {
                if (item.pos < 0 || item.len <= 0 || item.pos + item.len > doc.length) {
                  valid = false;
                  break;
                }
              }
            }
            if (!valid) continue;
            if (group.rows.length < maxTotalChunks) continue;
            if (explicitTotalChunks !== null && group.rows.length !== explicitTotalChunks) continue;

            // Match getStoredChunkSpans (A1 / Astra #7): non-semantic spans must cover the
            // full document without non-whitespace gaps or truncated tails.
            if (hasChunkLen && !isSemanticFp(group.model, group.embedFingerprint)) {
              if (!hasCompleteNonSemanticCoverage(doc, group.rows)) {
                continue;
              }
            }

            const formatFp = resolveFormatFp(group.model);
            const spaceKey = `${group.model}\0${formatFp}\0${expectedDims}`;
            const prev = bestBySpace.get(spaceKey);
            if (
              !prev
              || group.embeddedAt > prev.embeddedAt
              || (group.embeddedAt === prev.embeddedAt && group.embedFingerprint > prev.embedFingerprint)
            ) {
              bestBySpace.set(spaceKey, group);
            }
          }

          for (const group of bestBySpace.values()) {
            const formatFp = resolveFormatFp(group.model);
            const dims = group.rows[0]!.embedding.length;
            const space = getOrCreateSpace(group.model, formatFp, dims);
            const vecTable = spaceVecTableName(space.id);
            const chunkerFp = group.embedFingerprint || "legacy-v1";

            const existingServing = existingServingStmt.get(hash, space.id);
            if (existingServing != null) continue;

            const vectorIds: number[] = [];
            for (const item of group.rows) {
              const inputHash = computeMigratedInputHash(item.embedding);
              const existingVec = findChunkVectorStmt.get<{ id: number }>(space.id, inputHash);
              let vectorId: number;
              if (existingVec) {
                vectorId = Number(existingVec.id);
              } else {
                const info = insertChunkVectorStmt.run(
                  space.id,
                  inputHash,
                  encodeEmbeddingBlob(item.embedding),
                  group.embeddedAt || now,
                );
                vectorId = Number(info.lastInsertRowid);
                vectorsMigrated += 1;
              }
              upsertSpaceVecRow(db, vecTable, vectorId, item.embedding);
              vectorIds.push(vectorId);
            }

            upsertManifestStmt.run(hash, space.id, chunkerFp, group.embeddedAt || now);

            const manifestRow = selectManifestIdStmt.get<{ id: number }>(hash, space.id, chunkerFp);
            if (!manifestRow) continue;

            const manifestId = Number(manifestRow.id);
            deleteManifestChunksStmt.run(manifestId);
            for (let i = 0; i < group.rows.length; i++) {
              const item = group.rows[i]!;
              insertManifestChunkStmt.run(manifestId, item.seq, item.pos, item.len, vectorIds[i]!);
            }
            manifestsMigrated += 1;
          }
        }
      }
    }

    // Backfill content_embedding_empty markers into serving 'empty' manifests.
    if (hasEmptyTable && tableExists(db, "content")) {
      type EmptyRow = { hash: string; model: string; embed_fingerprint: string };
      const emptyRows = db.prepare(`
        SELECT e.hash, e.model, e.embed_fingerprint
        FROM content_embedding_empty e
        JOIN content c ON c.hash = e.hash
        ORDER BY e.hash ASC, e.model ASC, e.embed_fingerprint ASC
      `).all<EmptyRow>();

      const hasInputCache = tableExists(db, "embedding_inputs");
      const lookupInputCacheDims = hasInputCache
        ? db.prepare(`SELECT dimensions FROM embedding_inputs WHERE space_fp = ? LIMIT 1`)
        : null;

      for (const row of emptyRows) {
        if (!row.model) continue;
        const formatFp = resolveFormatFp(row.model);

        let space = findEmbedSpace(db, row.model, formatFp, legacyVecDims ?? undefined);
        if (!space) {
          let inferredDims = legacyVecDims;
          if (inferredDims === null && lookupInputCacheDims) {
            const cacheRow = lookupInputCacheDims.get<{ dimensions: number }>(formatFp);
            if (cacheRow && Number.isInteger(cacheRow.dimensions) && cacheRow.dimensions > 0) {
              inferredDims = Number(cacheRow.dimensions);
            }
          }
          if (inferredDims === null) continue;
          space = getOrCreateSpace(row.model, formatFp, inferredDims);
        }

        const existingServing = db.prepare(`
          SELECT 1 FROM doc_manifests
          WHERE doc_hash = ? AND space_id = ? AND serving = 1
          LIMIT 1
        `).get(row.hash, space.id);
        if (existingServing != null) continue;

        const chunkerFp = row.embed_fingerprint || "legacy-v1";
        db.prepare(`
          INSERT INTO doc_manifests (
            doc_hash, space_id, chunker_fp, state, serving, attempts, last_error, retry_after, updated_at
          ) VALUES (?, ?, ?, 'empty', 1, 0, NULL, NULL, ?)
          ON CONFLICT(doc_hash, space_id, chunker_fp) DO UPDATE SET
            state = 'empty',
            serving = 1,
            attempts = 0,
            last_error = NULL,
            retry_after = NULL,
            updated_at = excluded.updated_at
        `).run(row.hash, space.id, chunkerFp, now);
        manifestsMigrated += 1;
      }
    }

    if (hadLegacyContentVectors && tableExists(db, "store_config")) {
      db.prepare(`
        INSERT INTO store_config (key, value)
        VALUES ('ledger_legacy_migration_ran', '1')
        ON CONFLICT(key) DO UPDATE SET value = '1'
      `).run();
    }

    db.exec(`PRAGMA user_version = ${LEDGER_SCHEMA_VERSION}`);

    return {
      migrated: true,
      backupPath,
      spacesMigrated,
      manifestsMigrated,
      vectorsMigrated,
    };
  }).immediate();
}

// =============================================================================
// 6. Garbage Collection, Serving Spans, Drift Detection, Mirror Sync & KNN
// =============================================================================

/**
 * Garbage-collect orphaned document manifests (or manifests exclusively owned
 * by `options.collection`) and delete any `chunk_vectors` + `vec_s<spaceId>`
 * rows with zero remaining `manifest_chunks` references.
 */
export function gcEmbeddingLedger(
  db: Database,
  options?: { collection?: string },
): GcLedgerResult {
  assertSchemaVersionSupported(db);
  if (!hasLedgerTables(db)) {
    return { manifestsRemoved: 0, vectorsRemoved: 0 };
  }

  return db.transaction(() => {
    let manifestsRemoved: number;
    if (options?.collection !== undefined) {
      manifestsRemoved = db.prepare(`
        DELETE FROM doc_manifests
        WHERE EXISTS (
          SELECT 1 FROM documents d
          WHERE d.hash = doc_manifests.doc_hash AND d.collection = ?
        )
        AND NOT EXISTS (
          SELECT 1 FROM documents d
          WHERE d.hash = doc_manifests.doc_hash AND d.active = 1 AND d.collection != ?
        )
      `).run(options.collection, options.collection).changes;
    } else {
      manifestsRemoved = db.prepare(`
        DELETE FROM doc_manifests
        WHERE NOT EXISTS (
          SELECT 1 FROM documents d
          WHERE d.hash = doc_manifests.doc_hash AND d.active = 1
        )
      `).run().changes;
    }

    // Defensive cleanup of manifest_chunks in case foreign_keys pragma is OFF.
    db.prepare(`
      DELETE FROM manifest_chunks
      WHERE NOT EXISTS (
        SELECT 1 FROM doc_manifests m WHERE m.id = manifest_chunks.manifest_id
      )
    `).run();

    const orphanVectors = db.prepare(`
      SELECT cv.id, cv.space_id
      FROM chunk_vectors cv
      WHERE NOT EXISTS (
        SELECT 1 FROM manifest_chunks mc WHERE mc.vector_id = cv.id
      )
    `).all<{ id: number; space_id: number }>();

    if (orphanVectors.length === 0) {
      return { manifestsRemoved, vectorsRemoved: 0 };
    }

    const bySpace = new Map<number, number[]>();
    for (const row of orphanVectors) {
      const spaceId = Number(row.space_id);
      const vectorId = Number(row.id);
      let list = bySpace.get(spaceId);
      if (!list) {
        list = [];
        bySpace.set(spaceId, list);
      }
      list.push(vectorId);
    }

    let vectorsRemoved = 0;
    for (const [spaceId, vectorIds] of bySpace) {
      const vecTable = spaceVecTableName(spaceId);
      if (tableExists(db, vecTable)) {
        const delVec = db.prepare(`DELETE FROM ${vecTable} WHERE rowid = ?`);
        for (const vectorId of vectorIds) {
          delVec.run(BigInt(vectorId));
        }
      }

      for (let start = 0; start < vectorIds.length; start += SQL_IN_BATCH_SIZE) {
        const slice = vectorIds.slice(start, start + SQL_IN_BATCH_SIZE);
        const placeholders = slice.map(() => "?").join(",");
        vectorsRemoved += db.prepare(
          `DELETE FROM chunk_vectors WHERE id IN (${placeholders})`,
        ).run(...slice).changes;
      }
    }

    return { manifestsRemoved, vectorsRemoved };
  }).immediate();
}

/**
 * Read guaranteed-complete chunk spans from the serving manifest for `docHash`
 * (optionally scoped to `spaceId`). Returns `null` if no complete serving
 * manifest exists.
 */
export function getServingManifestSpans(
  db: Database,
  docHash: string,
  spaceId?: number,
): ServingManifestSpan[] | null {
  if (!hasLedgerTables(db)) return null;

  const manifest = spaceId !== undefined
    ? db.prepare(`
        SELECT id FROM doc_manifests
        WHERE doc_hash = ? AND space_id = ? AND serving = 1 AND state = 'complete'
        LIMIT 1
      `).get<{ id: number }>(docHash, spaceId)
    : db.prepare(`
        SELECT id FROM doc_manifests
        WHERE doc_hash = ? AND serving = 1 AND state = 'complete'
        ORDER BY updated_at DESC, id DESC
        LIMIT 1
      `).get<{ id: number }>(docHash);

  if (!manifest) return null;

  const rows = db.prepare(`
    SELECT seq, pos, len
    FROM manifest_chunks
    WHERE manifest_id = ?
    ORDER BY seq ASC
  `).all<{ seq: number; pos: number; len: number }>(Number(manifest.id));

  if (rows.length === 0) return null;
  return rows.map(row => ({
    seq: Number(row.seq),
    pos: Number(row.pos),
    len: Number(row.len),
  }));
}

/**
 * Detect out-of-band drift between legacy `content_vectors` (e.g. written by
 * an older QMD 3.4.3 binary or left stale after an A -> B -> A space switch)
 * and `doc_manifests (serving = 1)` for active documents.
 */
export function checkLedgerDrift(
  db: Database,
  options?: CheckLedgerDriftOptions,
): LedgerDriftReport {
  const schemaVersion = getLedgerSchemaVersion(db);
  const ledgerPresent = hasLedgerTables(db);
  if (!ledgerPresent || !tableExists(db, "content_vectors")) {
    return {
      ledgerPresent,
      schemaVersion,
      hasDrift: false,
      legacyOnlyHashes: [],
      ledgerOnlyHashes: [],
      mismatchedHashes: [],
    };
  }

  const activeSpaceId = options?.activeSpaceId;
  if (activeSpaceId !== undefined) {
    spaceVecTableName(activeSpaceId);
  }

  const hasDocumentsTable = tableExists(db, "documents");
  const cvCols = getColumnSet(db, "content_vectors");
  const hasChunkLen = cvCols.has("chunk_len");
  const hasEmbedFp = cvCols.has("embed_fingerprint");
  const hasModel = cvCols.has("model");
  const hasPos = cvCols.has("pos");
  const hasSeq = cvCols.has("seq");

  type LegacyChunkRow = {
    hash: string;
    seq: number;
    pos: number;
    chunk_len: number;
    model: string;
    embed_fingerprint: string;
  };

  const legacyRows = db.prepare(`
    SELECT
      cv.hash,
      ${hasSeq ? "cv.seq" : "0"} AS seq,
      ${hasPos ? "cv.pos" : "0"} AS pos,
      ${hasChunkLen ? "cv.chunk_len" : "0"} AS chunk_len,
      ${hasModel ? "cv.model" : "''"} AS model,
      ${hasEmbedFp ? "cv.embed_fingerprint" : "''"} AS embed_fingerprint
    FROM content_vectors cv
    ${hasDocumentsTable
      ? "WHERE EXISTS (SELECT 1 FROM documents d WHERE d.hash = cv.hash AND d.active = 1)"
      : ""}
    ORDER BY cv.hash ASC, seq ASC
  `).all<LegacyChunkRow>();

  const legacyByHash = new Map<string, LegacyChunkRow[]>();
  for (const row of legacyRows) {
    let list = legacyByHash.get(row.hash);
    if (!list) {
      list = [];
      legacyByHash.set(row.hash, list);
    }
    list.push(row);
  }

  type ServingManifestRow = {
    id: number;
    doc_hash: string;
    model_id: string;
    chunker_fp: string;
  };

  const manifestFilters: string[] = ["m.serving = 1", "m.state = 'complete'"];
  const manifestParams: Array<number> = [];
  if (hasDocumentsTable) {
    manifestFilters.push("EXISTS (SELECT 1 FROM documents d WHERE d.hash = m.doc_hash AND d.active = 1)");
  }
  if (activeSpaceId !== undefined) {
    manifestFilters.push("m.space_id = ?");
    manifestParams.push(activeSpaceId);
  }
  const manifestWhere = manifestFilters.join(" AND ");

  const servingManifests = db.prepare(`
    SELECT m.id, m.doc_hash, s.model_id, m.chunker_fp
    FROM doc_manifests m
    JOIN embed_spaces s ON s.id = m.space_id
    WHERE ${manifestWhere}
    ORDER BY m.doc_hash ASC, m.id ASC
  `).all<ServingManifestRow>(...manifestParams);

  const chunkRows = db.prepare(`
    SELECT mc.manifest_id, mc.seq, mc.pos, mc.len
    FROM manifest_chunks mc
    JOIN doc_manifests m ON m.id = mc.manifest_id
    WHERE ${manifestWhere}
    ORDER BY mc.manifest_id ASC, mc.seq ASC
  `).all<{ manifest_id: number; seq: number; pos: number; len: number }>(...manifestParams);

  const chunksByManifest = new Map<number, ServingManifestSpan[]>();
  for (const row of chunkRows) {
    const manifestId = Number(row.manifest_id);
    let list = chunksByManifest.get(manifestId);
    if (!list) {
      list = [];
      chunksByManifest.set(manifestId, list);
    }
    list.push({ seq: Number(row.seq), pos: Number(row.pos), len: Number(row.len) });
  }

  const manifestsByHash = new Map<string, ServingManifestRow[]>();
  for (const manifest of servingManifests) {
    let list = manifestsByHash.get(manifest.doc_hash);
    if (!list) {
      list = [];
      manifestsByHash.set(manifest.doc_hash, list);
    }
    list.push(manifest);
  }

  const legacyOnlyHashes: string[] = [];
  const ledgerOnlyHashes: string[] = [];
  const mismatchedHashes: string[] = [];

  for (const [hash, rows] of legacyByHash) {
    const manifests = manifestsByHash.get(hash);
    if (!manifests || manifests.length === 0) {
      legacyOnlyHashes.push(hash);
      continue;
    }

    const matchesAnyManifest = manifests.some(manifest => {
      const spans = chunksByManifest.get(Number(manifest.id)) ?? [];
      if (spans.length !== rows.length) return false;
      for (let i = 0; i < rows.length; i++) {
        const legacy = rows[i]!;
        const span = spans[i]!;
        if (
          Number(legacy.seq) !== span.seq
          || Number(legacy.pos) !== span.pos
          || Number(legacy.chunk_len) !== span.len
        ) {
          return false;
        }
        if (hasModel && legacy.model !== manifest.model_id) return false;
        const expectedLegacyFp = manifest.chunker_fp === "legacy-v1" ? "" : manifest.chunker_fp;
        if (
          hasEmbedFp
          && legacy.embed_fingerprint !== manifest.chunker_fp
          && legacy.embed_fingerprint !== expectedLegacyFp
        ) {
          return false;
        }
      }
      return true;
    });

    if (!matchesAnyManifest) {
      mismatchedHashes.push(hash);
    }
  }

  for (const hash of manifestsByHash.keys()) {
    if (!legacyByHash.has(hash)) {
      ledgerOnlyHashes.push(hash);
    }
  }

  legacyOnlyHashes.sort();
  ledgerOnlyHashes.sort();
  mismatchedHashes.sort();

  return {
    ledgerPresent: true,
    schemaVersion,
    hasDrift: legacyOnlyHashes.length > 0 || ledgerOnlyHashes.length > 0 || mismatchedHashes.length > 0,
    legacyOnlyHashes,
    ledgerOnlyHashes,
    mismatchedHashes,
  };
}

/**
 * Reconcile legacy `content_vectors` (and `vectors_vec` when dimensions match)
 * plus `content_embedding_empty` for every active document whose `serving = 1`
 * manifest in `params.spaceId` disagrees with legacy tables, inside ONE
 * `IMMEDIATE` transaction. Used after A -> B -> A space switches or doctor repair.
 */
export function syncLegacyMirrorForSpace(
  db: Database,
  params: SyncLegacyMirrorParams,
): SyncLegacyMirrorResult {
  assertSchemaVersionSupported(db);
  spaceVecTableName(params.spaceId);
  if (!hasLedgerTables(db) || !tableExists(db, "content_vectors")) {
    return { syncedDocs: 0 };
  }

  const now = params.now ?? new Date().toISOString();

  return db.transaction(() => {
    ensureLegacyContentVectorColumns(db);

    const space = db.prepare(`
      SELECT id, model_id, format_fp, dimensions, created_at
      FROM embed_spaces
      WHERE id = ?
    `).get<RawSpaceRow>(params.spaceId);
    if (!space) {
      throw new QmdError("space_not_found", `Embedding space ${params.spaceId} does not exist.`);
    }
    const spaceDims = Number(space.dimensions);
    const hasDocumentsTable = tableExists(db, "documents");
    const hasEmptyTable = tableExists(db, "content_embedding_empty");

    const manifests = db.prepare(`
      SELECT m.id, m.doc_hash, m.state, m.chunker_fp, m.updated_at
      FROM doc_manifests m
      WHERE m.space_id = ?
        AND m.serving = 1
        AND m.state IN ('complete', 'empty')
        ${hasDocumentsTable
          ? "AND EXISTS (SELECT 1 FROM documents d WHERE d.hash = m.doc_hash AND d.active = 1)"
          : ""}
      ORDER BY m.doc_hash ASC
    `).all<{
      id: number;
      doc_hash: string;
      state: "complete" | "empty";
      chunker_fp: string;
      updated_at: string;
    }>(params.spaceId);

    if (manifests.length === 0) {
      return { syncedDocs: 0 };
    }

    const selectManifestChunks = db.prepare(`
      SELECT mc.seq, mc.pos, mc.len, cv.input_hash, cv.embedding
      FROM manifest_chunks mc
      JOIN chunk_vectors cv ON cv.id = mc.vector_id
      WHERE mc.manifest_id = ?
      ORDER BY mc.seq ASC
    `);
    const selectLegacyCv = db.prepare(`
      SELECT seq, pos, chunk_len, model, embed_fingerprint, total_chunks
      FROM content_vectors
      WHERE hash = ?
      ORDER BY seq ASC
    `);
    const selectLegacyEmpty = hasEmptyTable
      ? db.prepare(`
          SELECT 1 FROM content_embedding_empty
          WHERE hash = ? AND model = ? AND embed_fingerprint = ?
          LIMIT 1
        `)
      : null;

    let legacyVecDims = getVecTableDimensions(db, "vectors_vec");
    if (
      legacyVecDims === null
      && params.ensureLegacyVecTable
      && manifests.some(m => m.state === "complete")
    ) {
      params.ensureLegacyVecTable(spaceDims);
      legacyVecDims = getVecTableDimensions(db, "vectors_vec");
    }
    const checkLegacyVec = legacyVecDims !== null && legacyVecDims === spaceDims
      ? db.prepare(`SELECT 1 FROM vectors_vec WHERE hash_seq = ? LIMIT 1`)
      : null;

    let syncedDocs = 0;

    for (const manifest of manifests) {
      const legacyRows = selectLegacyCv.all<{
        seq: number;
        pos: number;
        chunk_len: number;
        model: string;
        embed_fingerprint: string;
        total_chunks: number;
      }>(manifest.doc_hash);

      if (manifest.state === "empty") {
        const hasEmptyMarker = selectLegacyEmpty
          ? selectLegacyEmpty.get(manifest.doc_hash, params.model, params.embedFingerprint) != null
          : false;
        if (legacyRows.length === 0 && hasEmptyMarker) {
          continue;
        }
        mirrorManifestToLegacyTables(db, {
          docHash: manifest.doc_hash,
          state: "empty",
          chunks: [],
          dimensions: spaceDims,
          now: manifest.updated_at || now,
          mirror: {
            model: params.model,
            embedFingerprint: params.embedFingerprint,
            ensureLegacyVecTable: params.ensureLegacyVecTable,
          },
        });
        syncedDocs += 1;
        continue;
      }

      const rawChunks = selectManifestChunks.all<{
        seq: number;
        pos: number;
        len: number;
        input_hash: string;
        embedding: Uint8Array;
      }>(Number(manifest.id));
      if (rawChunks.length === 0) continue;

      let matchesLegacy = legacyRows.length === rawChunks.length;
      if (matchesLegacy) {
        for (let i = 0; i < rawChunks.length; i++) {
          const chunk = rawChunks[i]!;
          const legacy = legacyRows[i]!;
          if (
            Number(legacy.seq) !== Number(chunk.seq)
            || Number(legacy.pos) !== Number(chunk.pos)
            || Number(legacy.chunk_len) !== Number(chunk.len)
            || Number(legacy.total_chunks) !== rawChunks.length
            || legacy.model !== params.model
            || legacy.embed_fingerprint !== params.embedFingerprint
          ) {
            matchesLegacy = false;
            break;
          }
          if (checkLegacyVec && checkLegacyVec.get(`${manifest.doc_hash}_${chunk.seq}`) == null) {
            matchesLegacy = false;
            break;
          }
        }
      }

      if (matchesLegacy) continue;

      const chunks: LedgerChunkInput[] = [];
      let validDecode = true;
      for (const raw of rawChunks) {
        if (!(raw.embedding instanceof Uint8Array)) {
          validDecode = false;
          break;
        }
        const decoded = decodeEmbeddingBlob(raw.embedding, spaceDims);
        if (!decoded) {
          validDecode = false;
          break;
        }
        chunks.push({
          seq: Number(raw.seq),
          pos: Number(raw.pos),
          len: Number(raw.len),
          inputHash: raw.input_hash,
          embedding: decoded,
        });
      }
      if (!validDecode) continue;

      mirrorManifestToLegacyTables(db, {
        docHash: manifest.doc_hash,
        state: "complete",
        chunks,
        dimensions: spaceDims,
        now: manifest.updated_at || now,
        mirror: {
          model: params.model,
          embedFingerprint: params.embedFingerprint,
          ensureLegacyVecTable: params.ensureLegacyVecTable,
        },
      });
      syncedDocs += 1;
    }

    return { syncedDocs };
  }).immediate();
}

/**
 * Integer-rowid KNN helper on a space's `vec_s<spaceId>` virtual table.
 * Works identically under Node (`better-sqlite3`) and Bun (`bun:sqlite`).
 */
export function scanLedgerSpaceVectors(
  db: Database,
  params: ScanLedgerVectorsParams,
): LedgerVectorMatch[] {
  const vecTable = spaceVecTableName(params.spaceId);
  const clampedK = Math.min(SQLITE_VEC_MAX_K, Math.floor(params.k));
  if (clampedK < 1 || params.queryEmbedding.length === 0) return [];
  if (params.allowedVectorIds !== undefined && params.allowedVectorIds.length === 0) return [];
  if (!tableExists(db, vecTable)) return [];

  const queryVec = toContiguousFloat32(params.queryEmbedding);

  if (params.allowedVectorIds === undefined) {
    const rows = db.prepare(`
      SELECT rowid AS vectorId, distance
      FROM ${vecTable}
      WHERE embedding MATCH ? AND k = ?
    `).all<{ vectorId: number | bigint; distance: number }>(queryVec, clampedK);

    return rows.map(row => ({
      vectorId: Number(row.vectorId),
      distance: Number(row.distance),
    }));
  }

  const uniqueIds = [...new Set(
    params.allowedVectorIds.filter(id => Number.isSafeInteger(id) && id > 0),
  )];
  if (uniqueIds.length === 0) return [];

  const rows = db.prepare(`
    SELECT rowid AS vectorId, distance
    FROM ${vecTable}
    WHERE embedding MATCH ?
      AND k = ?
      AND rowid IN (SELECT CAST(value AS INTEGER) FROM json_each(?))
  `).all<{ vectorId: number | bigint; distance: number }>(
    queryVec,
    clampedK,
    JSON.stringify(uniqueIds),
  );

  return rows.map(row => ({
    vectorId: Number(row.vectorId),
    distance: Number(row.distance),
  }));
}
