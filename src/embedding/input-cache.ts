/**
 * embedding/input-cache.ts — Content-addressed embedding input cache (P3-lite: U1 & B10).
 *
 * Caches embeddings keyed by `(space_fp, formatted_input)` rather than `(doc_hash, seq)` so:
 * - Appending a message to a long projected transcript reuses every unchanged prefix chunk (U1).
 * - Unchanged semantic boundary atoms reuse cached vectors across edits (B10).
 * - Ownership is tracked per `document_hash` in `document_embedding_inputs`; retracting or
 *   deleting a document releases its ownership and `gcEmbeddingInputs` deletes every cached
 *   vector with zero remaining owners (zero leaked vectors for retracted transcripts).
 */

import { createHash } from "node:crypto";
import type { Database } from "../db.js";
import { formatDocForEmbedding, formatQueryForEmbedding } from "../llm.js";
import { resolveSetting } from "../settings.js";

const SPACE_FP_FORMAT_VERSION = "v1";
const SPACE_FP_PROBE_QUERY = "__qmd_input_cache_query_probe__";
const SPACE_FP_PROBE_TITLE = "__qmd_input_cache_title_probe__";
const SPACE_FP_PROBE_DOC = "__qmd_input_cache_doc_probe__";

// Keep SQLite IN (...) lists comfortably under SQLITE_MAX_VARIABLE_NUMBER (999 on older builds).
const SQL_IN_BATCH_SIZE = 400;

const initializedDbs = new WeakSet<Database>();

/**
 * Idempotently ensure the additive P3-lite cache tables exist without bumping schema version.
 */
export function ensureEmbeddingInputCacheTables(db: Database): void {
  if (initializedDbs.has(db)) return;
  db.exec(`
    CREATE TABLE IF NOT EXISTS embedding_inputs (
      input_key TEXT PRIMARY KEY,
      space_fp TEXT NOT NULL,
      dimensions INTEGER NOT NULL,
      embedding BLOB NOT NULL,
      used_at TEXT NOT NULL
    )
  `);
  db.exec(`
    CREATE TABLE IF NOT EXISTS document_embedding_inputs (
      document_hash TEXT NOT NULL,
      input_key TEXT NOT NULL,
      PRIMARY KEY (document_hash, input_key)
    )
  `);
  db.exec(`CREATE INDEX IF NOT EXISTS idx_doc_embed_inputs_key ON document_embedding_inputs(input_key)`);
  initializedDbs.add(db);
}

/**
 * Canonical embedding space fingerprint derived solely from actual model ID and prompt
 * format templates — never document hash, sequence number, or chunk strategy.
 */
export function computeEmbeddingSpaceFingerprint(modelId: string): string {
  const parts = [
    `version:${SPACE_FP_FORMAT_VERSION}`,
    `model:${modelId}`,
    `query:${formatQueryForEmbedding(SPACE_FP_PROBE_QUERY, modelId)}`,
    `doc:${formatDocForEmbedding(SPACE_FP_PROBE_DOC, SPACE_FP_PROBE_TITLE, modelId)}`,
  ];
  const digest = createHash("sha256").update(parts.join("\n")).digest("hex").slice(0, 16);
  return `${SPACE_FP_FORMAT_VERSION}-${digest}`;
}

/**
 * Content-addressed key for one formatted embedding input within a space.
 */
export function computeEmbeddingInputKey(spaceFp: string, formattedInput: string): string {
  return createHash("sha256").update(JSON.stringify([spaceFp, formattedInput])).digest("hex");
}

function encodeEmbeddingBlob(embedding: Float32Array): Uint8Array {
  return new Uint8Array(embedding.buffer, embedding.byteOffset, embedding.byteLength);
}

function decodeEmbeddingBlob(raw: Uint8Array, expectedDimensions: number): Float32Array | null {
  const expectedBytes = expectedDimensions * 4;
  if (expectedDimensions <= 0 || raw.byteLength !== expectedBytes) return null;
  const copy = new Uint8Array(expectedBytes);
  copy.set(raw);
  return new Float32Array(copy.buffer);
}

/**
 * Check whether the cache already holds at least one entry for `(spaceFp, dimensions)`.
 * Used to skip redundant constant-string dimension probes on warm incremental runs.
 */
export function hasCachedSpaceDimensions(db: Database, spaceFp: string, dimensions: number): boolean {
  ensureEmbeddingInputCacheTables(db);
  const row = db.prepare(`
    SELECT 1 FROM embedding_inputs
    WHERE space_fp = ? AND dimensions = ?
    LIMIT 1
  `).get(spaceFp, dimensions);
  return row != null;
}

/**
 * Batch-lookup cached vectors by `input_key` within `spaceFp`.
 * Rows whose stored dimensions do not match `expectedDimensions` (when provided) are ignored.
 */
export function lookupCachedEmbeddingInputs(
  db: Database,
  spaceFp: string,
  inputKeys: readonly string[],
  expectedDimensions?: number,
): Map<string, Float32Array> {
  const result = new Map<string, Float32Array>();
  if (inputKeys.length === 0) return result;
  ensureEmbeddingInputCacheTables(db);

  const uniqueKeys = [...new Set(inputKeys)];
  for (let start = 0; start < uniqueKeys.length; start += SQL_IN_BATCH_SIZE) {
    const slice = uniqueKeys.slice(start, start + SQL_IN_BATCH_SIZE);
    const placeholders = slice.map(() => "?").join(",");
    const rows = db.prepare(`
      SELECT input_key, dimensions, embedding
      FROM embedding_inputs
      WHERE space_fp = ? AND input_key IN (${placeholders})
    `).all(spaceFp, ...slice) as Array<{
      input_key: string;
      dimensions: number;
      embedding: Uint8Array;
    }>;

    for (const row of rows) {
      if (expectedDimensions !== undefined && row.dimensions !== expectedDimensions) {
        continue;
      }
      if (!(row.embedding instanceof Uint8Array)) continue;
      const decoded = decodeEmbeddingBlob(row.embedding, row.dimensions);
      if (decoded) {
        result.set(row.input_key, decoded);
      }
    }
  }

  return result;
}

export type CachedEmbeddingInputEntry = {
  inputKey: string;
  spaceFp: string;
  embedding: Float32Array;
  documentHash?: string;
};

/**
 * Upsert cached embedding inputs and optionally record ownership for a document hash.
 * When `requireActiveDocument` is true, entries whose owning document was retracted
 * mid-inference are skipped completely so no orphaned cache rows are created (Astra #1).
 */
export function putCachedEmbeddingInputs(
  db: Database,
  entries: readonly CachedEmbeddingInputEntry[],
  now: string,
  ownerDocumentHash?: string,
  options?: { requireActiveDocument?: boolean },
): string[] {
  if (entries.length === 0) return [];
  ensureEmbeddingInputCacheTables(db);
  const requireActiveDocument = Boolean(options?.requireActiveDocument);
  const persistedKeys: string[] = [];

  db.transaction(() => {
    const activeStmt = requireActiveDocument
      ? db.prepare(`SELECT 1 FROM documents WHERE hash = ? AND active = 1 LIMIT 1`)
      : null;
    const activeByHash = new Map<string, boolean>();
    const upsertInput = db.prepare(`
      INSERT INTO embedding_inputs (input_key, space_fp, dimensions, embedding, used_at)
      VALUES (?, ?, ?, ?, ?)
      ON CONFLICT(input_key) DO UPDATE SET
        space_fp = excluded.space_fp,
        dimensions = excluded.dimensions,
        embedding = excluded.embedding,
        used_at = excluded.used_at
    `);
    const linkOwner = db.prepare(`
      INSERT OR IGNORE INTO document_embedding_inputs (document_hash, input_key)
      VALUES (?, ?)
    `);

    for (const entry of entries) {
      const dims = entry.embedding.length;
      if (dims <= 0) continue;
      const docHash = entry.documentHash ?? ownerDocumentHash;
      if (requireActiveDocument && activeStmt) {
        if (docHash === undefined) continue;
        let isActive = activeByHash.get(docHash);
        if (isActive === undefined) {
          isActive = activeStmt.get(docHash) != null;
          activeByHash.set(docHash, isActive);
        }
        if (!isActive) continue;
      }
      upsertInput.run(entry.inputKey, entry.spaceFp, dims, encodeEmbeddingBlob(entry.embedding), now);
      if (docHash !== undefined) {
        linkOwner.run(docHash, entry.inputKey);
      }
      persistedKeys.push(entry.inputKey);
    }
  }).immediate();
  return persistedKeys;
}

/**
 * Transfer cached input ownership from a replaced document hash to its new active hash
 * inside an active write transaction (Fable #1). Preserves unchanged prefix vectors
 * across `sync(embed: false) -> cleanupOrphaned*() -> embed()` while still purging
 * retracted/deleted documents immediately because they have no replacement hash.
 */
export function transferDocumentEmbeddingInputs(
  db: Database,
  fromHash: string,
  toHash: string,
): number {
  if (!fromHash || !toHash || fromHash === toHash) return 0;
  ensureEmbeddingInputCacheTables(db);
  // Fable #1: Never transfer stale cache ownership onto a target hash that is already
  // embedded or marked empty (e.g. redacting doc A to content identical to doc B).
  const targetHasVectors = db.prepare(
    `SELECT 1 FROM content_vectors WHERE hash = ? LIMIT 1`,
  ).get(toHash) != null;
  if (targetHasVectors) return 0;
  try {
    const targetHasEmpty = db.prepare(
      `SELECT 1 FROM content_embedding_empty WHERE hash = ? LIMIT 1`,
    ).get(toHash) != null;
    if (targetHasEmpty) return 0;
  } catch {
    // Legacy DBs may not yet have `content_embedding_empty`.
  }
  const hasAny = db.prepare(
    `SELECT 1 FROM document_embedding_inputs WHERE document_hash = ? LIMIT 1`,
  ).get(fromHash);
  if (!hasAny) return 0;
  return db.prepare(`
    INSERT OR IGNORE INTO document_embedding_inputs (document_hash, input_key)
    SELECT ?, input_key FROM document_embedding_inputs WHERE document_hash = ?
  `).run(toHash, fromHash).changes;
}

/**
 * Replace the owned `document_embedding_inputs` set for an active document hash and
 * refresh `used_at` on every owned entry so LRU eviction retains active vectors.
 */
export function replaceDocumentEmbeddingInputs(
  db: Database,
  documentHash: string,
  inputKeys: Iterable<string>,
  now: string,
): void {
  ensureEmbeddingInputCacheTables(db);
  const uniqueKeys = [...new Set(inputKeys)];

  db.transaction(() => {
    const active = db.prepare(`SELECT 1 FROM documents WHERE hash = ? AND active = 1 LIMIT 1`).get(documentHash);
    db.prepare(`DELETE FROM document_embedding_inputs WHERE document_hash = ?`).run(documentHash);
    if (!active || uniqueKeys.length === 0) return;

    const insertLink = db.prepare(`
      INSERT OR IGNORE INTO document_embedding_inputs (document_hash, input_key)
      VALUES (?, ?)
    `);
    const touchUsed = db.prepare(`
      UPDATE embedding_inputs SET used_at = ? WHERE input_key = ?
    `);
    for (const key of uniqueKeys) {
      insertLink.run(documentHash, key);
      touchUsed.run(now, key);
    }
  }).immediate();
}

/**
 * Release ownership rows for specific document hashes (e.g. failed doc or scoped collection clear).
 */
export function releaseDocumentEmbeddingInputs(db: Database, documentHashes: readonly string[]): number {
  if (documentHashes.length === 0) return 0;
  ensureEmbeddingInputCacheTables(db);

  const uniqueHashes = [...new Set(documentHashes)];
  return db.transaction(() => {
    let released = 0;
    for (let start = 0; start < uniqueHashes.length; start += SQL_IN_BATCH_SIZE) {
      const slice = uniqueHashes.slice(start, start + SQL_IN_BATCH_SIZE);
      const placeholders = slice.map(() => "?").join(",");
      released += db.prepare(`
        DELETE FROM document_embedding_inputs
        WHERE document_hash IN (${placeholders})
      `).run(...slice).changes;
    }
    return released;
  }).immediate();
}

/**
 * Release ownership rows for every document hash that is no longer referenced by an active document.
 */
function releaseInactiveDocumentEmbeddingInputs(db: Database): number {
  ensureEmbeddingInputCacheTables(db);
  return db.transaction(() => {
    return db.prepare(`
      DELETE FROM document_embedding_inputs
      WHERE NOT EXISTS (
        SELECT 1 FROM documents d
        WHERE d.hash = document_embedding_inputs.document_hash AND d.active = 1
      )
    `).run().changes;
  }).immediate();
}

/**
 * Delete only `embedding_inputs` rows with zero remaining owners in `document_embedding_inputs`.
 * Short-circuits with zero write transactions when `embedding_inputs` is empty.
 */
export function gcUnreferencedEmbeddingInputs(db: Database): number {
  ensureEmbeddingInputCacheTables(db);
  const hasInputs = db.prepare(`SELECT 1 FROM embedding_inputs LIMIT 1`).get() != null;
  if (!hasInputs) return 0;
  return db.prepare(`
    DELETE FROM embedding_inputs
    WHERE NOT EXISTS (
      SELECT 1 FROM document_embedding_inputs dei
      WHERE dei.input_key = embedding_inputs.input_key
    )
  `).run().changes;
}

/**
 * Delete every `embedding_inputs` row with zero remaining owners in `document_embedding_inputs`,
 * then enforce `embed.cacheMaxEntries` (0 = unlimited) by evicting oldest rows by `used_at`.
 */
function gcEmbeddingInputs(db: Database, options?: { maxEntries?: number }): number {
  ensureEmbeddingInputCacheTables(db);
  const maxEntries = options?.maxEntries ?? resolveSetting("embed.cacheMaxEntries");

  return db.transaction(() => {
    let removed = db.prepare(`
      DELETE FROM embedding_inputs
      WHERE NOT EXISTS (
        SELECT 1 FROM document_embedding_inputs dei
        WHERE dei.input_key = embedding_inputs.input_key
      )
    `).run().changes;

    if (maxEntries > 0) {
      const total = (db.prepare(`SELECT COUNT(*) AS count FROM embedding_inputs`).get() as { count: number }).count;
      const excess = total - maxEntries;
      if (excess > 0) {
        const victims = db.prepare(`
          SELECT input_key FROM embedding_inputs
          ORDER BY used_at ASC, input_key ASC
          LIMIT ?
        `).all(excess) as Array<{ input_key: string }>;

        if (victims.length > 0) {
          const keys = victims.map(v => v.input_key);
          for (let start = 0; start < keys.length; start += SQL_IN_BATCH_SIZE) {
            const slice = keys.slice(start, start + SQL_IN_BATCH_SIZE);
            const placeholders = slice.map(() => "?").join(",");
            db.prepare(`
              DELETE FROM document_embedding_inputs
              WHERE input_key IN (${placeholders})
            `).run(...slice);
            removed += db.prepare(`
              DELETE FROM embedding_inputs
              WHERE input_key IN (${placeholders})
            `).run(...slice).changes;
          }
        }
      }
    }

    return removed;
  }).immediate();
}

/**
 * Enforce only the `embed.cacheMaxEntries` LRU cap without removing unreferenced rows
 * that may still be needed by an in-flight sync→embed cycle.
 */
export function evictEmbeddingInputsToCap(db: Database, options?: { maxEntries?: number }): number {
  ensureEmbeddingInputCacheTables(db);
  const maxEntries = options?.maxEntries ?? resolveSetting("embed.cacheMaxEntries");
  if (maxEntries <= 0) return 0;

  return db.transaction(() => {
    const total = (db.prepare(`SELECT COUNT(*) AS count FROM embedding_inputs`).get() as { count: number }).count;
    const excess = total - maxEntries;
    if (excess <= 0) return 0;

    // Prefer evicting unreferenced rows first, then oldest referenced rows by used_at.
    const victims = db.prepare(`
      SELECT ei.input_key
      FROM embedding_inputs ei
      ORDER BY
        EXISTS (
          SELECT 1 FROM document_embedding_inputs dei
          WHERE dei.input_key = ei.input_key
        ) ASC,
        ei.used_at ASC,
        ei.input_key ASC
      LIMIT ?
    `).all(excess) as Array<{ input_key: string }>;

    if (victims.length === 0) return 0;
    let removed = 0;
    const keys = victims.map(v => v.input_key);
    for (let start = 0; start < keys.length; start += SQL_IN_BATCH_SIZE) {
      const slice = keys.slice(start, start + SQL_IN_BATCH_SIZE);
      const placeholders = slice.map(() => "?").join(",");
      db.prepare(`
        DELETE FROM document_embedding_inputs
        WHERE input_key IN (${placeholders})
      `).run(...slice);
      removed += db.prepare(`
        DELETE FROM embedding_inputs
        WHERE input_key IN (${placeholders})
      `).run(...slice).changes;
    }
    return removed;
  }).immediate();
}

/**
 * Release ownership rows for inactive/deleted documents and GC every unreferenced
 * `embedding_inputs` entry in one pass. Short-circuits with zero write transactions
 * when both cache tables are empty.
 */
export function cleanupInactiveEmbeddingInputs(db: Database, options?: { maxEntries?: number }): number {
  let hasInputs = false;
  let hasLinks = false;
  try {
    hasInputs = db.prepare(`SELECT 1 FROM embedding_inputs LIMIT 1`).get() != null;
    hasLinks = db.prepare(`SELECT 1 FROM document_embedding_inputs LIMIT 1`).get() != null;
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (/no such table/i.test(message)) return 0;
    throw error;
  }
  if (!hasInputs && !hasLinks) return 0;

  releaseInactiveDocumentEmbeddingInputs(db);
  return gcEmbeddingInputs(db, options);
}

/**
 * Clear all cached embedding inputs and document ownership rows (used on global clearAllEmbeddings).
 */
export function clearAllEmbeddingInputs(db: Database): void {
  ensureEmbeddingInputCacheTables(db);
  db.transaction(() => {
    db.exec(`DELETE FROM document_embedding_inputs`);
    db.exec(`DELETE FROM embedding_inputs`);
  }).immediate();
}
