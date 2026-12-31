/**
 * retrieval/scope.ts - Compiled RetrievalScope & Allowlist Selectivity Primitives (P5).
 *
 * Normalizes collection selection, compiles per-query `allowedPaths` allowlists
 * into a reusable SQLite TEMP table handle across both FTS and vector lanes, and
 * estimates scope density so vector search can choose between unfiltered KNN +
 * post-filter and scoped `IN` KNN.
 */

import type { Database } from "../db.js";
import { resolveDenseScopeThreshold } from "../settings.js";

/** Normalized collection selection for a retrieval call. */
export type CollectionSelection =
  | { readonly kind: "all" }
  | { readonly kind: "none" }
  | { readonly kind: "selected"; readonly names: readonly string[] };

/** An omitted collection is unrestricted; an empty array permits no paths. */
export type AllowedDocumentPaths = Readonly<Record<string, readonly string[]>>;

/** Summary of a materialized allowed-path scope for density estimation. */
export interface AllowedPathScopeStats {
  readonly tableName: string;
  readonly totalPaths: number;
  readonly unrestrictedCollections: readonly string[];
  readonly scopeId?: number;
  readonly restrictedCollections?: readonly string[];
}

export interface EstimateScopeDensityParams {
  readonly totalActiveVectors: number;
  readonly collectionNames?: readonly string[];
  readonly allowedPathScope?: AllowedPathScopeStats;
}

export const ALLOWED_PATHS_TEMP_TABLE = "temp.qmd_allowed_paths";

let allowedPathScopeSequence = 0;

/**
 * Normalize raw collection scope input into an explicit tri-state selection:
 * - `undefined` -> `{ kind: "all" }`
 * - `[]` (or whitespace-only entries) -> `{ kind: "none" }`
 * - non-empty string or array -> `{ kind: "selected", names }` (trimmed & deduplicated)
 */
export function normalizeCollectionSelection(
  collections?: string | readonly string[],
): CollectionSelection {
  if (collections === undefined) {
    return { kind: "all" };
  }
  const raw = typeof collections === "string" ? [collections] : Array.from(collections);
  const seen = new Set<string>();
  const names: string[] = [];
  for (const item of raw) {
    const trimmed = item.trim();
    if (trimmed.length > 0 && !seen.has(trimmed)) {
      seen.add(trimmed);
      names.push(trimmed);
    }
  }
  if (names.length === 0) {
    return { kind: "none" };
  }
  return { kind: "selected", names };
}

function listActiveCollections(db: Database): string[] {
  try {
    return db
      .prepare("SELECT DISTINCT collection FROM documents WHERE active = 1 ORDER BY collection")
      .all<{ collection: string }>()
      .map((row) => row.collection);
  } catch {
    return [];
  }
}

/**
 * Reusable materialized `allowedPaths` handle backed by `temp.qmd_allowed_paths`.
 *
 * Compile once at the top of a hybrid query and pass the same instance to both
 * FTS and vector search lanes to avoid double temp-table materialization; release
 * in `finally` via `close()`.
 */
export class CompiledAllowedPathScope implements AllowedPathScopeStats {
  readonly db: Database;
  readonly id: number;
  readonly scopeId: number;
  readonly tableName: string = ALLOWED_PATHS_TEMP_TABLE;
  readonly filterSql: string;
  readonly totalPaths: number;
  readonly restrictedCollections: readonly string[];
  readonly unrestrictedCollections: readonly string[];
  private _closed = false;

  private constructor(
    db: Database,
    id: number,
    totalPaths: number,
    restrictedCollections: readonly string[],
    unrestrictedCollections: readonly string[],
  ) {
    this.db = db;
    this.id = id;
    this.scopeId = id;
    this.totalPaths = totalPaths;
    this.restrictedCollections = restrictedCollections;
    this.unrestrictedCollections = unrestrictedCollections;
    this.filterSql = `AND NOT EXISTS (
      SELECT 1 FROM temp.qmd_allowed_paths AS restricted
      WHERE restricted.scope_id = ?
        AND restricted.collection = d.collection
        AND restricted.path = ''
        AND NOT EXISTS (
          SELECT 1 FROM temp.qmd_allowed_paths AS allowed
          WHERE allowed.scope_id = restricted.scope_id
            AND allowed.collection = d.collection
            AND allowed.path = '/' || d.path
        )
    )`;
  }

  get closed(): boolean {
    return this._closed;
  }

  isCollectionRestricted(collection: string): boolean {
    return this.restrictedCollections.includes(collection);
  }

  /**
   * Verify that all expected restriction marker rows still exist in
   * `temp.qmd_allowed_paths`. Fails closed if the TEMP table or any sentinel
   * row disappeared (for example after an enclosing transaction ROLLBACK).
   */
  assertValid(): void {
    if (this._closed) {
      throw new Error("Cannot reuse a closed CompiledAllowedPathScope");
    }
    let markerCount = 0;
    try {
      const row = this.db
        .prepare("SELECT COUNT(*) AS count FROM temp.qmd_allowed_paths WHERE scope_id = ? AND path = ''")
        .get<{ count: number }>(this.id);
      markerCount = row?.count ?? 0;
    } catch (error) {
      throw new Error(
        "Compiled allowed-path scope was invalidated by a transaction rollback or missing temp table",
        { cause: error },
      );
    }
    if (markerCount !== this.restrictedCollections.length) {
      throw new Error(
        `Compiled allowed-path scope was invalidated by a transaction rollback (expected ${this.restrictedCollections.length} restriction markers, found ${markerCount})`,
      );
    }
  }

  /** Idempotently delete this scope's rows from `temp.qmd_allowed_paths`. */
  close(): void {
    if (this._closed) return;
    this._closed = true;
    try {
      this.db.prepare("DELETE FROM temp.qmd_allowed_paths WHERE scope_id = ?").run(this.id);
    } catch {
      // Cleanup must not mask the search result or error. Scope IDs are never reused.
    }
  }

  /**
   * Materialize an `allowedPaths` record into `temp.qmd_allowed_paths`.
   * Returns `undefined` when `allowedPaths` is undefined or has no restricted collections.
   */
  static compile(
    db: Database,
    allowedPaths: AllowedDocumentPaths | undefined,
    candidateCollections?: readonly string[],
  ): CompiledAllowedPathScope | undefined {
    if (allowedPaths === undefined) return undefined;
    const entries = Object.entries(allowedPaths);
    if (entries.length === 0) return undefined;
    for (const [collection, paths] of entries) {
      if (!Array.isArray(paths)) {
        throw new TypeError(`allowedPaths[${JSON.stringify(collection)}] must be an array`);
      }
    }

    const id = ++allowedPathScopeSequence;
    db.exec(`CREATE TEMP TABLE IF NOT EXISTS qmd_allowed_paths (
      scope_id INTEGER NOT NULL,
      collection TEXT NOT NULL,
      path TEXT NOT NULL,
      PRIMARY KEY (scope_id, collection, path)
    )`);

    const insert = db.prepare(
      "INSERT OR IGNORE INTO temp.qmd_allowed_paths (scope_id, collection, path) VALUES (?, ?, ?)",
    );
    let totalPaths = 0;
    db.transaction(() => {
      for (const [collection, paths] of entries) {
        // Reserve the empty key for the collection marker, including for an empty allowlist.
        insert.run(id, collection, "");
        for (const path of paths) {
          const result = insert.run(id, collection, "/" + path);
          totalPaths += result.changes;
        }
      }
    })();

    const restrictedCollections = entries.map(([collection]) => collection);
    const restrictedSet = new Set(restrictedCollections);
    const allCandidates = candidateCollections !== undefined
      ? Array.from(new Set(candidateCollections))
      : listActiveCollections(db);
    const unrestrictedCollections = allCandidates.filter((collection) => !restrictedSet.has(collection));

    return new CompiledAllowedPathScope(
      db,
      id,
      totalPaths,
      restrictedCollections,
      unrestrictedCollections,
    );
  }
}

export type AllowedPathScopeInput = AllowedDocumentPaths | CompiledAllowedPathScope;

export interface AcquiredAllowedPathScope {
  readonly scope: CompiledAllowedPathScope | undefined;
  readonly owned: boolean;
  release(): void;
}

/**
 * Reuse an existing `CompiledAllowedPathScope` without re-materializing or taking
 * ownership, or compile a raw `AllowedDocumentPaths` record with an owned `release()`.
 */
export function acquireAllowedPathScope(
  db: Database,
  allowedPaths: AllowedPathScopeInput | undefined,
  candidateCollections?: readonly string[],
): AcquiredAllowedPathScope {
  if (allowedPaths === undefined) {
    return { scope: undefined, owned: false, release: () => {} };
  }
  if (allowedPaths instanceof CompiledAllowedPathScope) {
    if (allowedPaths.closed) {
      throw new Error("Cannot reuse a closed CompiledAllowedPathScope");
    }
    if (allowedPaths.db !== db) {
      throw new Error("Cannot reuse a CompiledAllowedPathScope across different Database connections");
    }
    allowedPaths.assertValid();
    return { scope: allowedPaths, owned: false, release: () => {} };
  }
  const scope = CompiledAllowedPathScope.compile(db, allowedPaths, candidateCollections);
  return {
    scope,
    owned: scope !== undefined,
    release: () => scope?.close(),
  };
}

/**
 * Estimate the fraction `[0, 1]` of indexed active vectors eligible under
 * `(collectionNames, allowedPathScope)` using fast index-only document counts.
 */
export function estimateScopeDensity(
  db: Database,
  params: EstimateScopeDensityParams,
): number {
  const { totalActiveVectors, collectionNames, allowedPathScope } = params;
  if (!Number.isFinite(totalActiveVectors) || totalActiveVectors <= 0) return 0;
  if (collectionNames !== undefined && collectionNames.length === 0) return 0;

  if (collectionNames === undefined && allowedPathScope === undefined) {
    return 1;
  }

  let totalActiveDocs: number;
  let scopedActiveDocs: number;
  if (collectionNames === undefined) {
    const row = db
      .prepare("SELECT COUNT(*) AS total FROM documents WHERE active = 1")
      .get<{ total: number }>();
    totalActiveDocs = row?.total ?? 0;
    scopedActiveDocs = totalActiveDocs;
  } else {
    const row = db
      .prepare(`
        SELECT
          COUNT(*) AS total,
          COALESCE(SUM(collection IN (SELECT value FROM json_each(?))), 0) AS scoped
        FROM documents
        WHERE active = 1
      `)
      .get<{ total: number; scoped: number }>(JSON.stringify(collectionNames));
    totalActiveDocs = row?.total ?? 0;
    scopedActiveDocs = row?.scoped ?? 0;
  }

  if (totalActiveDocs <= 0 || scopedActiveDocs <= 0) return 0;

  if (allowedPathScope === undefined) {
    return Math.min(1, Math.max(0, scopedActiveDocs / totalActiveDocs));
  }
  if (allowedPathScope instanceof CompiledAllowedPathScope) {
    allowedPathScope.assertValid();
  }

  const collectionSet = collectionNames !== undefined ? new Set(collectionNames) : undefined;
  const effectiveUnrestricted = collectionSet !== undefined
    ? allowedPathScope.unrestrictedCollections.filter((name) => collectionSet.has(name))
    : Array.from(new Set(allowedPathScope.unrestrictedCollections));

  let unrestrictedDocs = 0;
  if (effectiveUnrestricted.length > 0) {
    const row = db
      .prepare(`
        SELECT COUNT(*) AS count
        FROM documents
        WHERE active = 1
          AND collection IN (SELECT value FROM json_each(?))
      `)
      .get<{ count: number }>(JSON.stringify(effectiveUnrestricted));
    unrestrictedDocs = row?.count ?? 0;
  }

  const restrictedActiveDocs = Math.max(0, scopedActiveDocs - unrestrictedDocs);
  let allowedPathsInScope = Math.max(0, allowedPathScope.totalPaths);
  if (
    collectionNames !== undefined
    && allowedPathScope.scopeId !== undefined
    && allowedPathScope.tableName === ALLOWED_PATHS_TEMP_TABLE
  ) {
    const row = db
      .prepare(`
        SELECT COUNT(*) AS count
        FROM temp.qmd_allowed_paths
        WHERE scope_id = ?
          AND path != ''
          AND collection IN (SELECT value FROM json_each(?))
      `)
      .get<{ count: number }>(allowedPathScope.scopeId, JSON.stringify(collectionNames));
    allowedPathsInScope = row?.count ?? 0;
  }

  const eligibleRestrictedDocs = Math.min(restrictedActiveDocs, allowedPathsInScope);
  const eligibleDocs = unrestrictedDocs + eligibleRestrictedDocs;
  return Math.min(1, Math.max(0, eligibleDocs / totalActiveDocs));
}

/**
 * Decide whether unfiltered KNN + post-filter beats scoped `IN` KNN for a given
 * estimated scope density. Uses `retrieval.denseScopeThreshold` when `threshold`
 * is omitted.
 */
export function shouldUseUnfilteredKnn(density: number, threshold?: number): boolean {
  if (!Number.isFinite(density) || density <= 0) return false;
  const resolvedThreshold = threshold !== undefined
    ? (Number.isFinite(threshold) ? Math.min(1, Math.max(0, threshold)) : resolveDenseScopeThreshold())
    : resolveDenseScopeThreshold();
  return density >= resolvedThreshold;
}
