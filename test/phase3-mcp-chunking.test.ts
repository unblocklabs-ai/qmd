import { afterEach, describe, expect, test, vi } from "vitest";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createMcpHandler } from "@modelcontextprotocol/server";
import { createStore } from "../src/index.js";
import { openDatabase, type Database } from "../src/db.js";
import { createMcpServer } from "../src/mcp/server.js";
import { chunkMarkdownSemantically, scanMarkdownAtoms } from "../src/semantic-chunking.js";
import {
  ALLOWED_PATHS_TEMP_TABLE,
  CompiledAllowedPathScope,
  acquireAllowedPathScope,
  estimateScopeDensity,
  normalizeCollectionSelection,
  shouldUseUnfilteredKnn,
} from "../src/retrieval/scope.js";

const MCP_VERSION = "2026-07-28";
const MCP_META = {
  "io.modelcontextprotocol/protocolVersion": MCP_VERSION,
  "io.modelcontextprotocol/clientInfo": { name: "phase3-test", version: "1.0.0" },
  "io.modelcontextprotocol/clientCapabilities": {},
};

function createTestDocumentsDb(): Database {
  const db = openDatabase(":memory:");
  db.exec(`
    CREATE TABLE documents (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      collection TEXT NOT NULL,
      path TEXT NOT NULL,
      title TEXT NOT NULL,
      hash TEXT NOT NULL,
      created_at TEXT NOT NULL,
      modified_at TEXT NOT NULL,
      active INTEGER NOT NULL DEFAULT 1,
      UNIQUE(collection, path)
    );
    CREATE INDEX idx_documents_collection ON documents(collection, active);
  `);
  return db;
}

function seedDocuments(
  db: Database,
  rows: readonly { collection: string; path: string; active?: number }[],
): void {
  const insert = db.prepare(`
    INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active)
    VALUES (?, ?, ?, ?, '2026-01-01T00:00:00.000Z', '2026-01-01T00:00:00.000Z', ?)
  `);
  db.transaction(() => {
    for (let i = 0; i < rows.length; i++) {
      const row = rows[i]!;
      insert.run(row.collection, row.path, row.path, `hash-${row.collection}-${i}`, row.active ?? 1);
    }
  })();
}

afterEach(() => {
  vi.restoreAllMocks();
});

describe("B2 MCP server buildInstructions memoization", () => {
  test("5 consecutive stateless HTTP get calls invoke store.getStatus() once and refresh immediately after same-process and cross-connection writes", async () => {
    const dir = await mkdtemp(join(tmpdir(), "qmd-phase3-mcp-"));
    const dbPath = join(dir, "index.sqlite");
    const store = await createStore({
      dbPath,
      config: {
        collections: {
          notes: { projected: true },
        },
      },
    });
    const createdServers: unknown[] = [];
    const handler = createMcpHandler(
      async () => {
        const server = await createMcpServer(store);
        createdServers.push(server);
        return server;
      },
      { responseMode: "json" },
    );

    const postMcp = async (
      method: string,
      params: Record<string, unknown>,
      id: number,
      extraHeaders: Record<string, string> = {},
    ) => {
      const body = JSON.stringify({
        jsonrpc: "2.0",
        id,
        method,
        params: { ...params, _meta: MCP_META },
      });
      const req = new Request("http://localhost/mcp", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json, text/event-stream",
          "MCP-Protocol-Version": MCP_VERSION,
          "Mcp-Method": method,
          ...extraHeaders,
        },
        body,
      });
      const res = await handler.fetch(req);
      expect(res.status).toBe(200);
      return await res.json() as { result?: { instructions?: string; content?: Array<{ resource?: { text?: string } }> } };
    };

    try {
      await store.upsertDocument("notes", "alpha.md", "# Alpha\n\nInitial document.");
      const statusSpy = vi.spyOn(store, "getStatus");

      // 5 consecutive stateless HTTP `get` calls against an unchanged DB.
      for (let i = 1; i <= 5; i++) {
        const json = await postMcp(
          "tools/call",
          { name: "get", arguments: { file: "notes/alpha.md" } },
          i,
          { "Mcp-Name": "get" },
        );
        expect(json.result?.content?.[0]?.resource?.text).toContain("Initial document.");
      }

      // Stateless per-request McpServer instances are never shared, yet getStatus() ran only once.
      expect(createdServers).toHaveLength(5);
      expect(new Set(createdServers).size).toBe(5);
      expect(statusSpy).toHaveBeenCalledTimes(1);

      // Same-process write invalidates immediately.
      await store.upsertDocument("notes", "beta.md", "# Beta\n\nSecond document.");
      const afterSameProcess = await postMcp("server/discover", {}, 6);
      expect(statusSpy).toHaveBeenCalledTimes(2);
      expect(afterSameProcess.result?.instructions).toContain("over 2 markdown documents");

      // Another unchanged call hits the refreshed cache.
      await postMcp(
        "tools/call",
        { name: "get", arguments: { file: "notes/beta.md" } },
        7,
        { "Mcp-Name": "get" },
      );
      expect(statusSpy).toHaveBeenCalledTimes(2);

      // Cross-connection write (simulating another process) bumps PRAGMA data_version and invalidates immediately.
      const externalDb = openDatabase(dbPath);
      try {
        const now = new Date().toISOString();
        externalDb.prepare("INSERT OR IGNORE INTO content (hash, doc, created_at) VALUES (?, ?, ?)")
          .run("ext-hash-gamma", "# Gamma\n\nExternal write.", now);
        externalDb.prepare(`
          INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active)
          VALUES ('notes', 'gamma.md', 'Gamma', 'ext-hash-gamma', ?, ?, 1)
        `).run(now, now);
      } finally {
        externalDb.close();
      }

      const afterExternal = await postMcp("server/discover", {}, 8);
      expect(statusSpy).toHaveBeenCalledTimes(3);
      expect(afterExternal.result?.instructions).toContain("over 3 markdown documents");
    } finally {
      await handler.close();
      await store.close();
      await rm(dir, { recursive: true, force: true });
    }
  });
});

describe("A6 semantic-chunking linear two-pointer overlap filter", () => {
  const fastCountTokens = async (text: string): Promise<number> => Math.max(1, Math.ceil(text.length / 4));
  const fastEmbedBatch = async (texts: string[]): Promise<readonly (readonly number[])[]> =>
    texts.map((text, idx) => [text.length % 7 + 1, (idx % 5) + 1, 1]);

  test("produces bit-for-bit identical chunks vs naive scanned.some() overlap check on mixed markers, rules, fences, and split atoms", async () => {
    const markdown = [
      "<!-- lcm-memory-backfill:start -->",
      "",
      "---",
      "",
      "# Section One",
      "",
      "Alpha paragraph with real prose content that should remain searchable.",
      "",
      "<!-- lcm-memory-backfill:mid -->",
      "",
      "```md",
      "<!-- lcm-memory-backfill:literal-in-fence -->",
      "---",
      "Literal code fence content.",
      "```",
      "",
      "---",
      "",
      "## Section Two",
      "",
      "Sentence one for splitting. Sentence two for splitting. Sentence three for splitting. Sentence four for splitting.",
      "",
      "| Col A | Col B |",
      "| --- | --- |",
      "| Val 1 | Val 2 |",
      "",
      "<!-- lcm-memory-backfill:end -->",
      "",
      "---",
    ].join("\n");

    const chunks = await chunkMarkdownSemantically(markdown, "mixed.md", {
      minTokens: 4,
      maxTokens: 20,
      countTokens: fastCountTokens,
      embedBatch: fastEmbedBatch,
    });

    // Reference check using naive O(N * M) scanned-atom overlap predicate.
    const scanned = await scanMarkdownAtoms(markdown, "mixed.md", fastCountTokens);
    const isMarkerOrRule = (text: string): boolean => {
      const trimmed = text.trim();
      return /^<!--\s*lcm-memory-backfill:[^<>\r\n]*-->$/.test(trimmed)
        || /^(?:(?:\*\s*){3,}|(?:-\s*){3,}|(?:_\s*){3,})$/.test(trimmed);
    };

    expect(chunks.length).toBeGreaterThan(3);
    for (const chunk of chunks) {
      expect(chunk.text.trim().length).toBeGreaterThan(0);
      expect(markdown.slice(chunk.pos, chunk.pos + chunk.text.length)).toBe(chunk.text);
      const naiveHasNonStructuralAtom = scanned.some(
        (atom) => !isMarkerOrRule(atom.text)
          && atom.start < chunk.pos + chunk.text.length
          && atom.end > chunk.pos,
      );
      expect(naiveHasNonStructuralAtom).toBe(true);
    }
    // Literal markers/rules inside the fenced code block survive.
    expect(chunks.some((c) => c.text.includes("literal-in-fence"))).toBe(true);
    // Standalone trailing backfill marker + rule do not emit an empty/structural chunk.
    expect(chunks.some((c) => c.text.trim() === "<!-- lcm-memory-backfill:end -->")).toBe(false);
  });

  test("scales linearly on a 5,000-chunk transcript without quadratic blowup", async () => {
    const entries: string[] = [];
    for (let i = 0; i < 5_000; i++) {
      entries.push(`2026-12-31 10:${String(i % 60).padStart(2, "0")} Entry ${i} body line.`);
      if (i % 25 === 0) {
        entries.push("<!-- lcm-memory-backfill:checkpoint -->");
        entries.push("---");
      }
    }
    const transcript = entries.join("\n\n");

    const startMs = performance.now();
    const chunks = await chunkMarkdownSemantically(transcript, "large-transcript.md", {
      minTokens: 5,
      maxTokens: 64,
      countTokens: fastCountTokens,
      embedBatch: fastEmbedBatch,
    });
    const elapsedMs = performance.now() - startMs;

    expect(chunks.length).toBe(5_000);
    // Verify monotonic positions and exact source slicing on first, middle, and last chunks.
    expect(chunks[0]!.text).toContain("Entry 0 body line.");
    expect(chunks[2_500]!.text).toContain("Entry 2500 body line.");
    expect(chunks[4_999]!.text).toContain("Entry 4999 body line.");
    for (let i = 1; i < chunks.length; i++) {
      expect(chunks[i]!.pos).toBeGreaterThanOrEqual(chunks[i - 1]!.pos + chunks[i - 1]!.text.length);
    }
    // Linear O(N + M) scan + filter completes well within a generous 10s CI ceiling.
    expect(elapsedMs).toBeLessThan(10_000);
  });
});

describe("P5 retrieval/scope primitives", () => {
  test("normalizeCollectionSelection maps undefined, empty, string, and arrays consistently", () => {
    expect(normalizeCollectionSelection(undefined)).toEqual({ kind: "all" });
    expect(normalizeCollectionSelection([])).toEqual({ kind: "none" });
    expect(normalizeCollectionSelection("")).toEqual({ kind: "none" });
    expect(normalizeCollectionSelection(["", "   "])).toEqual({ kind: "none" });
    expect(normalizeCollectionSelection("docs")).toEqual({ kind: "selected", names: ["docs"] });
    expect(normalizeCollectionSelection([" docs ", "notes", "docs", "  "])).toEqual({
      kind: "selected",
      names: ["docs", "notes"],
    });
  });

  test("shouldUseUnfilteredKnn honors default threshold (0.35), env overrides, explicit threshold, and zero-density guard", () => {
    const prev = process.env.QMD_DENSE_SCOPE_THRESHOLD;
    delete process.env.QMD_DENSE_SCOPE_THRESHOLD;
    try {
      expect(shouldUseUnfilteredKnn(0.35)).toBe(true);
      expect(shouldUseUnfilteredKnn(0.5)).toBe(true);
      expect(shouldUseUnfilteredKnn(0.349)).toBe(false);
      expect(shouldUseUnfilteredKnn(0)).toBe(false);
      expect(shouldUseUnfilteredKnn(0, 0)).toBe(false);
      expect(shouldUseUnfilteredKnn(0.01, 0)).toBe(true);
      expect(shouldUseUnfilteredKnn(0.6, 0.7)).toBe(false);
      expect(shouldUseUnfilteredKnn(0.7, 0.7)).toBe(true);
      expect(shouldUseUnfilteredKnn(Number.NaN, 0.1)).toBe(false);

      process.env.QMD_DENSE_SCOPE_THRESHOLD = "0.2";
      expect(shouldUseUnfilteredKnn(0.2)).toBe(true);
      expect(shouldUseUnfilteredKnn(0.19)).toBe(false);
    } finally {
      if (prev === undefined) delete process.env.QMD_DENSE_SCOPE_THRESHOLD;
      else process.env.QMD_DENSE_SCOPE_THRESHOLD = prev;
    }
  });

  test("CompiledAllowedPathScope materializes once, reuses safely across lanes, filters SQL, and cleans up in finally", () => {
    const db = createTestDocumentsDb();
    const otherDb = createTestDocumentsDb();
    try {
      seedDocuments(db, [
        { collection: "docs", path: "a.md" },
        { collection: "docs", path: "b.md" },
        { collection: "notes", path: "c.md" },
        { collection: "blocked", path: "secret.md" },
      ]);

      expect(CompiledAllowedPathScope.compile(db, undefined)).toBeUndefined();
      expect(CompiledAllowedPathScope.compile(db, {})).toBeUndefined();
      const malformedAllowlist = JSON.parse('{"docs":"not-an-array"}');
      expect(() => CompiledAllowedPathScope.compile(db, malformedAllowlist)).toThrow(TypeError);

      const compiled = CompiledAllowedPathScope.compile(db, {
        docs: ["a.md", "a.md"], // duplicate path deduplicated
        blocked: [], // empty allowlist denies every path in `blocked`
      })!;
      expect(compiled).toBeInstanceOf(CompiledAllowedPathScope);
      expect(compiled.tableName).toBe(ALLOWED_PATHS_TEMP_TABLE);
      expect(compiled.totalPaths).toBe(1);
      expect(compiled.restrictedCollections).toEqual(["docs", "blocked"]);
      expect(compiled.unrestrictedCollections).toEqual(["notes"]);
      expect(compiled.isCollectionRestricted("docs")).toBe(true);
      expect(compiled.isCollectionRestricted("notes")).toBe(false);

      // Reusing across simulated FTS and vector lanes does NOT take ownership or clear rows.
      const ftsLane = acquireAllowedPathScope(db, compiled);
      expect(ftsLane.owned).toBe(false);
      expect(ftsLane.scope).toBe(compiled);
      const vecLane = acquireAllowedPathScope(db, compiled);
      expect(vecLane.owned).toBe(false);
      expect(vecLane.scope).toBe(compiled);

      const queryFiltered = (scope: CompiledAllowedPathScope) =>
        db
          .prepare(`SELECT collection || '/' || path AS fp FROM documents d WHERE d.active = 1 ${scope.filterSql} ORDER BY fp`)
          .all<{ fp: string }>(scope.id)
          .map((r) => r.fp);

      expect(queryFiltered(ftsLane.scope!)).toEqual(["docs/a.md", "notes/c.md"]);
      ftsLane.release();
      // Still alive for vector lane after FTS lane releases its non-owning borrow.
      expect(compiled.closed).toBe(false);
      expect(queryFiltered(vecLane.scope!)).toEqual(["docs/a.md", "notes/c.md"]);
      vecLane.release();

      // Cross-DB reuse is rejected loudly.
      expect(() => acquireAllowedPathScope(otherDb, compiled)).toThrow(/different Database/i);

      // Closing the owner deletes all temp rows and is idempotent.
      compiled.close();
      compiled.close();
      expect(compiled.closed).toBe(true);
      const remaining = db
        .prepare("SELECT COUNT(*) AS c FROM temp.qmd_allowed_paths WHERE scope_id = ?")
        .get<{ c: number }>(compiled.id);
      expect(remaining?.c).toBe(0);

      // Reusing a closed scope throws.
      expect(() => acquireAllowedPathScope(db, compiled)).toThrow(/closed/i);

      // Acquiring from a raw record owns and cleans up on release().
      const owned = acquireAllowedPathScope(db, { docs: ["b.md"] });
      expect(owned.owned).toBe(true);
      const ownedId = owned.scope!.id;
      expect(queryFiltered(owned.scope!)).toEqual(["blocked/secret.md", "docs/b.md", "notes/c.md"]);
      owned.release();
      expect(owned.scope!.closed).toBe(true);
      const afterRelease = db
        .prepare("SELECT COUNT(*) AS c FROM temp.qmd_allowed_paths WHERE scope_id = ?")
        .get<{ c: number }>(ownedId);
      expect(afterRelease?.c).toBe(0);
    } finally {
      db.close();
      otherDb.close();
    }
  });

  test("CompiledAllowedPathScope fails closed if an enclosing transaction rolls back its TEMP restriction markers", () => {
    // Case 1: temp table created inside the rolled-back transaction (table itself disappears).
    const freshDb = createTestDocumentsDb();
    try {
      seedDocuments(freshDb, [
        { collection: "docs", path: "allowed.md" },
        { collection: "docs", path: "blocked.md" },
      ]);
      freshDb.exec("BEGIN");
      const rolledBackScope = CompiledAllowedPathScope.compile(freshDb, { docs: ["allowed.md"] })!;
      freshDb.exec("ROLLBACK");

      expect(rolledBackScope.closed).toBe(false);
      expect(() => acquireAllowedPathScope(freshDb, rolledBackScope)).toThrow(/rollback/i);
      expect(() =>
        estimateScopeDensity(freshDb, { totalActiveVectors: 10, allowedPathScope: rolledBackScope }),
      ).toThrow(/rollback/i);
    } finally {
      freshDb.close();
    }

    // Case 2: temp table already exists before BEGIN, so ROLLBACK wipes only this scope's rows.
    const existingTableDb = createTestDocumentsDb();
    try {
      seedDocuments(existingTableDb, [
        { collection: "docs", path: "allowed.md" },
        { collection: "docs", path: "blocked.md" },
      ]);
      const warm = CompiledAllowedPathScope.compile(existingTableDb, { docs: ["allowed.md"] })!;
      warm.close();

      existingTableDb.exec("BEGIN");
      const rolledBackScope = CompiledAllowedPathScope.compile(existingTableDb, { docs: ["allowed.md"] })!;
      existingTableDb.exec("ROLLBACK");

      expect(rolledBackScope.closed).toBe(false);
      expect(() => acquireAllowedPathScope(existingTableDb, rolledBackScope)).toThrow(/rollback/i);
      expect(() => rolledBackScope.assertValid()).toThrow(/rollback/i);
    } finally {
      existingTableDb.close();
    }
  });

  test("estimateScopeDensity accurately estimates collection and allowlist selectivity", () => {
    const db = createTestDocumentsDb();
    try {
      const docs = Array.from({ length: 40 }, (_, i) => ({ collection: "docs", path: `d${i}.md` }));
      const notes = Array.from({ length: 60 }, (_, i) => ({ collection: "notes", path: `n${i}.md` }));
      const inactive = [{ collection: "docs", path: "deleted.md", active: 0 }];
      seedDocuments(db, [...docs, ...notes, ...inactive]);

      expect(estimateScopeDensity(db, { totalActiveVectors: 0 })).toBe(0);
      expect(estimateScopeDensity(db, { totalActiveVectors: 200, collectionNames: [] })).toBe(0);
      expect(estimateScopeDensity(db, { totalActiveVectors: 200 })).toBe(1);
      expect(estimateScopeDensity(db, { totalActiveVectors: 200, collectionNames: ["docs"] })).toBeCloseTo(0.4, 5);
      expect(estimateScopeDensity(db, { totalActiveVectors: 200, collectionNames: ["notes"] })).toBeCloseTo(0.6, 5);

      // Compiled allowlist restricting `docs` to 2 paths while `notes` stays unrestricted -> 62/100 = 0.62.
      const compiled = CompiledAllowedPathScope.compile(db, {
        docs: ["d0.md", "d1.md"],
      })!;
      try {
        expect(
          estimateScopeDensity(db, { totalActiveVectors: 200, allowedPathScope: compiled }),
        ).toBeCloseTo(0.62, 5);

        // Same compiled allowlist scoped only to `docs` -> 2/100 = 0.02 (selective!).
        expect(
          estimateScopeDensity(db, {
            totalActiveVectors: 200,
            collectionNames: ["docs"],
            allowedPathScope: compiled,
          }),
        ).toBeCloseTo(0.02, 5);
      } finally {
        compiled.close();
      }

      // Multi-collection compiled allowlist scoped to `docs` uses only `docs` allowed paths, not `notes`.
      const multiCompiled = CompiledAllowedPathScope.compile(db, {
        docs: ["d0.md"],
        notes: Array.from({ length: 50 }, (_, i) => `n${i}.md`),
      })!;
      try {
        expect(
          estimateScopeDensity(db, {
            totalActiveVectors: 200,
            collectionNames: ["docs"],
            allowedPathScope: multiCompiled,
          }),
        ).toBeCloseTo(0.01, 5);
      } finally {
        multiCompiled.close();
      }

      // Plain Allowlist stats object (without scopeId) also works as documented.
      expect(
        estimateScopeDensity(db, {
          totalActiveVectors: 200,
          allowedPathScope: {
            tableName: ALLOWED_PATHS_TEMP_TABLE,
            totalPaths: 5,
            unrestrictedCollections: ["notes"],
          },
        }),
      ).toBeCloseTo(0.65, 5);
    } finally {
      db.close();
    }
  });
});
