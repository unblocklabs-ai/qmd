import { afterEach, describe, expect, test, vi } from "vitest";
import { mkdir, mkdtemp, rm, utimes, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { createStore, openReadOnlyVectorScanner } from "../src/index.js";
import {
  findBestCutoff,
  findCodeFences,
  getEmbeddingFingerprint,
  insertContent,
  insertDocument,
  insertEmbedding,
  scanBreakPoints,
  type CodeFenceRegion,
} from "../src/store.js";
import { openDatabase } from "../src/db.js";
import { CompiledAllowedPathScope } from "../src/retrieval/scope.js";

const FAKE_MODEL = "phase3-fake-embed-v1";

function unitVec4(a: number, b: number, c: number, d: number): number[] {
  const norm = Math.hypot(a, b, c, d) || 1;
  return [a / norm, b / norm, c / norm, d / norm];
}

function makeFakeLlm(queryVec: number[]) {
  return {
    embedModelName: FAKE_MODEL,
    generateModelName: "unused-gen",
    rerankModelName: "unused-rerank",
    lastEmbedError: null,
    async embed() {
      return { embedding: queryVec, model: FAKE_MODEL };
    },
    async embedStrict() {
      return { embedding: queryVec, model: FAKE_MODEL };
    },
    async embedBatch(texts: string[]) {
      return texts.map(() => ({ embedding: queryVec, model: FAKE_MODEL }));
    },
    async tokenize(text: string) {
      return new Array(Math.max(1, Math.ceil(text.length / 4))).fill(1);
    },
    async dispose() {},
  };
}

const tempDirs: string[] = [];

async function makeTempDir(prefix: string): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), `qmd-phase3-${prefix}-`));
  tempDirs.push(dir);
  return dir;
}

afterEach(async () => {
  vi.restoreAllMocks();
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    try {
      await rm(dir, { recursive: true, force: true });
    } catch {
      // ignore cleanup failures on temp dirs
    }
  }
});

describe("P5 RetrievalScope selectivity planner, shared scope, and 4,096 exact fallback", () => {
  test("dense 95% allowlist takes unfiltered KNN fast path and matches scoped KNN exact top-k", async () => {
    const dir = await makeTempDir("dense-allowlist");
    const dbPath = join(dir, "index.sqlite");
    const store = await createStore({
      dbPath,
      config: {
        models: { embed: FAKE_MODEL },
        collections: { corpus: { projected: true } },
      },
    });

    try {
      const db = store.internal.db;
      const now = new Date().toISOString();
      const fingerprint = getEmbeddingFingerprint(FAKE_MODEL, "regex");
      store.internal.ensureVecTable(4);

      const allPaths: string[] = [];
      db.transaction(() => {
        for (let i = 0; i < 100; i++) {
          const path = `doc-${String(i).padStart(3, "0")}.md`;
          allPaths.push(path);
          const hash = `dense-hash-${i}`;
          const body = `# Doc ${i}\n\nArchitecture note ${i}.`;
          insertContent(db, hash, body, now);
          insertDocument(db, "corpus", path, `Doc ${i}`, hash, now, now);
          // Rank closer as i increases; docs 95..99 are denied, docs 0..94 are allowed.
          const angle = ((100 - i) / 100) * (Math.PI / 2);
          const vec = new Float32Array(unitVec4(Math.cos(angle), Math.sin(angle), 0, 0));
          insertEmbedding(db, hash, 0, 0, vec, FAKE_MODEL, now, 1, fingerprint, body.length);
        }
      })();

      const allowedPaths = { corpus: allPaths.slice(0, 95) };
      const queryVec = unitVec4(1, 0, 0, 0);
      store.internal.llm = makeFakeLlm(queryVec) as never;

      // Spy on prepare to observe whether dense scan uses unfiltered KNN (no hash_seq IN).
      const origPrepare = db.prepare.bind(db);
      let scopedInQueries = 0;
      let unfilteredKnnQueries = 0;
      const spy = vi.spyOn(db, "prepare").mockImplementation((sql: string) => {
        if (/\bFROM vectors_vec\b/i.test(sql)) {
          if (/\bhash_seq IN\b/i.test(sql)) scopedInQueries++;
          else unfilteredKnnQueries++;
        }
        return origPrepare(sql);
      });

      const prevThreshold = process.env.QMD_DENSE_SCOPE_THRESHOLD;
      delete process.env.QMD_DENSE_SCOPE_THRESHOLD;
      try {
        // Dense 95% allowlist (>= 0.35): must take unfiltered KNN fast path.
        const denseResults = await store.searchVector("architecture", {
          collection: "corpus",
          limit: 10,
          allowedPaths,
        });
        expect(unfilteredKnnQueries).toBe(1);
        expect(scopedInQueries).toBe(0);
        expect(denseResults).toHaveLength(10);
        expect(denseResults.map(r => r.displayPath)).toEqual(
          Array.from({ length: 10 }, (_, idx) => `corpus/doc-${String(94 - idx).padStart(3, "0")}.md`),
        );

        // Force scoped KNN (threshold = 1.0) and verify exact top-k equivalence.
        process.env.QMD_DENSE_SCOPE_THRESHOLD = "1.0";
        const scopedResults = await store.searchVector("architecture", {
          collection: "corpus",
          limit: 10,
          allowedPaths,
        });
        expect(scopedInQueries).toBe(1);
        expect(scopedResults.map(r => r.displayPath)).toEqual(denseResults.map(r => r.displayPath));
      } finally {
        spy.mockRestore();
        if (prevThreshold === undefined) delete process.env.QMD_DENSE_SCOPE_THRESHOLD;
        else process.env.QMD_DENSE_SCOPE_THRESHOLD = prevThreshold;
      }

      // Verify openReadOnlyVectorScanner returns the exact same dense allowlist hits.
      const scanner = openReadOnlyVectorScanner(dbPath);
      try {
        const roResults = scanner.scanVector({
          embedding: queryVec,
          model: FAKE_MODEL,
          limit: 10,
          collections: ["corpus"],
          allowedPaths,
        });
        expect(roResults.map(r => r.displayPath)).toEqual(
          Array.from({ length: 10 }, (_, idx) => `corpus/doc-${String(94 - idx).padStart(3, "0")}.md`),
        );
      } finally {
        scanner.close();
      }
    } finally {
      await store.close();
    }
  });

  test("hybrid search compiles allowedPaths once across FTS and vector lanes and cleans up temp table", async () => {
    const dir = await makeTempDir("shared-scope");
    const dbPath = join(dir, "index.sqlite");
    const store = await createStore({
      dbPath,
      config: {
        models: { embed: FAKE_MODEL },
        collections: {
          docs: { projected: true },
          notes: { projected: true },
        },
      },
    });

    try {
      const db = store.internal.db;
      const now = new Date().toISOString();
      const fingerprint = getEmbeddingFingerprint(FAKE_MODEL, "regex");
      store.internal.ensureVecTable(4);

      const seedDoc = (collection: string, path: string, body: string, vec: number[]) => {
        const hash = `h-${collection}-${path}`;
        insertContent(db, hash, body, now);
        insertDocument(db, collection, path, path, hash, now, now);
        insertEmbedding(db, hash, 0, 0, new Float32Array(vec), FAKE_MODEL, now, 1, fingerprint, body.length);
      };

      seedDoc("docs", "allowed.md", "# Allowed\n\nQuantum telemetry architecture guide.", unitVec4(1, 0, 0, 0));
      seedDoc("docs", "secret.md", "# Secret\n\nQuantum telemetry confidential guide.", unitVec4(1, 0, 0, 0));
      seedDoc("notes", "open.md", "# Open\n\nQuantum telemetry notes.", unitVec4(0.9, 0.4, 0, 0));

      store.internal.llm = makeFakeLlm(unitVec4(1, 0, 0, 0)) as never;

      const compileSpy = vi.spyOn(CompiledAllowedPathScope, "compile");
      const results = await store.search({
        query: "quantum telemetry",
        rerank: false,
        allowedPaths: { docs: ["allowed.md"] },
        limit: 10,
      });

      // Compiled once for both vec + lex lanes inside decisionQuery.
      expect(compileSpy).toHaveBeenCalledTimes(1);
      const files = results.map(r => r.file).sort();
      expect(files).toEqual(["qmd://docs/allowed.md", "qmd://notes/open.md"]);

      // Temp table rows must be cleaned up after hybrid search finishes.
      const remaining = db.prepare("SELECT COUNT(*) AS c FROM temp.qmd_allowed_paths").get<{ c: number }>();
      expect(remaining?.c).toBe(0);
    } finally {
      await store.close();
    }
  });

  test("A6 exact cosine fallback fills limit when one huge document saturates the 4,096 KNN ceiling", async () => {
    const dir = await makeTempDir("knn-ceiling");
    const dbPath = join(dir, "index.sqlite");
    const store = await createStore({
      dbPath,
      config: {
        models: { embed: FAKE_MODEL },
        collections: { corpus: { projected: true } },
      },
    });

    try {
      const db = store.internal.db;
      const now = new Date().toISOString();
      const fingerprint = getEmbeddingFingerprint(FAKE_MODEL, "regex");
      store.internal.ensureVecTable(4);

      const hugeBody = "# Huge Transcript\n\n" + "line\n".repeat(4200);
      const hugeHash = "huge-doc-hash";
      const insertChunk = db.prepare(`
        INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at)
        VALUES (?, ?, ?, 5, ?, ?, ?, ?)
      `);
      const insertVec = db.prepare(`INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)`);

      db.transaction(() => {
        insertContent(db, hugeHash, hugeBody, now);
        insertDocument(db, "corpus", "huge.md", "Huge Transcript", hugeHash, now, now);
        const hugeVec = new Float32Array(unitVec4(1, 0, 0, 0));
        // 4,105 chunks (> SQLITE_VEC_MAX_K = 4,096) all closer than the other docs.
        for (let seq = 0; seq < 4105; seq++) {
          insertChunk.run(hugeHash, seq, seq, FAKE_MODEL, fingerprint, 4105, now);
          insertVec.run(`${hugeHash}_${seq}`, hugeVec);
        }

        // 5 distinct smaller documents further from the query vector.
        const others: Array<[string, number[]]> = [
          ["other-1.md", unitVec4(0.9, 0.43, 0, 0)],
          ["other-2.md", unitVec4(0.8, 0.6, 0, 0)],
          ["other-3.md", unitVec4(0.7, 0.71, 0, 0)],
          ["other-4.md", unitVec4(0.6, 0.8, 0, 0)],
          ["other-5.md", unitVec4(0.5, 0.86, 0, 0)],
        ];
        for (const [path, vec] of others) {
          const hash = `hash-${path}`;
          const body = `# ${path}\n\nDistinct match.`;
          insertContent(db, hash, body, now);
          insertDocument(db, "corpus", path, path, hash, now, now);
          insertChunk.run(hash, 0, 0, FAKE_MODEL, fingerprint, 1, now);
          insertVec.run(`${hash}_0`, new Float32Array(vec));
        }
      })();

      store.internal.llm = makeFakeLlm(unitVec4(1, 0, 0, 0)) as never;

      // Without exact cosine fallback, 4,096 KNN slots only find huge.md (1 distinct doc).
      // With fallback, all 4 distinct docs are returned in cosine order.
      const results = await store.searchVector("huge transcript", {
        collection: "corpus",
        limit: 4,
      });
      expect(results.map(r => r.displayPath)).toEqual([
        "corpus/huge.md",
        "corpus/other-1.md",
        "corpus/other-2.md",
        "corpus/other-3.md",
      ]);
    } finally {
      await store.close();
    }
  });
});

describe("P6 content.byte_length pre-hydration size check and bounded Levenshtein", () => {
  test("multiGet enforces maxBytes on exact UTF-8 byte length BEFORE hydrating content.doc (including legacy NULL byte_length)", async () => {
    const dir = await makeTempDir("byte-length");
    const dbPath = join(dir, "index.sqlite");
    const store = await createStore({
      dbPath,
      config: { collections: { docs: { projected: true } } },
    });

    try {
      const db = store.internal.db;
      // 2 UTF-16 chars ("你好") = 6 UTF-8 bytes! Must be rejected by maxBytes: 3.
      await store.upsertDocument("docs", "cjk.md", "你好");
      // 2 ASCII chars ("ok") = 2 UTF-8 bytes. Must pass maxBytes: 3.
      await store.upsertDocument("docs", "small.md", "ok");
      // Simulate a legacy row where byte_length IS NULL (e.g., pre-Phase-3 DB).
      await store.upsertDocument("docs", "legacy-cjk.md", "世界");
      db.prepare("UPDATE content SET byte_length = NULL WHERE doc = '世界'").run();

      const storedBytes = db.prepare("SELECT byte_length FROM content WHERE doc = '你好'").get<{ byte_length: number }>();
      expect(storedBytes?.byte_length).toBe(6);

      // Spy on prepare to ensure oversized bodies ("你好", "世界") are never hydrated into JS memory.
      const origPrepare = db.prepare.bind(db);
      const hydratedDocs: string[] = [];
      const spy = vi.spyOn(db, "prepare").mockImplementation((sql: string) => {
        const stmt = origPrepare(sql);
        if (!/\bSELECT\b[\s\S]*\bdoc\b[\s\S]*\bFROM content\b/i.test(sql)) return stmt;
        return {
          ...stmt,
          get: stmt.get.bind(stmt),
          run: stmt.run.bind(stmt),
          all<T>(...params: Parameters<typeof stmt.all>) {
            const rows = stmt.all<T>(...params);
            for (const row of rows as Array<{ doc?: string }>) {
              if (typeof row?.doc === "string") hydratedDocs.push(row.doc);
            }
            return rows;
          },
        };
      });

      try {
        const { docs, errors } = await store.multiGet("qmd://docs/*.md", {
          includeBody: true,
          maxBytes: 3,
        });
        expect(errors).toEqual([]);
        const byPath = new Map(docs.map(d => [d.doc.filepath, d]));
        expect(byPath.get("qmd://docs/cjk.md")?.skipped).toBe(true);
        expect(byPath.get("qmd://docs/legacy-cjk.md")?.skipped).toBe(true);
        expect(byPath.get("qmd://docs/small.md")?.skipped).toBe(false);
        expect(byPath.get("qmd://docs/small.md")?.doc.body).toBe("ok");
        expect(byPath.get("qmd://docs/small.md")?.doc.bodyLength).toBe(2);

        // Only the approved small doc body was hydrated from SQLite!
        expect(hydratedDocs).toEqual(["ok"]);
      } finally {
        spy.mockRestore();
      }
    } finally {
      await store.close();
    }
  });

  test("findSimilarFiles uses bounded Levenshtein accurately on 2,500+ paths and honors QMD_SUGGESTION_BUDGET", async () => {
    const dir = await makeTempDir("levenshtein");
    const dbPath = join(dir, "index.sqlite");
    const store = await createStore({
      dbPath,
      config: { collections: { docs: { projected: true } } },
    });

    try {
      const db = store.internal.db;
      const now = new Date().toISOString();
      db.transaction(() => {
        insertContent(db, "shared-lev-hash", "# Shared\n\nBody.", now);
        for (let i = 0; i < 2500; i++) {
          insertDocument(db, "docs", `archive/2026/month-${String(i % 12).padStart(2, "0")}/entry-${String(i).padStart(4, "0")}.md`, `Entry ${i}`, "shared-lev-hash", now, now);
        }
        insertDocument(db, "docs", "notes/architecture-guide.md", "Architecture", "shared-lev-hash", now, now);
      })();

      const prevBudget = process.env.QMD_SUGGESTION_BUDGET;
      delete process.env.QMD_SUGGESTION_BUDGET;
      try {
        const start = performance.now();
        const res = await store.get("notes/architcture-guide.md");
        const elapsedMs = performance.now() - start;
        expect("error" in res && res.error === "not_found").toBe(true);
        if ("error" in res && res.error === "not_found") {
          expect(res.similarFiles).toContain("notes/architecture-guide.md");
        }
        expect(elapsedMs).toBeLessThan(2_000);

        // Tight budget stops before reaching the 2501st row.
        process.env.QMD_SUGGESTION_BUDGET = "5";
        const budgeted = await store.get("notes/architcture-guide.md");
        expect("error" in budgeted && budgeted.error === "not_found").toBe(true);
        if ("error" in budgeted && budgeted.error === "not_found") {
          expect(budgeted.similarFiles).not.toContain("notes/architecture-guide.md");
        }

        // 0 = unlimited scans all rows.
        process.env.QMD_SUGGESTION_BUDGET = "0";
        const unlimited = await store.get("notes/architcture-guide.md");
        expect("error" in unlimited && unlimited.error === "not_found").toBe(true);
        if ("error" in unlimited && unlimited.error === "not_found") {
          expect(unlimited.similarFiles).toContain("notes/architecture-guide.md");
        }
      } finally {
        if (prevBudget === undefined) delete process.env.QMD_SUGGESTION_BUDGET;
        else process.env.QMD_SUGGESTION_BUDGET = prevBudget;
      }
    } finally {
      await store.close();
    }
  });
});

describe("B7, B8, B3 incremental indexing, single-write FTS, and orphan vector cleanup", () => {
  test("B7 stat shortcut skips reading unchanged files, honors racy-write 2s guard, supports hash mode, and batches deactivations", async () => {
    const dir = await makeTempDir("reconcile-stat");
    const rootDir = join(dir, "docs");
    const dbPath = join(dir, "index.sqlite");
    await mkdir(rootDir, { recursive: true });

    const stablePath = join(rootDir, "stable.md");
    const racyPath = join(rootDir, "racy.md");
    await writeFile(stablePath, "# Stable\n\nAlpha version 1.\n", "utf8");
    await writeFile(racyPath, "# Racy\n\nGamma version 1.\n", "utf8");

    // Backdate stable.md by 10 seconds so it is safely outside the 2s racy-write window.
    const oldTime = new Date(Date.now() - 10_000);
    await utimes(stablePath, oldTime, oldTime);

    const store = await createStore({
      dbPath,
      config: { collections: { docs: { path: rootDir, pattern: "**/*.md" } } },
    });

    try {
      const first = await store.update();
      expect(first.indexed).toBe(2);

      // Only settled files (> 2s old) persist file_observations; fresh racy.md does not (Fable #1 / Astra #2).
      const obsCount = store.internal.db.prepare("SELECT COUNT(*) AS c FROM file_observations").get<{ c: number }>();
      expect(obsCount?.c).toBe(1);

      // Overwrite stable.md with same byte length AND restore exact old mtime -> proves stat mode skips reading!
      await writeFile(stablePath, "# Stable\n\nAlpha version 2.\n", "utf8");
      await utimes(stablePath, oldTime, oldTime);

      // Overwrite racy.md with same byte length AND keep fresh mtime (< 2s old) -> racy guard forces re-hash!
      const freshTime = new Date();
      await writeFile(racyPath, "# Racy\n\nGamma version 2.\n", "utf8");
      await utimes(racyPath, freshTime, freshTime);

      const second = await store.update({ changeDetection: "stat" });
      expect(second.unchanged).toBe(1); // stable.md skipped via stat shortcut
      expect(second.updated).toBe(1);   // racy.md re-hashed due to 2s racy guard
      expect(await store.getDocumentBody("qmd://docs/stable.md")).toContain("Alpha version 1.");
      expect(await store.getDocumentBody("qmd://docs/racy.md")).toContain("Gamma version 2.");

      // Explicit hash mode always reads & hashes, detecting the same-size/same-mtime change.
      const hashed = await store.update({ changeDetection: "hash" });
      expect(hashed.updated).toBe(1);
      expect(await store.getDocumentBody("qmd://docs/stable.md")).toContain("Alpha version 2.");

      // Normal real edit (new mtime) is immediately detected in stat mode.
      await writeFile(stablePath, "# Stable\n\nAlpha version 3 with more bytes.\n", "utf8");
      const edited = await store.update({ changeDetection: "stat" });
      expect(edited.updated).toBe(1);
      expect(await store.getDocumentBody("qmd://docs/stable.md")).toContain("Alpha version 3");

      // Batched deactivation across >500 files (exercises multi-chunk IN batches + file_observations cleanup).
      for (let i = 0; i < 520; i++) {
        const bulkFile = join(rootDir, `bulk-${String(i).padStart(3, "0")}.md`);
        await writeFile(bulkFile, `# Bulk ${i}\n\nBody ${i}.\n`, "utf8");
        await utimes(bulkFile, oldTime, oldTime);
      }
      const bulkAdded = await store.update({ yieldEveryFiles: 64 });
      expect(bulkAdded.indexed).toBe(520);
      expect(store.internal.db.prepare("SELECT COUNT(*) AS c FROM file_observations").get<{ c: number }>()?.c).toBe(520);

      for (let i = 0; i < 520; i++) {
        await rm(join(rootDir, `bulk-${String(i).padStart(3, "0")}.md`));
      }
      const bulkRemoved = await store.update({ yieldEveryFiles: 64 });
      expect(bulkRemoved.removed).toBe(520);

      const activeDocs = store.internal.db.prepare("SELECT COUNT(*) AS c FROM documents WHERE active = 1").get<{ c: number }>();
      const ftsDocs = store.internal.db.prepare("SELECT COUNT(*) AS c FROM documents_fts").get<{ c: number }>();
      const remainingObs = store.internal.db.prepare("SELECT COUNT(*) AS c FROM file_observations").get<{ c: number }>();
      expect(activeDocs?.c).toBe(2);
      expect(ftsDocs?.c).toBe(2);
      expect(remainingObs?.c).toBe(0);
    } finally {
      await store.close();
    }
  });

  test("B8 single-write FTS drops legacy ai/au triggers on open and indexes CJK, ASCII, rename, and reactivation cleanly", async () => {
    const dir = await makeTempDir("single-write-fts");
    const dbPath = join(dir, "index.sqlite");

    // Seed a legacy DB with old documents_ai / documents_au triggers.
    {
      const seed = openDatabase(dbPath);
      seed.exec(`
        CREATE TABLE content (hash TEXT PRIMARY KEY, doc TEXT NOT NULL, created_at TEXT NOT NULL);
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
        CREATE VIRTUAL TABLE documents_fts USING fts5(filepath, title, body, tokenize='porter unicode61');
        CREATE TRIGGER documents_ai AFTER INSERT ON documents BEGIN
          INSERT INTO documents_fts(rowid, filepath, title, body) VALUES (new.id, new.path, new.title, '');
        END;
        CREATE TRIGGER documents_au AFTER UPDATE ON documents BEGIN
          DELETE FROM documents_fts WHERE rowid = old.id;
        END;
        PRAGMA user_version = 1;
      `);
      seed.close();
    }

    const store = await createStore({
      dbPath,
      config: { collections: { kb: { projected: true } } },
    });

    try {
      const triggerNames = (store.internal.db
        .prepare("SELECT name FROM sqlite_master WHERE type = 'trigger' AND tbl_name = 'documents'")
        .all() as { name: string }[]).map(r => r.name);
      expect(triggerNames).not.toContain("documents_ai");
      expect(triggerNames).not.toContain("documents_au");
      expect(new Set(triggerNames)).toEqual(new Set(["documents_ad", "documents_au_deactivate"]));

      // Insert CJK + ASCII doc.
      await store.upsertDocument("kb", "guide.md", "# 数据库架构\n\nHybrid search engine guide.");
      expect((await store.searchLex("数据库", { collection: "kb" })).map(r => r.displayPath)).toEqual(["kb/guide.md"]);
      expect((await store.searchLex("hybrid", { collection: "kb" })).map(r => r.displayPath)).toEqual(["kb/guide.md"]);

      // Update doc in place.
      await store.upsertDocument("kb", "guide.md", "# 向量检索\n\nUpdated vector retrieval manual.");
      expect(await store.searchLex("数据库", { collection: "kb" })).toEqual([]);
      expect((await store.searchLex("向量检索", { collection: "kb" })).map(r => r.displayPath)).toEqual(["kb/guide.md"]);

      // Rename collection preserves CJK FTS searchability under the new collection name.
      await store.renameCollection("kb", "docs");
      expect((await store.searchLex("向量检索", { collection: "docs" })).map(r => r.displayPath)).toEqual(["docs/guide.md"]);

      // Deactivate removes from FTS; reactivation restores FTS cleanly.
      await store.retractDocument("docs", "guide.md");
      expect(await store.searchLex("向量检索", { collection: "docs" })).toEqual([]);
      expect(store.internal.db.prepare("SELECT COUNT(*) AS c FROM documents_fts").get<{ c: number }>()?.c).toBe(0);

      await store.upsertDocument("docs", "guide.md", "# 向量检索\n\nReactivated manual.");
      expect((await store.searchLex("reactivated", { collection: "docs" })).map(r => r.displayPath)).toEqual(["docs/guide.md"]);
    } finally {
      await store.close();
    }
  });

  test("B3 & B9 filesystem reindex cleans orphaned vectors on edit/delete and preserves llm_cache", async () => {
    const dir = await makeTempDir("orphan-vectors-and-cache");
    const rootDir = join(dir, "docs");
    const dbPath = join(dir, "index.sqlite");
    await mkdir(rootDir, { recursive: true });
    const filePath = join(rootDir, "note.md");
    await writeFile(filePath, "# Note\n\nInitial version.\n", "utf8");

    const store = await createStore({
      dbPath,
      config: {
        models: { embed: FAKE_MODEL },
        collections: { docs: { path: rootDir, pattern: "**/*.md" } },
      },
    });

    try {
      const db = store.internal.db;
      store.internal.llm = makeFakeLlm(unitVec4(1, 0, 0, 0)) as never;
      await store.update();
      await store.embed();

      const oldDoc = db.prepare("SELECT hash FROM documents WHERE collection = 'docs' AND path = 'note.md'").get<{ hash: string }>()!;
      expect(db.prepare("SELECT COUNT(*) AS c FROM content_vectors WHERE hash = ?").get<{ c: number }>(oldDoc.hash)?.c).toBe(1);
      expect(db.prepare("SELECT COUNT(*) AS c FROM vectors_vec WHERE hash_seq = ?").get<{ c: number }>(`${oldDoc.hash}_0`)?.c).toBe(1);

      // Seed content-addressed llm_cache entry (B9).
      store.internal.setCachedResult("content-addressed-key", JSON.stringify(["cached"]));

      // Edit file on disk and reindex -> orphan vectors for oldDoc.hash must be cleaned automatically.
      await writeFile(filePath, "# Note\n\nUpdated version with different hash.\n", "utf8");
      const updated = await store.update();
      expect(updated.updated).toBe(1);

      expect(db.prepare("SELECT COUNT(*) AS c FROM content_vectors WHERE hash = ?").get<{ c: number }>(oldDoc.hash)?.c).toBe(0);
      expect(db.prepare("SELECT COUNT(*) AS c FROM vectors_vec WHERE hash_seq = ?").get<{ c: number }>(`${oldDoc.hash}_0`)?.c).toBe(0);

      // B9: llm_cache entry survived store.update().
      expect(store.internal.getCachedResult("content-addressed-key")).toBe(JSON.stringify(["cached"]));
    } finally {
      await store.close();
    }
  });
});

describe("#9 punctuation-separated lexical search and A6 breakpoint cursor", () => {
  test("#9 searchLex matches file paths, module specifiers, email addresses, hyphens, dots, and negation", async () => {
    const dir = await makeTempDir("lex-punctuation");
    const dbPath = join(dir, "index.sqlite");
    const store = await createStore({
      dbPath,
      config: { collections: { code: { projected: true } } },
    });

    try {
      await store.upsertDocument(
        "code",
        "guide.md",
        "# Guide\n\nInspect src/store.ts using node:sqlite and contact bob@example.com for multi-agent release 2026.4.10.",
      );
      await store.upsertDocument(
        "code",
        "unrelated.md",
        "# Unrelated\n\nGardening tips about soil and compost.",
      );

      expect((await store.searchLex("src/store.ts")).map(r => r.displayPath)).toEqual(["code/guide.md"]);
      expect((await store.searchLex("node:sqlite")).map(r => r.displayPath)).toEqual(["code/guide.md"]);
      expect((await store.searchLex("bob@example.com")).map(r => r.displayPath)).toEqual(["code/guide.md"]);
      expect((await store.searchLex('"inspect src/store.ts"')).map(r => r.displayPath)).toEqual(["code/guide.md"]);
      expect((await store.searchLex("multi-agent")).map(r => r.displayPath)).toEqual(["code/guide.md"]);
      expect((await store.searchLex("2026.4.10")).map(r => r.displayPath)).toEqual(["code/guide.md"]);
      expect(await store.searchLex("src/store.ts -bob@example.com")).toEqual([]);
    } finally {
      await store.close();
    }
  });

  test("A6 findBestCutoff binary search + code fence cursor matches naive linear scan across large documents", () => {
    const sections: string[] = [];
    for (let i = 0; i < 400; i++) {
      sections.push(`## Section ${i}\n\nParagraph text for section ${i} with details.\n\n\`\`\`ts\nconst x${i} = ${i};\n\n# not a heading\n\`\`\`\n`);
    }
    const text = sections.join("\n");
    const breakPoints = scanBreakPoints(text);
    const fences: CodeFenceRegion[] = findCodeFences(text);

    const naiveCutoff = (target: number, windowChars: number): number => {
      const windowStart = target - windowChars;
      let bestScore = -1;
      let bestPos = target;
      for (const bp of breakPoints) {
        if (bp.pos < windowStart) continue;
        if (bp.pos > target) break;
        if (fences.some(f => bp.pos > f.start && bp.pos < f.end)) continue;
        const d = (target - bp.pos) / windowChars;
        const score = bp.score * (1 - d * d * 0.7);
        if (score > bestScore) {
          bestScore = score;
          bestPos = bp.pos;
        }
      }
      return bestPos;
    };

    for (let target = 800; target < text.length; target += 2_000) {
      expect(findBestCutoff(breakPoints, target, 800, 0.7, fences)).toBe(naiveCutoff(target, 800));
    }
  });
});

describe("Phase 3 Round 2 review regressions (Fable #1, Astra #2-#7)", () => {
  test("Fable #1 & Astra #2: same-size same-mtime rewrite inside racy window is detected once settled (>2s later)", async () => {
    const dir = await makeTempDir("racy-settle");
    const rootDir = join(dir, "docs");
    const dbPath = join(dir, "index.sqlite");
    await mkdir(rootDir, { recursive: true });

    const docPath = join(rootDir, "note.md");
    await writeFile(docPath, "# Note\n\nVersion A.\n", "utf8");
    // Place mtime 1,600 ms in the past: still INSIDE the 2,000 ms racy window during scan #1.
    const racyMtime = new Date(Date.now() - 1_600);
    await utimes(docPath, racyMtime, racyMtime);

    const store = await createStore({
      dbPath,
      config: { collections: { docs: { path: rootDir, pattern: "**/*.md" } } },
    });

    try {
      const scan1 = await store.update({ changeDetection: "stat" });
      expect(scan1.indexed).toBe(1);
      // Must NOT persist an untrusted racy observation on scan #1.
      expect(store.internal.db.prepare("SELECT COUNT(*) AS c FROM file_observations").get<{ c: number }>()?.c).toBe(0);

      // Rewrite same byte length with identical mtime inside the same racy tick.
      await writeFile(docPath, "# Note\n\nVersion B.\n", "utf8");
      await utimes(docPath, racyMtime, racyMtime);

      // Advance past the 2,000 ms guard window (racyMtime is now >2.1s old) without changing mtime.
      await new Promise(resolve => setTimeout(resolve, 600));

      const scan2 = await store.update({ changeDetection: "stat" });
      expect(scan2.updated).toBe(1);
      expect(await store.getDocumentBody("qmd://docs/note.md")).toContain("Version B.");
      // Now that mtime is settled (>2s old), scan #2 persists the trustworthy observation.
      expect(store.internal.db.prepare("SELECT COUNT(*) AS c FROM file_observations").get<{ c: number }>()?.c).toBe(1);
    } finally {
      await store.close();
    }
  });

  test("Astra #3: non-filesystem writes (projected upsert / updateDocument) invalidate file_observations", async () => {
    const dir = await makeTempDir("obs-invalidate");
    const rootDir = join(dir, "docs");
    const dbPath = join(dir, "index.sqlite");
    await mkdir(rootDir, { recursive: true });

    const docPath = join(rootDir, "shared.md");
    const oldTime = new Date(Date.now() - 10_000);
    await writeFile(docPath, "# Shared\n\nFilesystem v1.\n", "utf8");
    await utimes(docPath, oldTime, oldTime);

    const store = await createStore({
      dbPath,
      config: { collections: { docs: { path: rootDir, pattern: "**/*.md" } } },
    });

    try {
      await store.update({ changeDetection: "stat" });
      expect(store.internal.db.prepare("SELECT COUNT(*) AS c FROM file_observations").get<{ c: number }>()?.c).toBe(1);

      // Switch collection to projected and overwrite content via upsertDocument.
      await store.addCollection("docs", { projected: true });
      await store.upsertDocument("docs", "shared.md", "# Shared\n\nProjected  v2.\n");
      expect(store.internal.db.prepare("SELECT COUNT(*) AS c FROM file_observations").get<{ c: number }>()?.c).toBe(0);

      // Switch back to filesystem (disk still has same size + oldTime as v1, which differs from DB's v2!).
      await store.addCollection("docs", { path: rootDir, pattern: "**/*.md" });
      const res = await store.update({ changeDetection: "stat" });
      expect(res.updated).toBe(1);
      expect(await store.getDocumentBody("qmd://docs/shared.md")).toContain("Filesystem v1.");
    } finally {
      await store.close();
    }
  });

  test("Astra #4: multiGet runs glob matching, byte_length filtering, and body hydration in one read snapshot", async () => {
    const dir = await makeTempDir("multiget-snapshot");
    const dbPath = join(dir, "index.sqlite");
    const store = await createStore({
      dbPath,
      config: { collections: { docs: { projected: true } } },
    });

    const writerDb = openDatabase(dbPath);
    try {
      await store.upsertDocument("docs", "alpha.md", "# Alpha\n\nOriginal snapshot body.");
      await store.upsertDocument("docs", "beta.md", "# Beta\n\nSecond snapshot body.");

      // Intercept the first SELECT inside findDocuments and delete alpha.md + its content
      // from a separate connection mid-call. A single read transaction must still see the
      // complete snapshot and hydrate alpha.md cleanly without missing bodies.
      const db = store.internal.db;
      const origPrepare = db.prepare.bind(db);
      let mutatedFromOtherConn = false;
      const spy = vi.spyOn(db, "prepare").mockImplementation((sql: string) => {
        const stmt = origPrepare(sql);
        if (!/\bSELECT d\.id, d\.path, d\.collection\b/i.test(sql)) return stmt;
        return {
          ...stmt,
          get: stmt.get.bind(stmt),
          run: stmt.run.bind(stmt),
          all<T>(...params: Parameters<typeof stmt.all>) {
            const rows = stmt.all<T>(...params);
            if (!mutatedFromOtherConn) {
              mutatedFromOtherConn = true;
              writerDb.exec("DELETE FROM documents WHERE collection = 'docs' AND path = 'alpha.md'");
              writerDb.exec("DELETE FROM content WHERE hash NOT IN (SELECT hash FROM documents)");
            }
            return rows;
          },
        };
      });

      try {
        const { docs, errors } = await store.multiGet("qmd://docs/*.md", { includeBody: true });
        expect(mutatedFromOtherConn).toBe(true);
        expect(errors).toEqual([]);
        const byPath = new Map(docs.map(d => [d.doc.filepath, d]));
        expect(byPath.get("qmd://docs/alpha.md")?.skipped).toBe(false);
        expect(byPath.get("qmd://docs/alpha.md")?.doc.body).toContain("Original snapshot body.");
        expect(byPath.get("qmd://docs/beta.md")?.doc.body).toContain("Second snapshot body.");
      } finally {
        spy.mockRestore();
      }
    } finally {
      writerDb.close();
      await store.close();
    }
  });

  test("Astra #5: searchLex preserves Unicode combining marks (decomposed nai\\u0308ve)", async () => {
    const dir = await makeTempDir("combining-marks");
    const dbPath = join(dir, "index.sqlite");
    const store = await createStore({
      dbPath,
      config: { collections: { docs: { projected: true } } },
    });

    try {
      await store.upsertDocument("docs", "nfd.md", "# NFD\n\nA nai\u0308ve parser implementation.");
      await store.upsertDocument("docs", "nfc.md", "# NFC\n\nA na\u00efve caching layer.");
      await store.upsertDocument("docs", "unrelated.md", "# Other\n\nCompletely unrelated text.");

      const decomposedHits = (await store.searchLex("nai\u0308ve")).map(r => r.displayPath).sort();
      expect(decomposedHits).toEqual(["docs/nfc.md", "docs/nfd.md"]);

      const phraseHits = (await store.searchLex('"a nai\u0308ve parser"')).map(r => r.displayPath);
      expect(phraseHits).toEqual(["docs/nfd.md"]);
    } finally {
      await store.close();
    }
  });

  test("Astra #6: interrupted reindex (onProgress throw after committed edit) still cleans orphan vectors", async () => {
    const dir = await makeTempDir("interrupted-orphans");
    const rootDir = join(dir, "docs");
    const dbPath = join(dir, "index.sqlite");
    await mkdir(rootDir, { recursive: true });

    const fileA = join(rootDir, "a.md");
    const fileB = join(rootDir, "b.md");
    await writeFile(fileA, "# A\n\nInitial A.\n", "utf8");
    await writeFile(fileB, "# B\n\nInitial B.\n", "utf8");

    const store = await createStore({
      dbPath,
      config: {
        models: { embed: FAKE_MODEL },
        collections: { docs: { path: rootDir, pattern: "**/*.md" } },
      },
    });

    try {
      const db = store.internal.db;
      store.internal.llm = makeFakeLlm(unitVec4(1, 0, 0, 0)) as never;
      await store.update();
      await store.embed();

      const oldHashA = db.prepare("SELECT hash FROM documents WHERE collection = 'docs' AND path = 'a.md'").get<{ hash: string }>()!.hash;
      const oldHashB = db.prepare("SELECT hash FROM documents WHERE collection = 'docs' AND path = 'b.md'").get<{ hash: string }>()!.hash;
      expect(db.prepare("SELECT COUNT(*) AS c FROM content_vectors WHERE hash IN (?, ?)").get<{ c: number }>(oldHashA, oldHashB)?.c).toBe(2);

      // Edit both files, then abort mid-scan via onProgress throwing after batch 1 commits.
      await writeFile(fileA, "# A\n\nEdited A content.\n", "utf8");
      await writeFile(fileB, "# B\n\nEdited B content.\n", "utf8");

      await expect(
        store.update({
          yieldEveryFiles: 1,
          onProgress: ({ current }) => {
            if (current === 1) throw new Error("simulated mid-reindex abort");
          },
        }),
      ).rejects.toThrow("simulated mid-reindex abort");

      // Zero orphaned vectors remain in content_vectors or vectors_vec despite the mid-run throw.
      const orphanedVectors = db.prepare(`
        SELECT COUNT(*) AS c FROM content_vectors cv
        WHERE NOT EXISTS (SELECT 1 FROM documents d WHERE d.hash = cv.hash AND d.active = 1)
      `).get<{ c: number }>();
      expect(orphanedVectors?.c).toBe(0);
    } finally {
      await store.close();
    }
  });

  test("Astra #7: findSimilarFiles lowercases before length prefilter (Turkish İ length expansion)", async () => {
    const dir = await makeTempDir("turkish-lev");
    const dbPath = join(dir, "index.sqlite");
    const store = await createStore({
      dbPath,
      config: { collections: { docs: { projected: true } } },
    });

    try {
      // "İ".length === 1, whereas "İ".toLowerCase() === "i\u0307" (length 2).
      // Raw length diff |"İzmir.md" (8) - "i\u0307zmir-2026.md" (14)| = 6 > 5,
      // while lowered length diff |9 - 14| = 5 <= 5 and edit distance is exactly 5.
      await store.upsertDocument("docs", "İzmir.md", "# İzmir\n\nCity guide.");

      const similar = store.internal.findSimilarFiles("İzmir-2026.md", 5, 5);
      expect(similar).toContain("İzmir.md");
    } finally {
      await store.close();
    }
  });
});
