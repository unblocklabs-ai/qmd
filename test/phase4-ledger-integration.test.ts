import { afterEach, describe, expect, test } from "vitest";
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { loadSqliteVec, openDatabase } from "../src/db.js";
import { EmbedError, QmdError } from "../src/errors.js";
import { createStore as createSdkStore } from "../src/index.js";
import { LlamaCpp, setDefaultLlamaCpp } from "../src/llm.js";
import { computeEmbeddingSpaceFingerprint } from "../src/embedding/input-cache.js";
import {
  LEDGER_SCHEMA_VERSION,
  checkLedgerDrift,
  findEmbedSpace,
  getLedgerSchemaVersion,
  hasLedgerTables,
  spaceVecTableName,
} from "../src/embedding/ledger.js";
import {
  clearAllEmbeddings,
  createStore,
  generateEmbeddings,
  getEmbeddingFingerprint,
  getHashesNeedingEmbedding,
  getStoredChunkSpans,
  hasVectorIndex,
  openReadOnlyVectorScanner,
} from "../src/store.js";

const tempDirs: string[] = [];

async function makeTempDir(prefix: string): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), `qmd-phase4-int-${prefix}-`));
  tempDirs.push(dir);
  return dir;
}

afterEach(async () => {
  setDefaultLlamaCpp(null);
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    await rm(dir, { recursive: true, force: true });
  }
});

function deterministicVec(text: string, dims: number): number[] {
  const vec = new Array<number>(dims).fill(0);
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) {
    h = Math.imul(h ^ text.charCodeAt(i), 16777619) >>> 0;
    vec[i % dims] = (vec[i % dims] ?? 0) + (((h & 0xff) / 127.5) - 1);
  }
  let norm = 0;
  for (const v of vec) norm += v * v;
  const inv = norm > 0 ? 1 / Math.sqrt(norm) : 1 / Math.sqrt(dims);
  return vec.map(v => (norm > 0 ? v * inv : inv));
}

function createFakeEmbedLlm(options: {
  model: string;
  dims: number;
  embedText?: (text: string) => number[];
  failWhen?: (text: string) => boolean;
  onEmbedText?: (text: string) => void;
}): LlamaCpp {
  const { model, dims, embedText, failWhen, onEmbedText } = options;
  const vectorFor = (text: string) => (embedText ? embedText(text) : deterministicVec(text, dims));
  const llm = Object.assign(new LlamaCpp({ embedModel: model, inactivityTimeoutMs: 0 }), {
    async tokenize(text: string) {
      return new Array(Math.max(1, Math.ceil(text.length / 4))).fill(1);
    },
    async detokenize(tokens: readonly number[]) {
      return "x".repeat(tokens.length * 4);
    },
    async getEmbedModelIdentity() {
      return { modelId: model, maxInputTokens: 2048 };
    },
    async embedStrict(text: string) {
      onEmbedText?.(text);
      if (failWhen?.(text)) {
        const err = new EmbedError("input_rejected", `poison input rejected`);
        throw err;
      }
      return { embedding: vectorFor(text), model };
    },
    async embed(text: string) {
      return await llm.embedStrict(text);
    },
    async embedBatchDetailed(texts: string[]) {
      return texts.map((text) => {
        onEmbedText?.(text);
        if (failWhen?.(text)) {
          const err = new EmbedError("input_rejected", `poison input rejected`);
          return { ok: false as const, error: err };
        }
        return { ok: true as const, result: { embedding: vectorFor(text), model } };
      });
    },
    async embedBatch(texts: string[]) {
      const items = await llm.embedBatchDetailed(texts);
      return items.map(item => (item.ok ? item.result : null));
    },
    async withEmbeddingPool<T>(operation: () => Promise<T>): Promise<T> {
      return await operation();
    },
    async dispose() {},
  });
  return llm;
}

describe("Phase 4 ledger end-to-end integration", () => {
  test("zero-dark-window strategy switch keeps all 4 docs searchable mid-migration (abort + poison failure)", async () => {
    const base = await makeTempDir("zero-dark");
    const dbPath = join(base, "index.sqlite");
    const model = "hf:test/zero-dark-3d.gguf";

    const sdk = await createSdkStore({
      dbPath,
      config: {
        models: { embed: model },
        collections: { docs: { projected: true } },
      },
    });

    try {
      let failGammaSemantic = false;
      const llm = createFakeEmbedLlm({
        model,
        dims: 3,
        embedText: (text) => {
          if (text.includes("ALPHA_TOPIC")) return [1, 0, 0];
          if (text.includes("BETA_TOPIC")) return [0, 1, 0];
          if (text.includes("GAMMA_TOPIC")) return [0, 0, 1];
          if (text.includes("DELTA_TOPIC")) return [0.7, 0.7, 0];
          return [0.577, 0.577, 0.577];
        },
        failWhen: (text) => failGammaSemantic && text.includes("GAMMA_TOPIC"),
      });
      sdk.internal.llm = llm;
      setDefaultLlamaCpp(llm);

      await sdk.syncProjectedCollection("docs", [
        { path: "doc1.md", content: "# Alpha\n\nALPHA_TOPIC detailed content for alpha." },
        { path: "doc2.md", content: "# Beta\n\nBETA_TOPIC detailed content for beta." },
        {
          path: "doc3.md",
          content: [
            "# Gamma",
            "",
            "GAMMA_TOPIC first paragraph explaining architecture.",
            "",
            "## Details",
            "",
            "GAMMA_TOPIC second paragraph with distinct semantic section.",
          ].join("\n"),
        },
        { path: "doc4.md", content: "# Delta\n\nDELTA_TOPIC detailed content for delta." },
      ], { embed: false });

      // Step 1: Embed all 4 docs under `regex`.
      const initial = await sdk.embed({ chunkStrategy: "regex" });
      expect(initial.complete).toBe(true);
      expect(initial.docsEmbedded).toBe(4);

      const db = sdk.internal.db;
      const space = findEmbedSpace(db, model, computeEmbeddingSpaceFingerprint(model));
      expect(space).not.toBeNull();
      const regexFp = getEmbeddingFingerprint(model, "regex");
      const autoFp = getEmbeddingFingerprint(model, "auto");
      const semanticFp = getEmbeddingFingerprint(model, "semantic");

      // Step 2: Switch `regex` -> `auto` with maxDocsPerBatch: 2, aborting after batch 1 (2 docs).
      const controller = new AbortController();
      await expect(
        sdk.embed({
          chunkStrategy: "auto",
          maxDocsPerBatch: 2,
          signal: controller.signal,
          onProgress: (info) => {
            if (info.chunksEmbedded >= 2) controller.abort();
          },
        }),
      ).rejects.toThrow();

      // Verify manifest states mid-migration: 2 serving on `auto`, 2 STILL serving on `regex`!
      const servingByFp = db.prepare(`
        SELECT chunker_fp, COUNT(*) AS n
        FROM doc_manifests
        WHERE space_id = ? AND serving = 1 AND state = 'complete'
        GROUP BY chunker_fp
      `).all<{ chunker_fp: string; n: number }>(space!.id);
      const countByFp = new Map(servingByFp.map(r => [r.chunker_fp, r.n]));
      expect(countByFp.get(autoFp)).toBe(2);
      expect(countByFp.get(regexFp)).toBe(2);

      // ZERO DARK WINDOW: ALL 4 docs remain vector-searchable right now!
      const hitsAlpha = await sdk.internal.searchVec("alpha", model, 10, "docs", undefined, [1, 0, 0]);
      const hitsGamma = await sdk.internal.searchVec("gamma", model, 10, "docs", undefined, [0, 0, 1]);
      expect(hitsAlpha.map(h => h.displayPath)).toContain("docs/doc1.md");
      expect(hitsAlpha.map(h => h.displayPath)).toContain("docs/doc2.md");
      expect(hitsAlpha.map(h => h.displayPath)).toContain("docs/doc3.md");
      expect(hitsAlpha.map(h => h.displayPath)).toContain("docs/doc4.md");
      expect(hitsGamma[0]?.displayPath).toBe("docs/doc3.md");
      expect(hitsGamma[0]?.ref?.embedFingerprint).toBe(regexFp);
      expect(hitsAlpha[0]?.displayPath).toBe("docs/doc1.md");
      expect(hitsAlpha[0]?.ref?.embedFingerprint).toBe(autoFp);

      // Remaining pending count for `auto` is 2.
      expect(getHashesNeedingEmbedding(db, "docs", model, "auto")).toBe(2);

      // Step 3: Finish the `auto` migration -> all 4 upgraded.
      const finishAuto = await sdk.embed({ chunkStrategy: "auto" });
      expect(finishAuto.complete).toBe(true);
      expect(finishAuto.docsEmbedded).toBe(2);
      expect(getHashesNeedingEmbedding(db, "docs", model, "auto")).toBe(0);

      const finalAutoServing = db.prepare(`
        SELECT chunker_fp, COUNT(*) AS n
        FROM doc_manifests
        WHERE space_id = ? AND serving = 1 AND state = 'complete'
        GROUP BY chunker_fp
      `).all<{ chunker_fp: string; n: number }>(space!.id);
      expect(finalAutoServing).toEqual([{ chunker_fp: autoFp, n: 4 }]);

      // Step 4: Switch `auto` -> `semantic` with doc3 failing -> doc3 keeps serving `auto` while
      // recording `failed` (`attempts = 1`) for `semantic`!
      failGammaSemantic = true;
      const partialSemantic = await sdk.embed({ chunkStrategy: "semantic" });
      expect(partialSemantic.complete).toBe(false);
      expect(partialSemantic.docsFailed).toBe(1);
      expect(partialSemantic.docsEmbedded).toBe(3);

      const gammaStillSearchable = await sdk.internal.searchVec("gamma", model, 10, "docs", undefined, [0, 0, 1]);
      expect(gammaStillSearchable[0]?.displayPath).toBe("docs/doc3.md");
      expect(gammaStillSearchable[0]?.ref?.embedFingerprint).toBe(autoFp);

      // Resolving the failure upgrades doc3 to `semantic` cleanly.
      failGammaSemantic = false;
      const finishSemantic = await sdk.embed({ chunkStrategy: "semantic" });
      expect(finishSemantic.complete).toBe(true);
      expect(finishSemantic.docsEmbedded).toBe(1);

      const finalSemanticServing = db.prepare(`
        SELECT chunker_fp, COUNT(*) AS n
        FROM doc_manifests
        WHERE space_id = ? AND serving = 1 AND state = 'complete'
        GROUP BY chunker_fp
      `).all<{ chunker_fp: string; n: number }>(space!.id);
      expect(finalSemanticServing).toEqual([{ chunker_fp: semanticFp, n: 4 }]);
    } finally {
      await sdk.close();
    }
  });

  test("poison document sorts last by attempts ASC on subsequent embed runs", async () => {
    const base = await makeTempDir("attempts-order");
    const dbPath = join(base, "index.sqlite");
    const model = "hf:test/attempts-order-3d.gguf";

    const sdk = await createSdkStore({
      dbPath,
      config: {
        models: { embed: model },
        collections: { docs: { projected: true } },
      },
    });

    try {
      let poisonFails = true;
      const embedOrder: string[] = [];
      const llm = createFakeEmbedLlm({
        model,
        dims: 3,
        failWhen: (text) => poisonFails && text.includes("POISON_DOC_A"),
        onEmbedText: (text) => {
          if (text.includes("POISON_DOC_A")) embedOrder.push("a.md");
          else if (text.includes("HEALTHY_DOC_B")) embedOrder.push("b.md");
          else if (text.includes("SEED_DOC_C")) embedOrder.push("c.md");
        },
      });
      sdk.internal.llm = llm;
      setDefaultLlamaCpp(llm);

      // Run 1: a.md (poison) fails -> attempts = 1; c.md succeeds -> establishes space.
      await sdk.syncProjectedCollection("docs", [
        { path: "a.md", content: "# A\n\nPOISON_DOC_A content." },
        { path: "c.md", content: "# C\n\nSEED_DOC_C content." },
      ], { embed: false });

      const run1 = await sdk.embed({ maxDocsPerBatch: 1 });
      expect(run1.complete).toBe(false);
      expect(run1.docsEmbedded).toBe(1);
      expect(run1.docsFailed).toBe(1);

      const db = sdk.internal.db;
      const space = findEmbedSpace(db, model, computeEmbeddingSpaceFingerprint(model));
      expect(space).not.toBeNull();
      const failedRow = db.prepare(`
        SELECT m.attempts, m.state
        FROM doc_manifests m
        JOIN documents d ON d.hash = m.doc_hash
        WHERE d.path = 'a.md' AND m.space_id = ?
      `).get<{ attempts: number; state: string }>(space!.id);
      expect(failedRow).toEqual({ attempts: 1, state: "failed" });

      // Add b.md (attempts = 0, alphabetically AFTER a.md).
      await sdk.upsertDocument("docs", "b.md", "# B\n\nHEALTHY_DOC_B content.");

      // Run 2: b.md (attempts = 0) MUST be attempted BEFORE a.md (attempts = 1)!
      embedOrder.length = 0;
      poisonFails = false;
      const run2 = await sdk.embed({ maxDocsPerBatch: 1 });
      expect(run2.complete).toBe(true);
      expect(run2.docsEmbedded).toBe(2);
      expect(embedOrder).toEqual(["b.md", "a.md"]);
    } finally {
      await sdk.close();
    }
  });

  test("forward-compat gate refuses writes when PRAGMA user_version > 2 with QmdError('schema_too_new')", async () => {
    const base = await makeTempDir("too-new");
    const dbPath = join(base, "future.sqlite");
    const db = openDatabase(dbPath);
    db.exec("PRAGMA user_version = 99");
    db.close();

    let caught: unknown;
    try {
      createStore(dbPath);
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(QmdError);
    expect((caught as QmdError).code).toBe("schema_too_new");

    let sdkCaught: unknown;
    try {
      await createSdkStore({ dbPath, config: { collections: {} } });
    } catch (err) {
      sdkCaught = err;
    }
    expect(sdkCaught).toBeInstanceOf(QmdError);
    expect((sdkCaught as QmdError).code).toBe("schema_too_new");
  });

  test("real on-disk v1 -> v2 migration creates .pre-v2.bak, preserves read-only v1 scanning, and serves v2 vectors", async () => {
    const base = await makeTempDir("v1-migrate");
    const dbPath = join(base, "legacy-v1.sqlite");
    const model = "hf:test/v1-migrate-3d.gguf";
    const fp = getEmbeddingFingerprint(model, "regex");
    const now = "2026-12-20T00:00:00.000Z";

    // Build a genuine on-disk v1 database with content_vectors + vectors_vec.
    const v1 = openDatabase(dbPath);
    loadSqliteVec(v1);
    v1.exec("PRAGMA foreign_keys = ON");
    v1.exec("PRAGMA user_version = 1");
    v1.exec(`
      CREATE TABLE content (hash TEXT PRIMARY KEY, doc TEXT NOT NULL, created_at TEXT NOT NULL);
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
      );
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
      );
      CREATE TABLE store_collections (
        name TEXT PRIMARY KEY,
        path TEXT NOT NULL,
        pattern TEXT NOT NULL DEFAULT '**/*.md',
        ignore_patterns TEXT,
        include_by_default INTEGER DEFAULT 1,
        update_command TEXT,
        context TEXT,
        projected INTEGER NOT NULL DEFAULT 0
      );
      CREATE TABLE store_config (key TEXT PRIMARY KEY, value TEXT);
      CREATE VIRTUAL TABLE vectors_vec USING vec0(hash_seq TEXT PRIMARY KEY, embedding float[3] distance_metric=cosine);
    `);

    const doc1 = "# Alpha\n\nLegacy alpha vector document.";
    const doc2 = "# Beta\n\nLegacy beta vector document.";
    const hash1 = createHash("sha256").update(doc1).digest("hex");
    const hash2 = createHash("sha256").update(doc2).digest("hex");

    v1.prepare("INSERT INTO store_collections (name, path, projected) VALUES ('notes', '', 1)").run();
    v1.prepare("INSERT INTO content (hash, doc, created_at) VALUES (?, ?, ?)").run(hash1, doc1, now);
    v1.prepare("INSERT INTO content (hash, doc, created_at) VALUES (?, ?, ?)").run(hash2, doc2, now);
    v1.prepare("INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active) VALUES ('notes', 'alpha.md', 'Alpha', ?, ?, ?, 1)").run(hash1, now, now);
    v1.prepare("INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active) VALUES ('notes', 'beta.md', 'Beta', ?, ?, ?, 1)").run(hash2, now, now);
    v1.prepare("INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at) VALUES (?, 0, 0, ?, ?, ?, 1, ?)").run(hash1, doc1.length, model, fp, now);
    v1.prepare("INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at) VALUES (?, 0, 0, ?, ?, ?, 1, ?)").run(hash2, doc2.length, model, fp, now);
    v1.prepare("INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)").run(`${hash1}_0`, new Float32Array([1, 0, 0]));
    v1.prepare("INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)").run(`${hash2}_0`, new Float32Array([0, 1, 0]));
    v1.close();

    // 1. Read-only scanner works on the v1 DB without mutating schema or creating backup.
    const v1Scanner = openReadOnlyVectorScanner(dbPath);
    try {
      const roHits = v1Scanner.scanVector({ embedding: [1, 0, 0], model, limit: 5, collections: ["notes"] });
      expect(roHits).toHaveLength(2);
      expect(roHits[0]?.displayPath).toBe("notes/alpha.md");
    } finally {
      v1Scanner.close();
    }
    expect(existsSync(`${dbPath}.pre-v2.bak`)).toBe(false);

    // 2. Opening with createStore migrates v1 -> v2, creates backup, and preserves legacy tables.
    const store = createStore(dbPath);
    try {
      expect(existsSync(`${dbPath}.pre-v2.bak`)).toBe(true);
      expect(getLedgerSchemaVersion(store.db)).toBe(LEDGER_SCHEMA_VERSION);
      expect(hasLedgerTables(store.db)).toBe(true);

      const space = findEmbedSpace(store.db, model, computeEmbeddingSpaceFingerprint(model));
      expect(space).not.toBeNull();
      expect(space!.dimensions).toBe(3);

      const vecTable = spaceVecTableName(space!.id);
      const vecCount = (store.db.prepare(`SELECT COUNT(*) AS n FROM ${vecTable}`).get() as { n: number }).n;
      expect(vecCount).toBe(2);

      // Legacy tables kept intact for one minor.
      expect((store.db.prepare("SELECT COUNT(*) AS n FROM content_vectors").get() as { n: number }).n).toBe(2);
      expect((store.db.prepare("SELECT COUNT(*) AS n FROM vectors_vec").get() as { n: number }).n).toBe(2);
      expect(checkLedgerDrift(store.db).hasDrift).toBe(false);

      // Search uses ledger and returns exact hits.
      const v2Hits = await store.searchVec("alpha", model, 5, "notes", undefined, [1, 0, 0]);
      expect(v2Hits).toHaveLength(2);
      expect(v2Hits[0]?.displayPath).toBe("notes/alpha.md");
      expect(v2Hits[0]?.score).toBeCloseTo(1, 5);

      // getStoredChunkSpans reads guaranteed-complete serving spans from ledger.
      const spans = getStoredChunkSpans(store.db, hash1, { model, doc: doc1 });
      expect(spans).toEqual([{ pos: 0, chunk_len: doc1.length }]);
    } finally {
      store.close();
    }

    // 3. Read-only scanner also works cleanly on the migrated v2 DB!
    const v2Scanner = openReadOnlyVectorScanner(dbPath);
    try {
      const roV2Hits = v2Scanner.scanVector({
        embedding: [0, 1, 0],
        model,
        limit: 5,
        collections: ["notes"],
        allowedPaths: { notes: ["beta.md"] },
      });
      expect(roV2Hits).toHaveLength(1);
      expect(roV2Hits[0]?.displayPath).toBe("notes/beta.md");
    } finally {
      v2Scanner.close();
    }
  });

  test("qmd doctor detects ledger drift when legacy content_vectors is modified out-of-band", async () => {
    const base = await makeTempDir("doctor-drift");
    const dbPath = join(base, "index.sqlite");
    const configDir = join(base, "config");
    const docsDir = join(base, "docs");
    await mkdir(configDir, { recursive: true });
    await mkdir(docsDir, { recursive: true });
    await writeFile(join(docsDir, "hello.md"), "# Hello\n\nLedger mirror test.\n");
    await writeFile(
      join(configDir, "index.yml"),
      `collections:\n  docs:\n    path: ${docsDir}\n    pattern: "**/*.md"\n`,
    );

    const model = "hf:test/doctor-drift-3d.gguf";
    const sdk = await createSdkStore({
      dbPath,
      config: {
        models: { embed: model },
        collections: { docs: { path: docsDir, pattern: "**/*.md" } },
      },
    });

    try {
      const llm = createFakeEmbedLlm({ model, dims: 3 });
      sdk.internal.llm = llm;
      setDefaultLlamaCpp(llm);

      await sdk.update();
      await sdk.embed();
      expect(checkLedgerDrift(sdk.internal.db).hasDrift).toBe(false);

      // Simulate an older 3.4.3 binary inserting directly into content_vectors without touching doc_manifests.
      const now = new Date().toISOString();
      sdk.internal.db.prepare(
        `INSERT INTO content (hash, doc, created_at, byte_length) VALUES ('legacy_only_hash', 'old body', ?, 8)`,
      ).run(now);
      sdk.internal.db.prepare(
        `INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active) VALUES ('docs', 'legacy-only.md', 'Legacy Only', 'legacy_only_hash', ?, ?, 1)`,
      ).run(now, now);
      sdk.internal.db.prepare(
        `INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at) VALUES ('legacy_only_hash', 0, 0, 8, ?, ?, 1, ?)`,
      ).run(model, getEmbeddingFingerprint(model, "regex"), now);

      const space = findEmbedSpace(sdk.internal.db, model, computeEmbeddingSpaceFingerprint(model))!;
      const drift = checkLedgerDrift(sdk.internal.db, { activeSpaceId: space.id });
      expect(drift.hasDrift).toBe(true);
      expect(drift.legacyOnlyHashes).toEqual(["legacy_only_hash"]);
    } finally {
      await sdk.close();
    }

    // Run real `qmd doctor` CLI against the drifted DB and verify warning output.
    const binPath = resolve("bin/qmd");
    const stdout = execFileSync(process.execPath, [binPath, "doctor"], {
      env: {
        ...process.env,
        INDEX_PATH: dbPath,
        QMD_CONFIG_DIR: configDir,
        QMD_DOCTOR_DEVICE_PROBE: "0",
        QMD_EMBED_MODEL: model,
        NO_COLOR: "1",
      },
      encoding: "utf8",
      timeout: 30000,
    });
    expect(stdout).toContain("embedding ledger drift");
    expect(stdout).toContain("1 legacy-only");
  });

  test("retraction + GC and removeCollection leave zero leaked rows across all ledger and cache tables", async () => {
    const base = await makeTempDir("privacy-gc");
    const dbPath = join(base, "index.sqlite");
    const model = "hf:test/privacy-gc-3d.gguf";

    const sdk = await createSdkStore({
      dbPath,
      config: {
        models: { embed: model },
        collections: {
          secrets: { projected: true },
          other: { projected: true },
        },
      },
    });

    try {
      const llm = createFakeEmbedLlm({ model, dims: 3 });
      sdk.internal.llm = llm;
      setDefaultLlamaCpp(llm);

      await sdk.syncProjectedCollection("secrets", [
        { path: "secret-a.md", content: "# Secret A\n\nConfidential payload alpha." },
        { path: "secret-b.md", content: "# Secret B\n\nConfidential payload beta." },
      ], { embed: false });
      await sdk.syncProjectedCollection("other", [
        { path: "keep.md", content: "# Keep\n\nPublic surviving document." },
      ], { embed: false });

      const embedded = await sdk.embed();
      expect(embedded.complete).toBe(true);
      expect(embedded.docsEmbedded).toBe(3);

      const db = sdk.internal.db;
      const space = findEmbedSpace(db, model, computeEmbeddingSpaceFingerprint(model))!;
      const vecTable = spaceVecTableName(space.id);

      // Legacy mirror check: content_vectors and vectors_vec match ledger with zero drift.
      expect((db.prepare("SELECT COUNT(*) AS n FROM content_vectors").get() as { n: number }).n).toBe(3);
      expect((db.prepare("SELECT COUNT(*) AS n FROM vectors_vec").get() as { n: number }).n).toBe(3);
      expect(checkLedgerDrift(db).hasDrift).toBe(false);

      // Retract secret-a.md + cleanupOrphanedVectors -> 0 rows for secret-a everywhere!
      const secretAHash = (db.prepare("SELECT hash FROM documents WHERE collection = 'secrets' AND path = 'secret-a.md'").get() as { hash: string }).hash;
      await sdk.retractDocument("secrets", "secret-a.md");
      sdk.internal.cleanupOrphanedVectors();

      expect((db.prepare("SELECT COUNT(*) AS n FROM doc_manifests WHERE doc_hash = ?").get(secretAHash) as { n: number }).n).toBe(0);
      expect((db.prepare("SELECT COUNT(*) AS n FROM content_vectors WHERE hash = ?").get(secretAHash) as { n: number }).n).toBe(0);
      expect((db.prepare("SELECT COUNT(*) AS n FROM document_embedding_inputs WHERE document_hash = ?").get(secretAHash) as { n: number }).n).toBe(0);
      expect((db.prepare("SELECT COUNT(*) AS n FROM doc_manifests").get() as { n: number }).n).toBe(2);
      expect((db.prepare("SELECT COUNT(*) AS n FROM manifest_chunks").get() as { n: number }).n).toBe(2);
      expect((db.prepare("SELECT COUNT(*) AS n FROM chunk_vectors").get() as { n: number }).n).toBe(2);
      expect((db.prepare(`SELECT COUNT(*) AS n FROM ${vecTable}`).get() as { n: number }).n).toBe(2);
      expect((db.prepare("SELECT COUNT(*) AS n FROM embedding_inputs").get() as { n: number }).n).toBe(2);

      // Remove entire `secrets` collection -> secret-b also purged from ledger, legacy mirror & cache!
      await sdk.removeCollection("secrets");
      expect((db.prepare("SELECT COUNT(*) AS n FROM doc_manifests").get() as { n: number }).n).toBe(1);
      expect((db.prepare("SELECT COUNT(*) AS n FROM chunk_vectors").get() as { n: number }).n).toBe(1);
      expect((db.prepare(`SELECT COUNT(*) AS n FROM ${vecTable}`).get() as { n: number }).n).toBe(1);
      expect((db.prepare("SELECT COUNT(*) AS n FROM embedding_inputs").get() as { n: number }).n).toBe(1);
      expect((db.prepare("SELECT COUNT(*) AS n FROM content_vectors").get() as { n: number }).n).toBe(1);
      expect((db.prepare("SELECT COUNT(*) AS n FROM vectors_vec").get() as { n: number }).n).toBe(1);
      expect(checkLedgerDrift(db, { activeSpaceId: space.id }).hasDrift).toBe(false);

      // Retract final doc + cleanupOrphanedVectors -> 0 rows across all vector/ledger/cache tables!
      await sdk.retractDocument("other", "keep.md");
      sdk.internal.cleanupOrphanedVectors();
      expect((db.prepare("SELECT COUNT(*) AS n FROM doc_manifests").get() as { n: number }).n).toBe(0);
      expect((db.prepare("SELECT COUNT(*) AS n FROM manifest_chunks").get() as { n: number }).n).toBe(0);
      expect((db.prepare("SELECT COUNT(*) AS n FROM chunk_vectors").get() as { n: number }).n).toBe(0);
      expect((db.prepare(`SELECT COUNT(*) AS n FROM ${vecTable}`).get() as { n: number }).n).toBe(0);
      expect((db.prepare("SELECT COUNT(*) AS n FROM embedding_inputs").get() as { n: number }).n).toBe(0);
      expect((db.prepare("SELECT COUNT(*) AS n FROM content_vectors").get() as { n: number }).n).toBe(0);
      expect((db.prepare("SELECT COUNT(*) AS n FROM vectors_vec").get() as { n: number }).n).toBe(0);
    } finally {
      await sdk.close();
    }
  });

  test("force: true dimension change (3d -> 4d on same model URI) is non-destructive on failure and upgrades on success", async () => {
    const base = await makeTempDir("force-dims");
    const dbPath = join(base, "index.sqlite");
    const model = "hf:test/dim-upgrade.gguf";

    const sdk = await createSdkStore({
      dbPath,
      config: {
        models: { embed: model },
        collections: { docs: { projected: true } },
      },
    });

    try {
      const llm3d = createFakeEmbedLlm({ model, dims: 3, embedText: () => [1, 0, 0] });
      sdk.internal.llm = llm3d;
      setDefaultLlamaCpp(llm3d);

      await sdk.syncProjectedCollection("docs", [
        { path: "note.md", content: "# Note\n\nDimension upgrade test content." },
      ], { embed: false });
      const r1 = await sdk.embed();
      expect(r1.complete).toBe(true);

      const db = sdk.internal.db;
      const spaceBefore = findEmbedSpace(db, model, computeEmbeddingSpaceFingerprint(model))!;
      expect(spaceBefore.dimensions).toBe(3);

      // Failing 4d force run (probe succeeds at 4d, doc embed rejects) MUST preserve 3d space + vectors!
      const failingLlm4d = createFakeEmbedLlm({
        model,
        dims: 4,
        failWhen: (text) => text.includes("Dimension upgrade"),
      });
      sdk.internal.llm = failingLlm4d;
      setDefaultLlamaCpp(failingLlm4d);

      const failedForce = await sdk.embed({ force: true });
      expect(failedForce.complete).toBe(false);
      expect(findEmbedSpace(db, model, computeEmbeddingSpaceFingerprint(model))?.dimensions).toBe(3);
      const still3d = await sdk.internal.searchVec("note", model, 5, "docs", undefined, [1, 0, 0]);
      expect(still3d).toHaveLength(1);

      // Succeeding 4d force run rebuilds space + vec_s<id> + vectors_vec at 4d!
      const workingLlm4d = createFakeEmbedLlm({ model, dims: 4, embedText: () => [0, 0, 0, 1] });
      sdk.internal.llm = workingLlm4d;
      setDefaultLlamaCpp(workingLlm4d);

      const okForce = await generateEmbeddings(sdk.internal, { force: true });
      expect(okForce.complete).toBe(true);
      expect(findEmbedSpace(db, model, computeEmbeddingSpaceFingerprint(model))?.dimensions).toBe(4);
      const hits4d = await sdk.internal.searchVec("note", model, 5, "docs", undefined, [0, 0, 0, 1]);
      expect(hits4d).toHaveLength(1);
      expect(hits4d[0]?.displayPath).toBe("docs/note.md");

      // clearAllEmbeddings cleans ledger + legacy tables cleanly.
      clearAllEmbeddings(db);
      expect(findEmbedSpace(db, model, computeEmbeddingSpaceFingerprint(model))).toBeNull();
      expect((db.prepare("SELECT COUNT(*) AS n FROM doc_manifests").get() as { n: number }).n).toBe(0);
    } finally {
      await sdk.close();
    }
  });

  test("Fable #2: partial multi-chunk doc persists succeeded chunks in embedding_inputs and reuses them on retry", async () => {
    const base = await makeTempDir("partial-chunk-cache");
    const dbPath = join(base, "index.sqlite");
    const model = "hf:test/partial-cache-3d.gguf";

    const sdk = await createSdkStore({
      dbPath,
      config: {
        models: { embed: model },
        collections: { docs: { projected: true } },
      },
    });

    try {
      // Build a multi-chunk document (~12k chars -> 3+ chunks at 900 tokens / ~3600 chars).
      const part1 = `# Long Doc\n\n${"Alpha section content for chunk zero. ".repeat(140)}\n\n`;
      const part2 = `## Middle\n\n${"Beta section content for middle chunk. ".repeat(140)}\n\n`;
      const part3 = `## Tail\n\nFINAL_POISON_SENTINEL ${"Gamma section content for final chunk. ".repeat(80)}\n`;
      const body = part1 + part2 + part3;

      let failTail = true;
      const inferredTexts: string[] = [];
      const llm = createFakeEmbedLlm({
        model,
        dims: 3,
        failWhen: (text) => failTail && text.includes("FINAL_POISON_SENTINEL"),
        onEmbedText: (text) => {
          if (!text.includes("dimension probe")) inferredTexts.push(text);
        },
      });
      sdk.internal.llm = llm;
      setDefaultLlamaCpp(llm);

      await sdk.syncProjectedCollection("docs", [{ path: "long.md", content: body }], { embed: false });

      // Run 1: final chunk fails -> zero partial rows in doc_manifests (complete) or content_vectors,
      // but earlier chunks ARE persisted in embedding_inputs!
      const run1 = await sdk.embed({ chunkStrategy: "regex" });
      expect(run1.complete).toBe(false);
      expect(run1.docsFailed).toBe(1);
      expect(run1.chunksEmbedded).toBe(0);

      const db = sdk.internal.db;
      expect((db.prepare("SELECT COUNT(*) AS n FROM content_vectors").get() as { n: number }).n).toBe(0);
      expect((db.prepare("SELECT COUNT(*) AS n FROM doc_manifests WHERE serving = 1").get() as { n: number }).n).toBe(0);
      const cachedCount = (db.prepare("SELECT COUNT(*) AS n FROM embedding_inputs").get() as { n: number }).n;
      expect(cachedCount).toBeGreaterThanOrEqual(2);

      // Run 2: resolve final chunk failure -> earlier chunks hit cache (chunksReused >= 2)
      // and ONLY the failed final chunk is re-inferred!
      inferredTexts.length = 0;
      failTail = false;
      const run2 = await sdk.embed({ chunkStrategy: "regex" });
      expect(run2.complete).toBe(true);
      expect(run2.docsEmbedded).toBe(1);
      expect(run2.chunksReused).toBeGreaterThanOrEqual(2);
      expect(inferredTexts.length).toBe(1);
      expect(inferredTexts[0]).toContain("FINAL_POISON_SENTINEL");
    } finally {
      await sdk.close();
    }
  });

  test("Astra #2: 2-doc 3d -> 4d forced migration preserves doc 2's 3d serving manifest when doc 2 fails on 4d", async () => {
    const base = await makeTempDir("force-dim-partial");
    const dbPath = join(base, "index.sqlite");
    const model = "hf:test/dim-partial-migrate.gguf";
    const spaceFp = computeEmbeddingSpaceFingerprint(model);

    const sdk = await createSdkStore({
      dbPath,
      config: {
        models: { embed: model },
        collections: { docs: { projected: true } },
      },
    });

    try {
      const llm3d = createFakeEmbedLlm({
        model,
        dims: 3,
        embedText: (text) => (text.includes("DOC_ONE") ? [1, 0, 0] : [0, 1, 0]),
      });
      sdk.internal.llm = llm3d;
      setDefaultLlamaCpp(llm3d);

      await sdk.syncProjectedCollection("docs", [
        { path: "doc1.md", content: "# Doc 1\n\nDOC_ONE body." },
        { path: "doc2.md", content: "# Doc 2\n\nDOC_TWO body." },
      ], { embed: false });
      expect((await sdk.embed()).complete).toBe(true);

      const db = sdk.internal.db;
      const space3d = findEmbedSpace(db, model, spaceFp, 3)!;
      expect(space3d).not.toBeNull();

      // Forced 3d -> 4d run where doc2 fails: doc1 commits into new 4d space,
      // while doc2 KEEPS its live 3d serving manifest in space3d!
      let failDoc2 = true;
      const llm4d = createFakeEmbedLlm({
        model,
        dims: 4,
        embedText: (text) => (text.includes("DOC_ONE") ? [1, 0, 0, 0] : [0, 1, 0, 0]),
        failWhen: (text) => failDoc2 && text.includes("DOC_TWO"),
      });
      sdk.internal.llm = llm4d;
      setDefaultLlamaCpp(llm4d);

      const partialForce = await sdk.embed({ force: true });
      expect(partialForce.complete).toBe(false);
      expect(partialForce.docsEmbedded).toBe(1);
      expect(partialForce.docsFailed).toBe(1);

      const space4d = findEmbedSpace(db, model, spaceFp, 4);
      expect(space4d).not.toBeNull();
      expect(findEmbedSpace(db, model, spaceFp, 3)).not.toBeNull();

      // doc2's prior 3d serving manifest is still intact & searchable with 3d query!
      const doc2Hash = (db.prepare("SELECT hash FROM documents WHERE path = 'doc2.md'").get() as { hash: string }).hash;
      const doc2Serving3d = db.prepare(`
        SELECT serving, state FROM doc_manifests WHERE doc_hash = ? AND space_id = ?
      `).get<{ serving: number; state: string }>(doc2Hash, space3d.id);
      expect(doc2Serving3d).toEqual({ serving: 1, state: "complete" });
      const hits3d = await sdk.internal.searchVec("doc2", model, 5, "docs", undefined, [0, 1, 0]);
      expect(hits3d.map(h => h.displayPath)).toContain("docs/doc2.md");

      // doc1 is searchable in the new 4d space!
      const hits4dPartial = await sdk.internal.searchVec("doc1", model, 5, "docs", undefined, [1, 0, 0, 0]);
      expect(hits4dPartial.map(h => h.displayPath)).toEqual(["docs/doc1.md"]);

      // Resolving doc2 and running embed() finishes 4d migration and prunes old 3d space!
      failDoc2 = false;
      const finish4d = await sdk.embed();
      expect(finish4d.complete).toBe(true);
      expect(finish4d.docsEmbedded).toBe(1);

      expect(findEmbedSpace(db, model, spaceFp, 3)).toBeNull();
      expect(findEmbedSpace(db, model, spaceFp, 4)?.id).toBe(space4d!.id);
      expect(checkLedgerDrift(db, { activeSpaceId: space4d!.id }).hasDrift).toBe(false);

      const hits4dFull = await sdk.internal.searchVec("doc2", model, 5, "docs", undefined, [0, 1, 0, 0]);
      expect(hits4dFull[0]?.displayPath).toBe("docs/doc2.md");
    } finally {
      await sdk.close();
    }
  });

  test("Astra #5: v1 DB with 1-of-2 partial doc migrates to v2 without leaking partial doc into searchVec", async () => {
    const base = await makeTempDir("partial-v1-no-leak");
    const dbPath = join(base, "partial-v1.sqlite");
    const model = "hf:test/partial-v1-3d.gguf";
    const fp = getEmbeddingFingerprint(model, "regex");
    const now = "2026-12-20T00:00:00.000Z";

    const v1 = openDatabase(dbPath);
    loadSqliteVec(v1);
    v1.exec("PRAGMA foreign_keys = ON");
    v1.exec("PRAGMA user_version = 1");
    v1.exec(`
      CREATE TABLE content (hash TEXT PRIMARY KEY, doc TEXT NOT NULL, created_at TEXT NOT NULL);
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
      );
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
      );
      CREATE TABLE store_collections (
        name TEXT PRIMARY KEY,
        path TEXT NOT NULL,
        pattern TEXT NOT NULL DEFAULT '**/*.md',
        ignore_patterns TEXT,
        include_by_default INTEGER DEFAULT 1,
        update_command TEXT,
        context TEXT,
        projected INTEGER NOT NULL DEFAULT 0
      );
      CREATE TABLE store_config (key TEXT PRIMARY KEY, value TEXT);
      CREATE VIRTUAL TABLE vectors_vec USING vec0(hash_seq TEXT PRIMARY KEY, embedding float[3] distance_metric=cosine);
    `);

    const doc = "# Partial\n\nChunk zero present, chunk one missing.";
    const hash = createHash("sha256").update(doc).digest("hex");
    v1.prepare("INSERT INTO store_collections (name, path, projected) VALUES ('notes', '', 1)").run();
    v1.prepare("INSERT INTO content (hash, doc, created_at) VALUES (?, ?, ?)").run(hash, doc, now);
    v1.prepare("INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active) VALUES ('notes', 'partial.md', 'Partial', ?, ?, ?, 1)").run(hash, now, now);
    // 1-of-2 partial chunk: seq=0 with total_chunks=2 (missing seq=1).
    v1.prepare("INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at) VALUES (?, 0, 0, 20, ?, ?, 2, ?)").run(hash, model, fp, now);
    v1.prepare("INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)").run(`${hash}_0`, new Float32Array([1, 0, 0]));
    v1.close();

    const store = createStore(dbPath);
    try {
      expect(getLedgerSchemaVersion(store.db)).toBe(LEDGER_SCHEMA_VERSION);
      expect((store.db.prepare("SELECT COUNT(*) AS n FROM doc_manifests").get() as { n: number }).n).toBe(0);
      // Must NOT fall back to raw vectors_vec and leak the rejected partial doc!
      const hits = await store.searchVec("partial", model, 5, "notes", undefined, [1, 0, 0]);
      expect(hits).toEqual([]);
    } finally {
      store.close();
    }
  });

  test("Astra #6: .pre-v2.bak is purged on cleanupOrphanedVectors and removeCollection", async () => {
    const base = await makeTempDir("bak-purge");
    const dbPath = join(base, "migrated-purge.sqlite");
    const model = "hf:test/bak-purge-3d.gguf";
    const fp = getEmbeddingFingerprint(model, "regex");
    const now = "2026-12-20T00:00:00.000Z";

    const v1 = openDatabase(dbPath);
    loadSqliteVec(v1);
    v1.exec("PRAGMA foreign_keys = ON");
    v1.exec("PRAGMA user_version = 1");
    v1.exec(`
      CREATE TABLE content (hash TEXT PRIMARY KEY, doc TEXT NOT NULL, created_at TEXT NOT NULL);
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
      );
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
      );
      CREATE TABLE store_collections (
        name TEXT PRIMARY KEY,
        path TEXT NOT NULL,
        pattern TEXT NOT NULL DEFAULT '**/*.md',
        ignore_patterns TEXT,
        include_by_default INTEGER DEFAULT 1,
        update_command TEXT,
        context TEXT,
        projected INTEGER NOT NULL DEFAULT 0
      );
      CREATE TABLE store_config (key TEXT PRIMARY KEY, value TEXT);
      CREATE VIRTUAL TABLE vectors_vec USING vec0(hash_seq TEXT PRIMARY KEY, embedding float[3] distance_metric=cosine);
    `);
    const doc = "# Secret\n\nRetracted transcript content.";
    const hash = createHash("sha256").update(doc).digest("hex");
    v1.prepare("INSERT INTO store_collections (name, path, projected) VALUES ('secrets', '', 1)").run();
    v1.prepare("INSERT INTO content (hash, doc, created_at) VALUES (?, ?, ?)").run(hash, doc, now);
    v1.prepare("INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active) VALUES ('secrets', 'secret.md', 'Secret', ?, ?, ?, 1)").run(hash, now, now);
    v1.prepare("INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at) VALUES (?, 0, 0, ?, ?, ?, 1, ?)").run(hash, doc.length, model, fp, now);
    v1.prepare("INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)").run(`${hash}_0`, new Float32Array([1, 0, 0]));
    v1.close();

    const bakPath = `${dbPath}.pre-v2.bak`;
    const sdk = await createSdkStore({
      dbPath,
      config: { models: { embed: model }, collections: { secrets: { projected: true } } },
    });
    try {
      expect(existsSync(bakPath)).toBe(true);
      await sdk.retractDocument("secrets", "secret.md");
      sdk.internal.cleanupOrphanedVectors();
      expect(existsSync(bakPath)).toBe(false);
    } finally {
      await sdk.close();
    }
  });

  test("Astra #9: A -> B -> A model switch reconciles legacy content_vectors back to model A with zero drift", async () => {
    const base = await makeTempDir("aba-switch");
    const dbPath = join(base, "aba.sqlite");
    const modelA = "hf:test/model-a-3d.gguf";
    const modelB = "hf:test/model-b-3d.gguf";

    const sdk = await createSdkStore({
      dbPath,
      config: {
        models: { embed: modelA },
        collections: { docs: { projected: true } },
      },
    });

    try {
      await sdk.syncProjectedCollection("docs", [
        { path: "one.md", content: "# One\n\nFirst document for A-B-A switch." },
        { path: "two.md", content: "# Two\n\nSecond document for A-B-A switch." },
      ], { embed: false });

      // Step 1: Embed under Model A.
      const llmA = createFakeEmbedLlm({ model: modelA, dims: 3, embedText: () => [1, 0, 0] });
      sdk.internal.llm = llmA;
      setDefaultLlamaCpp(llmA);
      expect((await sdk.embed({ model: modelA })).complete).toBe(true);

      const db = sdk.internal.db;
      const spaceA = findEmbedSpace(db, modelA, computeEmbeddingSpaceFingerprint(modelA))!;
      expect(checkLedgerDrift(db, { activeSpaceId: spaceA.id }).hasDrift).toBe(false);

      // Step 2: Switch to Model B -> content_vectors now holds Model B rows.
      const llmB = createFakeEmbedLlm({ model: modelB, dims: 3, embedText: () => [0, 1, 0] });
      sdk.internal.llm = llmB;
      setDefaultLlamaCpp(llmB);
      expect((await sdk.embed({ model: modelB })).complete).toBe(true);

      const legacyModelsAfterB = db.prepare("SELECT DISTINCT model FROM content_vectors").all<{ model: string }>();
      expect(legacyModelsAfterB).toEqual([{ model: modelB }]);

      // Step 3: Switch back to Model A (0 pending docs in spaceA!) -> legacy mirror reconciles to Model A!
      sdk.internal.llm = llmA;
      setDefaultLlamaCpp(llmA);
      const backToA = await sdk.embed({ model: modelA });
      expect(backToA.complete).toBe(true);
      expect(backToA.docsProcessed).toBe(0);

      const legacyModelsAfterA = db.prepare("SELECT DISTINCT model FROM content_vectors").all<{ model: string }>();
      expect(legacyModelsAfterA).toEqual([{ model: modelA }]);
      expect(checkLedgerDrift(db, { activeSpaceId: spaceA.id }).hasDrift).toBe(false);
    } finally {
      await sdk.close();
    }
  });

  test("Astra #3 & #11: commit failure honors retry budget and isolates cache-hit sibling documents", async () => {
    const base = await makeTempDir("commit-isolation");
    const dbPath = join(base, "isolation.sqlite");
    const model = "hf:test/commit-isolation-3d.gguf";

    const sdk = await createSdkStore({
      dbPath,
      config: {
        models: { embed: model },
        collections: { docs: { projected: true } },
      },
    });

    try {
      const llm = createFakeEmbedLlm({ model, dims: 3 });
      sdk.internal.llm = llm;
      setDefaultLlamaCpp(llm);

      await sdk.syncProjectedCollection("docs", [
        { path: "a-bad.md", content: "# Bad\n\nTrigger will reject manifest publish for this hash." },
        { path: "b-good.md", content: "# Good\n\nHealthy sibling document." },
      ], { embed: false });

      // Seed embedding_inputs cache first under `regex`, then switch to `auto` (cache hit!)
      // with a trigger blocking `serving = 1` commits for `a-bad.md` only.
      expect((await sdk.embed({ chunkStrategy: "regex" })).complete).toBe(true);

      const db = sdk.internal.db;
      const badHash = (db.prepare("SELECT hash FROM documents WHERE path = 'a-bad.md'").get() as { hash: string }).hash;
      db.exec(`
        CREATE TRIGGER block_bad_serving
        BEFORE INSERT ON doc_manifests
        WHEN NEW.doc_hash = '${badHash}' AND NEW.serving = 1
        BEGIN
          SELECT RAISE(ABORT, 'injected manifest commit failure');
        END
      `);

      const res = await sdk.embed({ chunkStrategy: "auto" });
      expect(res.complete).toBe(false);
      expect(res.docsEmbedded).toBe(1);
      expect(res.docsFailed).toBe(1);
      expect(res.failures?.some(f => f.hash === badHash && f.stage === "validate")).toBe(true);

      // Healthy sibling committed to `auto` despite bad sibling's cache-hit write failure!
      const goodHash = (db.prepare("SELECT hash FROM documents WHERE path = 'b-good.md'").get() as { hash: string }).hash;
      const goodFp = db.prepare(`
        SELECT chunker_fp FROM doc_manifests WHERE doc_hash = ? AND serving = 1
      `).get<{ chunker_fp: string }>(goodHash);
      expect(goodFp?.chunker_fp).toBe(getEmbeddingFingerprint(model, "auto"));

      // And bad doc kept its prior `regex` serving manifest untouched!
      const badFp = db.prepare(`
        SELECT chunker_fp FROM doc_manifests WHERE doc_hash = ? AND serving = 1
      `).get<{ chunker_fp: string }>(badHash);
      expect(badFp?.chunker_fp).toBe(getEmbeddingFingerprint(model, "regex"));
    } finally {
      await sdk.close();
    }
  });

  test("Astra #5: all-rejected count-complete truncated v1 DB blocks fallback and repairs via non-force embed", async () => {
    const base = await makeTempDir("astra5-truncated-v1");
    const dbPath = join(base, "truncated-v1.sqlite");
    const model = "hf:test/trunc-3d.gguf";
    const fp = getEmbeddingFingerprint(model, "regex");
    const now = "2026-06-01T00:00:00.000Z";

    const v1 = openDatabase(dbPath);
    loadSqliteVec(v1);

    v1.exec(`
      PRAGMA user_version = 0;
      CREATE TABLE content (hash TEXT PRIMARY KEY, doc TEXT NOT NULL, created_at TEXT NOT NULL);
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
      );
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
      );
      CREATE TABLE store_collections (
        name TEXT PRIMARY KEY,
        path TEXT NOT NULL,
        pattern TEXT NOT NULL DEFAULT '**/*.md',
        ignore_patterns TEXT,
        include_by_default INTEGER DEFAULT 1,
        update_command TEXT,
        context TEXT,
        projected INTEGER NOT NULL DEFAULT 0
      );
      CREATE TABLE store_config (key TEXT PRIMARY KEY, value TEXT);
      CREATE VIRTUAL TABLE vectors_vec USING vec0(hash_seq TEXT PRIMARY KEY, embedding float[3] distance_metric=cosine);
    `);

    // Count-complete (total_chunks = 1, seq = 0) but truncated non-semantic coverage (chunk_len = 5 on 10-char doc).
    const doc = "0123456789";
    const hash = createHash("sha256").update(doc).digest("hex");
    v1.prepare("INSERT INTO store_collections (name, path, projected) VALUES ('notes', '', 1)").run();
    v1.prepare("INSERT INTO content (hash, doc, created_at) VALUES (?, ?, ?)").run(hash, doc, now);
    v1.prepare("INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active) VALUES ('notes', 'trunc.md', 'Trunc', ?, ?, ?, 1)").run(hash, now, now);
    v1.prepare("INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at) VALUES (?, 0, 0, 5, ?, ?, 1, ?)").run(hash, model, fp, now);
    v1.prepare("INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)").run(`${hash}_0`, new Float32Array([1, 0, 0]));
    v1.close();

    const bakPath = `${dbPath}.pre-v2.bak`;
    const sdk = await createSdkStore({
      dbPath,
      config: { models: { embed: model }, collections: { notes: { projected: true } } },
    });
    try {
      const db = sdk.internal.db;
      expect(getLedgerSchemaVersion(db)).toBe(LEDGER_SCHEMA_VERSION);
      expect((db.prepare("SELECT COUNT(*) AS n FROM doc_manifests").get() as { n: number }).n).toBe(0);

      // Must NOT fall back to legacy vectors_vec even though doc_manifests is empty and total_chunks=1.
      expect(hasVectorIndex(db)).toBe(false);
      // And pending selection MUST report the rejected document as needing embedding!
      expect(getHashesNeedingEmbedding(db, undefined, model, "regex")).toBe(1);

      const llm = createFakeEmbedLlm({ model, dims: 3, embedText: () => [1, 0, 0] });
      sdk.internal.llm = llm;
      setDefaultLlamaCpp(llm);
      expect(await sdk.searchVector("0123456789", { limit: 5 })).toEqual([]);

      // No-op cleanupOrphanedContent must preserve .pre-v2.bak until something is actually purged.
      expect(existsSync(bakPath)).toBe(true);
      expect(sdk.internal.cleanupOrphanedContent()).toBe(0);
      expect(existsSync(bakPath)).toBe(true);

      // Ordinary non-force embed repairs the index cleanly and restores vector search!
      const embedRes = await sdk.embed({ model, chunkStrategy: "regex" });
      expect(embedRes.complete).toBe(true);
      expect(embedRes.docsEmbedded).toBe(1);
      expect(getHashesNeedingEmbedding(db, undefined, model, "regex")).toBe(0);
      expect(hasVectorIndex(db)).toBe(true);
      const repairedHits = await sdk.searchVector("0123456789", { limit: 5 });
      expect(repairedHits.length).toBe(1);
      expect(repairedHits[0]?.displayPath).toBe("notes/trunc.md");
    } finally {
      await sdk.close();
    }
  });

  test("Astra R3 #2: same-dimension force rebuild preserves doc 2 serving manifest when doc 1 succeeds and doc 2 fails", async () => {
    const base = await makeTempDir("astra-r3-same-dim-force");
    const dbPath = join(base, "same-dim-force.sqlite");
    const model = "hf:test/same-dim-3d.gguf";

    const sdk = await createSdkStore({
      dbPath,
      config: { models: { embed: model }, collections: { docs: { projected: true } } },
    });
    try {
      await sdk.syncProjectedCollection("docs", [
        { path: "a-good.md", content: "# Doc A\n\nAlpha content stays healthy." },
        { path: "b-fail.md", content: "# Doc B\n\nBeta content fails during forced rebuild." },
      ], { embed: false });

      // Generation 1: both documents embedded under `regex` at [1, 0, 0] and [0, 1, 0].
      const gen1Llm = createFakeEmbedLlm({
        model,
        dims: 3,
        embedText: (text) => text.includes("Alpha") ? [1, 0, 0] : [0, 1, 0],
      });
      sdk.internal.llm = gen1Llm;
      setDefaultLlamaCpp(gen1Llm);
      expect((await sdk.embed({ model, chunkStrategy: "regex" })).complete).toBe(true);

      // Generation 2 (same 3d dimensions, force: true): Doc A succeeds with updated vector [0, 0, 1],
      // while Doc B fails inference. Doc B must keep its Generation 1 serving manifest intact!
      const gen2Llm = createFakeEmbedLlm({
        model,
        dims: 3,
        embedText: (text) => {
          if (text.includes("Beta")) {
            throw new EmbedError("input_rejected", "injected gen2 failure for Doc B");
          }
          return [0, 0, 1];
        },
      });
      sdk.internal.llm = gen2Llm;
      setDefaultLlamaCpp(gen2Llm);

      const forceRes = await sdk.embed({ model, chunkStrategy: "auto", force: true });
      expect(forceRes.complete).toBe(false);
      expect(forceRes.docsEmbedded).toBe(1);
      expect(forceRes.docsFailed).toBe(1);

      // Doc A serves its new generation ([0, 0, 1], auto); Doc B still serves generation 1 ([0, 1, 0], regex)!
      const db = sdk.internal.db;
      const hashA = (db.prepare("SELECT hash FROM documents WHERE path = 'a-good.md'").get() as { hash: string }).hash;
      const hashB = (db.prepare("SELECT hash FROM documents WHERE path = 'b-fail.md'").get() as { hash: string }).hash;
      const fpA = db.prepare("SELECT chunker_fp FROM doc_manifests WHERE doc_hash = ? AND serving = 1").get<{ chunker_fp: string }>(hashA);
      const fpB = db.prepare("SELECT chunker_fp FROM doc_manifests WHERE doc_hash = ? AND serving = 1").get<{ chunker_fp: string }>(hashB);
      expect(fpA?.chunker_fp).toBe(getEmbeddingFingerprint(model, "auto"));
      expect(fpB?.chunker_fp).toBe(getEmbeddingFingerprint(model, "regex"));

      // Both documents remain searchable in vector search (zero dark window)!
      const queryLlm = createFakeEmbedLlm({
        model,
        dims: 3,
        embedText: (text) => text.includes("query-beta") ? [0, 1, 0] : [0, 0, 1],
      });
      sdk.internal.llm = queryLlm;
      setDefaultLlamaCpp(queryLlm);
      const betaHits = await sdk.searchVector("query-beta", { limit: 5 });
      expect(betaHits[0]?.displayPath).toBe("docs/b-fail.md");
      const alphaHits = await sdk.searchVector("query-alpha", { limit: 5 });
      expect(alphaHits[0]?.displayPath).toBe("docs/a-good.md");
    } finally {
      await sdk.close();
    }
  });

  test("Astra R3 #3: syncProjectedCollection rollback after cleanup preserves .pre-v2.bak", async () => {
    const base = await makeTempDir("astra-r3-sync-rollback");
    const dbPath = join(base, "sync-rollback.sqlite");
    const model = "hf:test/rollback-3d.gguf";
    const fp = getEmbeddingFingerprint(model, "regex");
    const now = "2026-06-01T00:00:00.000Z";

    const v1 = openDatabase(dbPath);
    loadSqliteVec(v1);
    v1.exec(`
      PRAGMA user_version = 0;
      CREATE TABLE content (hash TEXT PRIMARY KEY, doc TEXT NOT NULL, created_at TEXT NOT NULL);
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
      );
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
      );
      CREATE TABLE store_collections (
        name TEXT PRIMARY KEY,
        path TEXT NOT NULL,
        pattern TEXT NOT NULL DEFAULT '**/*.md',
        ignore_patterns TEXT,
        include_by_default INTEGER DEFAULT 1,
        update_command TEXT,
        context TEXT,
        projected INTEGER NOT NULL DEFAULT 0
      );
      CREATE TABLE store_config (key TEXT PRIMARY KEY, value TEXT);
      CREATE VIRTUAL TABLE vectors_vec USING vec0(hash_seq TEXT PRIMARY KEY, embedding float[3] distance_metric=cosine);
    `);
    const doc = "# Live\n\nRetracted during failing projected sync.";
    const hash = createHash("sha256").update(doc).digest("hex");
    v1.prepare("INSERT INTO store_collections (name, path, projected) VALUES ('notes', '', 1)").run();
    v1.prepare("INSERT INTO content (hash, doc, created_at) VALUES (?, ?, ?)").run(hash, doc, now);
    v1.prepare("INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active) VALUES ('notes', 'live.md', 'Live', ?, ?, ?, 1)").run(hash, now, now);
    v1.prepare("INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at) VALUES (?, 0, 0, ?, ?, ?, 1, ?)").run(hash, doc.length, model, fp, now);
    v1.prepare("INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)").run(`${hash}_0`, new Float32Array([1, 0, 0]));
    v1.close();

    const bakPath = `${dbPath}.pre-v2.bak`;
    const sdk = await createSdkStore({
      dbPath,
      config: { models: { embed: model }, collections: { notes: { projected: true } } },
    });
    try {
      expect(existsSync(bakPath)).toBe(true);
      // Force rollback AFTER cleanup inside syncProjectedCollection by failing the final
      // collection_generations update at the end of the transaction.
      sdk.internal.db.exec(`
        CREATE TRIGGER fail_generation_bump
        BEFORE INSERT ON collection_generations
        BEGIN
          SELECT RAISE(ABORT, 'injected post-cleanup rollback');
        END
      `);
      sdk.internal.db.exec(`
        CREATE TRIGGER fail_generation_update
        BEFORE UPDATE ON collection_generations
        BEGIN
          SELECT RAISE(ABORT, 'injected post-cleanup rollback');
        END
      `);

      await expect(
        sdk.syncProjectedCollection("notes", [], { embed: false, cleanup: true }),
      ).rejects.toThrow("injected post-cleanup rollback");

      // Because the transaction rolled back, the backup must still exist on disk!
      expect(existsSync(bakPath)).toBe(true);
    } finally {
      await sdk.close();
    }
  });

  test("Astra R4 #1 & Fable N1: shared-chunk same-strategy force rebuild never mutates failed sibling vectors and keeps sibling pending", async () => {
    const base = await makeTempDir("astra-r4-shared-chunk-cow");
    const dbPath = join(base, "shared-chunk-cow.sqlite");
    const model = "hf:test/shared-cow-3d.gguf";

    const sdk = await createSdkStore({
      dbPath,
      config: { models: { embed: model }, collections: { docs: { projected: true } } },
    });
    try {
      // Two multi-chunk documents sharing an identical title + opening chunk (>3600 chars)
      // followed by distinct second chunks.
      const sharedPrefix = `# Shared Guide\n\n${"Shared canonical prefix paragraph for deduplication.\n".repeat(85)}\n\n## Tail\n\n`;
      const docA = `${sharedPrefix}${"Alpha private suffix content.\n".repeat(40)}`;
      const docB = `${sharedPrefix}${"Beta private suffix content.\n".repeat(40)}`;

      await sdk.syncProjectedCollection("docs", [
        { path: "a-first.md", content: docA },
        { path: "b-second.md", content: docB },
      ], { embed: false });

      // Generation 1: every chunk embeds to [1, 0, 0].
      const gen1Llm = createFakeEmbedLlm({ model, dims: 3, embedText: () => [1, 0, 0] });
      sdk.internal.llm = gen1Llm;
      setDefaultLlamaCpp(gen1Llm);
      expect((await sdk.embed({ model, chunkStrategy: "regex" })).complete).toBe(true);

      const db = sdk.internal.db;
      const hashA = (db.prepare("SELECT hash FROM documents WHERE path = 'a-first.md'").get() as { hash: string }).hash;
      const hashB = (db.prepare("SELECT hash FROM documents WHERE path = 'b-second.md'").get() as { hash: string }).hash;

      // Confirm doc A and doc B genuinely share chunk 0's vector_id in gen 1.
      const readDocVectors = (docHash: string): number[][] => {
        const rows = db.prepare(`
          SELECT cv.embedding
          FROM doc_manifests m
          JOIN manifest_chunks mc ON mc.manifest_id = m.id
          JOIN chunk_vectors cv ON cv.id = mc.vector_id
          WHERE m.doc_hash = ? AND m.serving = 1
          ORDER BY mc.seq ASC
        `).all(docHash) as Array<{ embedding: Uint8Array }>;
        return rows.map((row) => {
          const copy = new Uint8Array(row.embedding.byteLength);
          copy.set(row.embedding);
          return Array.from(new Float32Array(copy.buffer));
        });
      };
      expect(readDocVectors(hashA).length).toBeGreaterThanOrEqual(2);
      expect(readDocVectors(hashB).length).toBeGreaterThanOrEqual(2);

      // Generation 2 (same model, same strategy, force: true): new vectors are [0, 0, 1],
      // except Doc B's private suffix chunk fails inference.
      const gen2Llm = createFakeEmbedLlm({
        model,
        dims: 3,
        embedText: (text) => {
          if (text.includes("Beta private suffix")) {
            throw new EmbedError("input_rejected", "injected gen2 failure on Doc B");
          }
          return [0, 0, 1];
        },
      });
      sdk.internal.llm = gen2Llm;
      setDefaultLlamaCpp(gen2Llm);

      const forceRes = await sdk.embed({ model, chunkStrategy: "regex", force: true });
      expect(forceRes.complete).toBe(false);
      expect(forceRes.docsEmbedded).toBe(1);
      expect(forceRes.docsFailed).toBe(1);

      // Doc A serves pure gen-2 [0, 0, 1] across all chunks.
      for (const vec of readDocVectors(hashA)) {
        expect(vec).toEqual([0, 0, 1]);
      }
      // Doc B STILL serves pure gen-1 [1, 0, 0] across BOTH shared chunk 0 and private chunk 1!
      for (const vec of readDocVectors(hashB)) {
        expect(vec).toEqual([1, 0, 0]);
      }

      // Fable N1: even under the same strategy, Doc B is still reported as pending and
      // heals cleanly on the next ordinary non-force embed (reclaiming the superseded row).
      expect(getHashesNeedingEmbedding(db, undefined, model, "regex")).toBe(1);
      const repairLlm = createFakeEmbedLlm({ model, dims: 3, embedText: () => [0, 0, 1] });
      sdk.internal.llm = repairLlm;
      setDefaultLlamaCpp(repairLlm);
      const repairRes = await sdk.embed({ model, chunkStrategy: "regex" });
      expect(repairRes.complete).toBe(true);
      expect(repairRes.docsEmbedded).toBe(1);
      expect(getHashesNeedingEmbedding(db, undefined, model, "regex")).toBe(0);
      for (const vec of readDocVectors(hashB)) {
        expect(vec).toEqual([0, 0, 1]);
      }
      const supersededLeft = db.prepare(`SELECT COUNT(*) AS n FROM chunk_vectors WHERE input_hash LIKE '%#superseded:%'`).get() as { n: number };
      expect(supersededLeft.n).toBe(0);
    } finally {
      await sdk.close();
    }
  });

  test("Astra R4 #2: scoped force embed repairs rejected migrated shared hash across two collections", async () => {
    const base = await makeTempDir("astra-r4-scoped-shared");
    const dbPath = join(base, "scoped-shared.sqlite");
    const model = "hf:test/scoped-shared-3d.gguf";
    const fp = getEmbeddingFingerprint(model, "regex");
    const now = "2026-06-01T00:00:00.000Z";

    const v1 = openDatabase(dbPath);
    loadSqliteVec(v1);
    v1.exec(`
      PRAGMA user_version = 0;
      CREATE TABLE content (hash TEXT PRIMARY KEY, doc TEXT NOT NULL, created_at TEXT NOT NULL);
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
      );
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
      );
      CREATE TABLE store_collections (
        name TEXT PRIMARY KEY,
        path TEXT NOT NULL,
        pattern TEXT NOT NULL DEFAULT '**/*.md',
        ignore_patterns TEXT,
        include_by_default INTEGER DEFAULT 1,
        update_command TEXT,
        context TEXT,
        projected INTEGER NOT NULL DEFAULT 0
      );
      CREATE TABLE store_config (key TEXT PRIMARY KEY, value TEXT);
      CREATE VIRTUAL TABLE vectors_vec USING vec0(hash_seq TEXT PRIMARY KEY, embedding float[3] distance_metric=cosine);
    `);

    const doc = "0123456789";
    const hash = createHash("sha256").update(doc).digest("hex");
    v1.prepare("INSERT INTO store_collections (name, path, projected) VALUES ('c1', '', 1)").run();
    v1.prepare("INSERT INTO store_collections (name, path, projected) VALUES ('c2', '', 1)").run();
    v1.prepare("INSERT INTO content (hash, doc, created_at) VALUES (?, ?, ?)").run(hash, doc, now);
    v1.prepare("INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active) VALUES ('c1', 'shared.md', 'Shared', ?, ?, ?, 1)").run(hash, now, now);
    v1.prepare("INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active) VALUES ('c2', 'shared.md', 'Shared', ?, ?, ?, 1)").run(hash, now, now);
    // Count-complete but truncated non-semantic coverage (chunk_len=5 on 10-char doc) -> rejected by v1->v2 migration.
    v1.prepare("INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at) VALUES (?, 0, 0, 5, ?, ?, 1, ?)").run(hash, model, fp, now);
    v1.prepare("INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)").run(`${hash}_0`, new Float32Array([1, 0, 0]));
    v1.close();

    const sdk = await createSdkStore({
      dbPath,
      config: {
        models: { embed: model },
        collections: { c1: { projected: true }, c2: { projected: true } },
      },
    });
    try {
      const db = sdk.internal.db;
      expect(hasVectorIndex(db)).toBe(false);
      expect(getHashesNeedingEmbedding(db, "c1", model, "regex")).toBe(1);

      const llm = createFakeEmbedLlm({ model, dims: 3, embedText: () => [1, 0, 0] });
      sdk.internal.llm = llm;
      setDefaultLlamaCpp(llm);

      const res = await sdk.embed({ collection: "c1", model, chunkStrategy: "regex", force: true });
      expect(res.complete).toBe(true);
      expect(res.docsEmbedded).toBe(1);
      expect(res.docsRemaining).toBe(0);
      expect(getHashesNeedingEmbedding(db, undefined, model, "regex")).toBe(0);
      expect(hasVectorIndex(db)).toBe(true);
    } finally {
      await sdk.close();
    }
  });

  test("Astra R5-1: cross-collection shared cache does not leak gen-1 vectors into failed force doc repair", async () => {
    const base = await makeTempDir("astra-r5-1-shared-cache");
    const dbPath = join(base, "r5-1.sqlite");
    const model = "hf:test/r5-1-3d.gguf";

    const sdk = await createSdkStore({
      dbPath,
      config: {
        models: { embed: model },
        collections: {
          scope: { projected: true },
          other: { projected: true },
        },
      },
    });
    try {
      const sharedChunk0 = `# Shared Manual\n\n${"Shared canonical section zero across B and C.\n".repeat(90)}\n\n## Part 2\n\n`;
      const sharedChunk1 = `${"Shared canonical section one across B and C.\n".repeat(90)}\n\n## Tail\n\n`;
      const docA = "# Standalone A\n\nUnique document A inside scope.";
      const docB = `${sharedChunk0}${sharedChunk1}${"Doc B unique tail inside scope.\n".repeat(25)}`;
      const docC = `${sharedChunk0}${sharedChunk1}${"Doc C unique tail outside scope.\n".repeat(25)}`;

      await sdk.syncProjectedCollection("scope", [
        { path: "a.md", content: docA },
        { path: "b.md", content: docB },
      ], { embed: false });
      await sdk.syncProjectedCollection("other", [
        { path: "c.md", content: docC },
      ], { embed: false });

      const readDocVectors = (docHash: string): number[][] => {
        const rows = sdk.internal.db.prepare(`
          SELECT cv.embedding
          FROM doc_manifests m
          JOIN manifest_chunks mc ON mc.manifest_id = m.id
          JOIN chunk_vectors cv ON cv.id = mc.vector_id
          WHERE m.doc_hash = ? AND m.serving = 1
          ORDER BY mc.seq ASC
        `).all(docHash) as Array<{ embedding: Uint8Array }>;
        return rows.map((row) => {
          const copy = new Uint8Array(row.embedding.byteLength);
          copy.set(row.embedding);
          return Array.from(new Float32Array(copy.buffer));
        });
      };

      // Gen 1: embed A, B, and C at [1, 0, 0].
      const gen1Llm = createFakeEmbedLlm({ model, dims: 3, embedText: () => [1, 0, 0] });
      sdk.internal.llm = gen1Llm;
      setDefaultLlamaCpp(gen1Llm);
      expect((await sdk.embed({ model, chunkStrategy: "regex" })).complete).toBe(true);

      const db = sdk.internal.db;
      const hashA = (db.prepare("SELECT hash FROM documents WHERE collection = 'scope' AND path = 'a.md'").get() as { hash: string }).hash;
      const hashB = (db.prepare("SELECT hash FROM documents WHERE collection = 'scope' AND path = 'b.md'").get() as { hash: string }).hash;
      const hashC = (db.prepare("SELECT hash FROM documents WHERE collection = 'other' AND path = 'c.md'").get() as { hash: string }).hash;

      // Scoped Gen 2 (`force: true` on `scope`): A succeeds at [0, 0, 1], B fails on shared chunks, C stays untouched.
      const gen2Llm = createFakeEmbedLlm({
        model,
        dims: 3,
        embedText: (text) => {
          if (text.includes("Shared canonical section")) {
            throw new EmbedError("input_rejected", "injected failure on B shared chunks");
          }
          return [0, 0, 1];
        },
      });
      sdk.internal.llm = gen2Llm;
      setDefaultLlamaCpp(gen2Llm);
      const forceRes = await sdk.embed({ collection: "scope", model, chunkStrategy: "regex", force: true });
      expect(forceRes.complete).toBe(false);
      expect(forceRes.docsEmbedded).toBe(1);
      expect(forceRes.docsFailed).toBe(1);

      // Astra R6-1: A first ordinary repair attempt that ALSO fails must preserve `[force] `
      // provenance so a second ordinary repair still bypasses C's stale gen-1 cache entries!
      const failedRepairRes = await sdk.embed({ collection: "scope", model, chunkStrategy: "regex" });
      expect(failedRepairRes.complete).toBe(false);
      expect(failedRepairRes.docsFailed).toBe(1);
      const errRow = db.prepare(`SELECT last_error FROM doc_manifests WHERE doc_hash = ? AND serving = 1`).get(hashB) as { last_error: string | null };
      expect(errRow.last_error?.startsWith("[force] ")).toBe(true);

      // Second ordinary non-force repair on `scope` must STILL bypass C's gen-1 global cache entries and produce pure gen-2 for B,
      // while leaving out-of-scope C at pure gen-1 [1, 0, 0]!
      const repairLlm = createFakeEmbedLlm({ model, dims: 3, embedText: () => [0, 0, 1] });
      sdk.internal.llm = repairLlm;
      setDefaultLlamaCpp(repairLlm);
      const repairRes = await sdk.embed({ collection: "scope", model, chunkStrategy: "regex" });
      expect(repairRes.complete).toBe(true);
      expect(repairRes.docsEmbedded).toBe(1);
      expect(repairRes.chunksReused).toBe(0);

      for (const vec of readDocVectors(hashA)) expect(vec).toEqual([0, 0, 1]);
      for (const vec of readDocVectors(hashB)) expect(vec).toEqual([0, 0, 1]);
      for (const vec of readDocVectors(hashC)) expect(vec).toEqual([1, 0, 0]);
    } finally {
      await sdk.close();
    }
  });

  test("Astra R5-2: all-failed same-strategy force run preserves serving vectors and keeps doc pending for ordinary repair", async () => {
    const base = await makeTempDir("astra-r5-2-all-failed-force");
    const dbPath = join(base, "r5-2.sqlite");
    const model = "hf:test/r5-2-3d.gguf";

    const sdk = await createSdkStore({
      dbPath,
      config: { models: { embed: model }, collections: { docs: { projected: true } } },
    });
    try {
      await sdk.syncProjectedCollection("docs", [
        { path: "only.md", content: "# Solo\n\nSingle document in index." },
      ], { embed: false });

      // Gen 1: [1, 0, 0]
      const gen1Llm = createFakeEmbedLlm({ model, dims: 3, embedText: () => [1, 0, 0] });
      sdk.internal.llm = gen1Llm;
      setDefaultLlamaCpp(gen1Llm);
      expect((await sdk.embed({ model, chunkStrategy: "regex" })).complete).toBe(true);

      // Gen 2 (`force: true`, same model & strategy): dimension probe succeeds, doc fails inference.
      const failingLlm = createFakeEmbedLlm({
        model,
        dims: 3,
        embedText: (text) => {
          if (text.includes("Single document in index")) {
            throw new EmbedError("input_rejected", "injected all-failed force error");
          }
          return [0, 0, 1];
        },
      });
      sdk.internal.llm = failingLlm;
      setDefaultLlamaCpp(failingLlm);
      const forceRes = await sdk.embed({ model, chunkStrategy: "regex", force: true });
      expect(forceRes.complete).toBe(false);
      expect(forceRes.docsFailed).toBe(1);

      const db = sdk.internal.db;
      // Original gen-1 vector remains searchable (zero dark window) AND doc is reported pending!
      expect(hasVectorIndex(db)).toBe(true);
      expect(getHashesNeedingEmbedding(db, undefined, model, "regex")).toBe(1);

      // Follow-up ordinary non-force embed repairs the doc to gen-2 [0, 0, 1]!
      const repairLlm = createFakeEmbedLlm({ model, dims: 3, embedText: () => [0, 0, 1] });
      sdk.internal.llm = repairLlm;
      setDefaultLlamaCpp(repairLlm);
      const repairRes = await sdk.embed({ model, chunkStrategy: "regex" });
      expect(repairRes.complete).toBe(true);
      expect(repairRes.docsEmbedded).toBe(1);
      expect(repairRes.chunksReused).toBe(0);
      expect(getHashesNeedingEmbedding(db, undefined, model, "regex")).toBe(0);

      const hash = (db.prepare("SELECT hash FROM documents WHERE path = 'only.md'").get() as { hash: string }).hash;
      const row = db.prepare(`
        SELECT cv.embedding
        FROM doc_manifests m
        JOIN manifest_chunks mc ON mc.manifest_id = m.id
        JOIN chunk_vectors cv ON cv.id = mc.vector_id
        WHERE m.doc_hash = ? AND m.serving = 1
      `).get(hash) as { embedding: Uint8Array };
      const copy = new Uint8Array(row.embedding.byteLength);
      copy.set(row.embedding);
      expect(Array.from(new Float32Array(copy.buffer))).toEqual([0, 0, 1]);
    } finally {
      await sdk.close();
    }
  });
});
