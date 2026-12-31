import { DEFAULT_DECISIONS_MODEL } from "@unblocklabs/decisions";
import { afterEach, describe, expect, test, vi } from "vitest";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  createStore,
  EmbedError,
  QmdError,
  isEmbedError,
  type EmbedFailure,
} from "../src/index.js";
import * as llmModule from "../src/llm.js";
import { LlamaCpp, setDefaultLlamaCpp } from "../src/llm.js";
import { clearAllEmbeddings, generateEmbeddings } from "../src/store.js";

const tempDirs: string[] = [];

async function makeTempDir(prefix: string): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), `qmd-phase2b-${prefix}-`));
  tempDirs.push(dir);
  return dir;
}

function deterministicVec(text: string, dims = 8): number[] {
  const vec = new Float32Array(dims);
  let h = 2166136261;
  for (let i = 0; i < text.length; i++) {
    h = Math.imul(h ^ text.charCodeAt(i), 16777619) >>> 0;
    vec[(h + i) % dims]! += ((h & 0xff) / 127.5) - 1;
  }
  let norm = 0;
  for (let i = 0; i < dims; i++) norm += vec[i]! * vec[i]!;
  const inv = norm > 0 ? 1 / Math.sqrt(norm) : 1 / Math.sqrt(dims);
  return Array.from(vec, (v) => (norm > 0 ? v * inv : inv));
}

function buildTranscript(messageCount: number): string {
  const lines = ["# Projected Session Transcript", ""];
  for (let i = 1; i <= messageCount; i++) {
    const speaker = i % 2 === 1 ? "User" : "Assistant";
    lines.push(`## Turn ${i} — ${speaker}`);
    lines.push(
      `Message ${i}: discussing milestone ${i % 17}, deployment checklist item ${i}, `
      + `and verification trace token-session-${String(i).padStart(4, "0")} across services.`,
    );
    lines.push("");
  }
  return lines.join("\n");
}

function createCountingFakeLlm(model = "hf:test/phase2b-embed.gguf", dims = 8) {
  const stats = { embedCalls: 0, embedBatchCalls: 0, batchTexts: 0, tokenizeCalls: 0 };
  const llm = Object.assign(new LlamaCpp({ embedModel: model, inactivityTimeoutMs: 0 }), {
    async tokenize(text: string) {
      stats.tokenizeCalls += 1;
      return new Array(Math.max(1, Math.ceil(text.length / 4))).fill(1);
    },
    async detokenize(tokens: readonly number[]) {
      return "x".repeat(tokens.length);
    },
    async embed(text: string) {
      stats.embedCalls += 1;
      return { embedding: deterministicVec(text, dims), model };
    },
    async embedBatch(texts: string[]) {
      stats.embedBatchCalls += 1;
      stats.batchTexts += texts.length;
      return texts.map(text => ({ embedding: deterministicVec(text, dims), model }));
    },
  });
  return { llm, stats };
}

function withTempEnv<T>(patch: Record<string, string | undefined>, fn: () => Promise<T> | T): Promise<T> | T {
  const previous = new Map<string, string | undefined>();
  for (const [key, value] of Object.entries(patch)) {
    previous.set(key, process.env[key]);
    if (value === undefined) delete process.env[key];
    else process.env[key] = value;
  }
  const restore = () => {
    for (const [key, value] of previous) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
  };
  try {
    const out = fn();
    if (out && typeof (out as Promise<T>).then === "function") {
      return (out as Promise<T>).finally(restore);
    }
    restore();
    return out;
  } catch (error) {
    restore();
    throw error;
  }
}

afterEach(async () => {
  vi.restoreAllMocks();
  setDefaultLlamaCpp(null);
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    await rm(dir, { recursive: true, force: true });
  }
});

describe("P3-lite embedding_inputs cache (U1, B10) and privacy deletion", () => {
  test("U1: appending 1 message to a 300-message transcript reuses prefix chunks and retraction leaves zero cached vectors", async () => {
    const dir = await makeTempDir("u1-transcript");
    const model = "hf:test/u1-model.gguf";
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: {
        models: { embed: model },
        collections: { sessions: { projected: true } },
      },
    });
    const { llm, stats } = createCountingFakeLlm(model, 8);
    store.internal.llm = llm;

    try {
      const initial = await store.syncProjectedCollection(
        "sessions",
        [{ path: "session-001.md", content: buildTranscript(300) }],
        { embed: true, chunkStrategy: "semantic", onEmbedFailure: "report" },
      );
      expect(initial.embedResult?.complete).toBe(true);
      expect(initial.embedded).toBe(300);
      expect(stats.embedCalls + stats.batchTexts).toBe(301);

      // Reset call counters and append 1 turn (301 turns total).
      stats.embedCalls = 0;
      stats.embedBatchCalls = 0;
      stats.batchTexts = 0;

      const appended = await store.syncProjectedCollection(
        "sessions",
        [{ path: "session-001.md", content: buildTranscript(301) }],
        { embed: true, chunkStrategy: "semantic", onEmbedFailure: "report" },
      );
      expect(appended.embedResult?.complete).toBe(true);
      expect(appended.embedded).toBe(301);
      expect(appended.embedResult?.chunksReused).toBeGreaterThanOrEqual(299);
      expect(stats.embedCalls + stats.batchTexts).toBeLessThanOrEqual(5);

      // Verify vector search finds the newly appended turn.
      const hits = await store.searchVector("token-session-0301", { collection: "sessions", limit: 5 });
      expect(hits.length).toBeGreaterThan(0);

      // Privacy guarantee: retracting & purging the session leaves ZERO rows in embedding_inputs
      // or document_embedding_inputs.
      await store.syncProjectedCollection("sessions", []);
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM embedding_inputs").get()).toEqual({ n: 0 });
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM document_embedding_inputs").get()).toEqual({ n: 0 });
    } finally {
      await store.close();
    }
  });

  test("B10: semantic boundary atom embeddings reuse cached vectors across appends, and removeCollection/clearAllEmbeddings purge cache", async () => {
    const dir = await makeTempDir("b10-atoms");
    const model = "hf:test/b10-model.gguf";
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: {
        models: { embed: model },
        collections: {
          notes: { projected: true },
          other: { projected: true },
        },
      },
    });
    const { llm, stats } = createCountingFakeLlm(model, 8);
    store.internal.llm = llm;

    const makeLongMultiAtomDoc = (paraCount: number) =>
      Array.from(
        { length: paraCount },
        (_, i) => `Paragraph ${i + 1}: detailed engineering discussion about topic ${i + 1} with enough words to exceed the semantic minTokens threshold across the region.`,
      ).join("\n\n");

    try {
      await store.syncProjectedCollection(
        "notes",
        [{ path: "architecture.md", content: makeLongMultiAtomDoc(12) }],
        { embed: true, chunkStrategy: "semantic" },
      );
      const initialModelCalls = stats.embedCalls + stats.batchTexts;
      expect(initialModelCalls).toBeGreaterThan(12);

      // Append one paragraph to the multi-atom region: all 12 prior atoms hit the cache.
      stats.embedCalls = 0;
      stats.batchTexts = 0;
      await store.syncProjectedCollection(
        "notes",
        [{ path: "architecture.md", content: makeLongMultiAtomDoc(13) }],
        { embed: true, chunkStrategy: "semantic" },
      );
      const appendModelCalls = stats.embedCalls + stats.batchTexts;
      expect(appendModelCalls).toBeLessThan(initialModelCalls / 2);

      // removeCollection removes all cached vectors exclusively owned by that collection.
      await store.syncProjectedCollection(
        "other",
        [{ path: "keep.md", content: "# Keep\n\nIndependent document." }],
        { embed: true, chunkStrategy: "semantic" },
      );
      await store.removeCollection("notes");
      const remainingAfterRemove = (
        store.internal.db.prepare("SELECT COUNT(*) AS n FROM embedding_inputs").get() as { n: number }
      ).n;
      expect(remainingAfterRemove).toBeGreaterThan(0);

      // Global clearAllEmbeddings empties the entire input cache.
      clearAllEmbeddings(store.internal.db);
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM embedding_inputs").get()).toEqual({ n: 0 });
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM document_embedding_inputs").get()).toEqual({ n: 0 });
    } finally {
      await store.close();
    }
  });

  test("honors QMD_EMBED_CACHE_MAX_ENTRIES by evicting oldest rows by used_at", async () => {
    const dir = await makeTempDir("cache-cap");
    const model = "hf:test/cap-model.gguf";
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: {
        models: { embed: model },
        collections: { docs: { projected: true } },
      },
    });
    const { llm } = createCountingFakeLlm(model, 4);
    store.internal.llm = llm;

    try {
      await withTempEnv({ QMD_EMBED_CACHE_MAX_ENTRIES: "2" }, async () => {
        await store.syncProjectedCollection(
          "docs",
          [
            { path: "a.md", content: "# A\n\nAlpha content." },
            { path: "b.md", content: "# B\n\nBeta content." },
            { path: "c.md", content: "# C\n\nGamma content." },
            { path: "d.md", content: "# D\n\nDelta content." },
          ],
          { embed: true },
        );
      });
      const count = (
        store.internal.db.prepare("SELECT COUNT(*) AS n FROM embedding_inputs").get() as { n: number }
      ).n;
      expect(count).toBeLessThanOrEqual(2);
    } finally {
      await store.close();
    }
  });
});

describe("P4 EmbedJob: #6 deadline honesty, F8 maxDurationMs, #7/F7/U3 isolation, #19 tokenizer, F11 budget", () => {
  test("#6: deadline expiry reports complete=false, stopReason='deadline', actual docsProcessed, and resumes cleanly", async () => {
    const dir = await makeTempDir("deadline");
    const model = "hf:test/deadline-model.gguf";
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: {
        models: { embed: model },
        collections: { docs: { projected: true } },
      },
    });
    const slowLlm = Object.assign(new LlamaCpp({ embedModel: model, inactivityTimeoutMs: 0 }), {
      async tokenize(text: string) {
        return new Array(Math.max(1, Math.ceil(text.length / 4))).fill(1);
      },
      async embed(text: string) {
        return { embedding: deterministicVec(text, 4), model };
      },
      async embedBatch(texts: string[]) {
        await new Promise(resolve => setTimeout(resolve, 60));
        return texts.map(t => ({ embedding: deterministicVec(t, 4), model }));
      },
    });
    store.internal.llm = slowLlm;

    try {
      for (let i = 1; i <= 4; i++) {
        await store.upsertDocument("docs", `doc-${i}.md`, `# Doc ${i}\n\nUnique body ${i}.`);
      }

      const partial = await store.embed({ maxDocsPerBatch: 1, maxDurationMs: 15 });
      expect(partial.complete).toBe(false);
      expect(partial.stopReason).toBe("deadline");
      expect(partial.docsEmbedded).toBeGreaterThanOrEqual(1);
      expect(partial.docsEmbedded).toBeLessThan(4);
      expect(partial.docsFailed).toBe(0);
      expect(partial.docsProcessed).toBe(partial.docsEmbedded + partial.docsFailed);
      expect(partial.docsRemaining).toBe(4 - partial.docsProcessed);
      expect(partial.docsRemaining).toBeGreaterThan(0);

      // Resuming finishes only the remaining docs.
      const resumed = await store.embed({ maxDurationMs: 0 });
      expect(resumed.complete).toBe(true);
      expect(resumed.stopReason).toBe("done");
      expect(resumed.docsEmbedded).toBe(partial.docsRemaining);
      expect(resumed.docsRemaining).toBe(0);
    } finally {
      await store.close();
    }
  });

  test("F8: store.embed({ maxDurationMs }) and QMD_EMBED_MAX_DURATION_MS=0 forward 0 (unlimited) to session", async () => {
    const dir = await makeTempDir("f8-duration");
    const model = "hf:test/f8-model.gguf";
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: {
        models: { embed: model },
        collections: { docs: { projected: true } },
      },
    });
    const { llm } = createCountingFakeLlm(model, 4);
    store.internal.llm = llm;

    try {
      await store.upsertDocument("docs", "a.md", "# A\n\nBody A.");
      const sessionSpy = vi.spyOn(llmModule, "withLLMSessionForLlm");

      await store.embed({ maxDurationMs: 0 });
      expect(sessionSpy).toHaveBeenLastCalledWith(
        llm,
        expect.any(Function),
        expect.objectContaining({ maxDuration: 0, name: "generateEmbeddings" }),
      );

      await store.upsertDocument("docs", "b.md", "# B\n\nBody B.");
      await withTempEnv({ QMD_EMBED_MAX_DURATION_MS: "0" }, async () => {
        await store.embed();
      });
      expect(sessionSpy).toHaveBeenLastCalledWith(
        llm,
        expect.any(Function),
        expect.objectContaining({ maxDuration: 0, name: "generateEmbeddings" }),
      );
    } finally {
      await store.close();
    }
  });

  test("#7 / F7 / U3: poison first doc (regex embed & semantic chunking) is isolated, healthy docs succeed, and onEmbedFailure='report' returns without throwing", async () => {
    const dir = await makeTempDir("poison-isolation");
    const model = "hf:test/poison-model.gguf";
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: {
        models: { embed: model },
        collections: {
          regexCol: { projected: true },
          semCol: { projected: true },
        },
      },
    });

    const poisonLlm = Object.assign(new LlamaCpp({ embedModel: model, inactivityTimeoutMs: 0 }), {
      async tokenize(text: string) {
        if (text.includes("POISON_CHUNK_FAIL")) {
          throw new EmbedError("input_rejected", "tokenizer rejected poison document");
        }
        return new Array(Math.max(1, Math.ceil(text.length / 4))).fill(1);
      },
      async embed(text: string) {
        if (text.includes("POISON_EMBED_FAIL")) {
          throw new EmbedError("input_rejected", "embed rejected poison chunk");
        }
        return { embedding: deterministicVec(text, 4), model };
      },
      async embedBatch(texts: string[]) {
        if (texts.some(t => t.includes("POISON_EMBED_FAIL"))) {
          throw new EmbedError("input_rejected", "batch rejected due to poison chunk");
        }
        return texts.map(t => ({ embedding: deterministicVec(t, 4), model }));
      },
    });
    store.internal.llm = poisonLlm;

    try {
      // Case 1: Poison first document in path order fails at embed stage; healthy docs behind it succeed.
      // onEmbedFailure: "report" returns committed sync + embedResult without throwing.
      const reportSync = await store.syncProjectedCollection(
        "regexCol",
        [
          { path: "00-poison.md", content: "# Poison\n\nPOISON_EMBED_FAIL bad payload." },
          { path: "01-healthy.md", content: "# Healthy 1\n\nGood document one." },
          { path: "02-healthy.md", content: "# Healthy 2\n\nGood document two." },
        ],
        { embed: true, onEmbedFailure: "report" },
      );

      expect(reportSync.upserted).toBe(3);
      expect(reportSync.embedResult?.complete).toBe(false);
      expect(reportSync.embedResult?.stopReason).toBe("done");
      expect(reportSync.embedResult?.docsEmbedded).toBe(2);
      expect(reportSync.embedResult?.docsFailed).toBe(1);
      expect(reportSync.embedResult?.docsRemaining).toBe(0);
      expect(reportSync.embedResult?.docsProcessed).toBe(3);
      const failure: EmbedFailure | undefined = reportSync.embedResult?.failures?.[0];
      expect(failure).toBeDefined();
      expect(failure?.path).toBe("00-poison.md");
      expect(failure?.stage).toBe("embed");
      expect(isEmbedError(failure?.error)).toBe(true);

      // Healthy docs are indexed in vectors_vec; poison doc has zero partial vectors.
      const healthyVecs = store.internal.db.prepare(`
        SELECT d.path FROM documents d
        JOIN content_vectors cv ON cv.hash = d.hash
        WHERE d.collection = 'regexCol' AND d.active = 1
        ORDER BY d.path
      `).all();
      expect(healthyVecs).toEqual([{ path: "01-healthy.md" }, { path: "02-healthy.md" }]);

      // Default onEmbedFailure: "throw" still throws on failures.
      await expect(
        store.syncProjectedCollection(
          "regexCol",
          [
            { path: "00-poison.md", content: "# Poison\n\nPOISON_EMBED_FAIL bad payload." },
            { path: "01-healthy.md", content: "# Healthy 1\n\nGood document one." },
            { path: "02-healthy.md", content: "# Healthy 2\n\nGood document two." },
          ],
          { embed: true },
        ),
      ).rejects.toThrow(/failed embedding chunks/);

      // Case 2: Poison first document fails during chunking (stage: "chunk"); healthy doc behind it succeeds.
      await store.upsertDocument("semCol", "00-poison-chunk.md", "# Poison\n\nPOISON_CHUNK_FAIL triggers chunk error.");
      await store.upsertDocument("semCol", "01-healthy-sem.md", "# Healthy\n\nClean document after poison chunker.");
      const chunkRes = await store.embed({ collection: "semCol" });
      expect(chunkRes.complete).toBe(false);
      expect(chunkRes.docsEmbedded).toBe(1);
      expect(chunkRes.docsFailed).toBe(1);
      expect(chunkRes.failures?.[0]?.path).toBe("00-poison-chunk.md");
      expect(chunkRes.failures?.[0]?.stage).toBe("chunk");
    } finally {
      await store.close();
    }
  });

  test("#7: backend_unavailable aborts the run without attempting remaining batches", async () => {
    const dir = await makeTempDir("backend-unavail");
    const model = "hf:test/unavail-model.gguf";
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: {
        models: { embed: model },
        collections: { docs: { projected: true } },
      },
    });
    let batchCount = 0;
    store.internal.llm = Object.assign(new LlamaCpp({ embedModel: model, inactivityTimeoutMs: 0 }), {
      async tokenize(text: string) {
        return new Array(Math.max(1, Math.ceil(text.length / 4))).fill(1);
      },
      async embed(text: string) {
        return { embedding: deterministicVec(text, 4), model };
      },
      async embedBatch() {
        batchCount += 1;
        throw new EmbedError("backend_unavailable", "GPU device lost");
      },
    });

    try {
      await store.upsertDocument("docs", "a.md", "# A\n\nDoc A");
      await store.upsertDocument("docs", "b.md", "# B\n\nDoc B");
      await store.upsertDocument("docs", "c.md", "# C\n\nDoc C");

      const res = await store.embed({ maxDocsPerBatch: 1 });
      expect(res.complete).toBe(false);
      expect(res.stopReason).toBe("backend_unavailable");
      expect(res.docsRemaining).toBe(3);
      expect(batchCount).toBe(1);
    } finally {
      await store.close();
    }
  });

  test("#19: SDK store.embed() uses the store-owned tokenizer and never touches global getDefaultLlamaCpp()", async () => {
    const dir = await makeTempDir("store-tokenizer");
    const model = "hf:test/tok-model.gguf";
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: {
        models: { embed: model },
        collections: { docs: { projected: true } },
      },
    });
    const { llm, stats } = createCountingFakeLlm(model, 4);
    store.internal.llm = llm;

    let globalTokenizeCalls = 0;
    setDefaultLlamaCpp({
      async tokenize() {
        globalTokenizeCalls += 1;
        throw new Error("global getDefaultLlamaCpp().tokenize must never be called for an SDK store");
      },
      async detokenize() {
        throw new Error("global getDefaultLlamaCpp().detokenize must never be called for an SDK store");
      },
    } as never);

    try {
      await store.upsertDocument("docs", "note.md", "# Note\n\nStore-owned tokenizer verification body.");
      const res = await store.embed();
      expect(res.complete).toBe(true);
      expect(res.docsEmbedded).toBe(1);
      expect(stats.tokenizeCalls).toBeGreaterThan(0);
      expect(globalTokenizeCalls).toBe(0);
    } finally {
      await store.close();
    }
  });

  test("F11: clamps effective chunk token budget to getEmbedModelIdentity().maxInputTokens", async () => {
    const dir = await makeTempDir("f11-budget");
    const model = "hf:test/small-ctx-model.gguf";
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: {
        models: { embed: model },
        collections: { docs: { projected: true } },
      },
    });

    const embeddedChunkTokenLengths: number[] = [];
    const smallCtxLlm = Object.assign(new LlamaCpp({ embedModel: model, inactivityTimeoutMs: 0 }), {
      async getEmbedModelIdentity() {
        return { modelId: model, maxInputTokens: 200 };
      },
      async tokenize(text: string) {
        // 1 token per word for deterministic token counting.
        return text.trim().split(/\s+/).filter(Boolean).map((_, i) => i + 1);
      },
      async detokenize(tokens: readonly number[]) {
        return tokens.map(() => "word").join(" ");
      },
      async embed(text: string) {
        return { embedding: deterministicVec(text, 4), model };
      },
      async embedBatch(texts: string[]) {
        for (const t of texts) {
          embeddedChunkTokenLengths.push(t.trim().split(/\s+/).filter(Boolean).length);
        }
        return texts.map(t => ({ embedding: deterministicVec(t, 4), model }));
      },
    });
    store.internal.llm = smallCtxLlm;

    try {
      // 600-word doc would fit in one 900-token chunk without F11, but must split under maxInputTokens=200.
      const body = Array.from({ length: 60 }, (_, i) => `Sentence ${i} contains ten distinct words for token counting now.`).join("\n\n");
      await store.upsertDocument("docs", "long.md", body);
      const res = await store.embed();

      expect(res.complete).toBe(true);
      expect(res.chunksEmbedded).toBeGreaterThan(2);
      // Each formatted chunk stays well below 200 tokens (budget is 200 - 48 = 152 + small title/prefix overhead).
      expect(Math.max(...embeddedChunkTokenLengths)).toBeLessThanOrEqual(190);
    } finally {
      await store.close();
    }
  });
});

describe("#5 embedQuery & onDegraded, and #8 decisionQuery cause/retries", () => {
  test("#5: store.embedQuery distinguishes index_empty, ready, and failed; hybrid search invokes onDegraded", async () => {
    const dir = await makeTempDir("embed-query");
    const model = "hf:test/query-model.gguf";
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: {
        models: { embed: model },
        collections: { docs: { projected: true } },
      },
    });
    const { llm } = createCountingFakeLlm(model, 4);
    store.internal.llm = llm;

    try {
      // 1. Cold empty index returns index_empty without touching the model.
      const cold = await store.embedQuery("architecture");
      expect(cold).toEqual({ kind: "index_empty" });

      // 2. Embed a doc -> embedQuery returns ready.
      await store.upsertDocument("docs", "arch.md", "# Architecture\n\nVector indexing pipeline notes.");
      await generateEmbeddings(store.internal);
      const ready = await store.embedQuery("Vector indexing");
      expect(ready.kind).toBe("ready");
      if (ready.kind === "ready") {
        expect(ready.embedding).toHaveLength(4);
        expect(ready.model).toBe(model);
      }

      // 3. Simulate backend failure -> embedQuery returns failed with typed EmbedError.
      const failingErr = new EmbedError("backend_unavailable", "model load failed");
      store.internal.llm = Object.assign(new LlamaCpp({ embedModel: model, inactivityTimeoutMs: 0 }), {
        async embedStrict() {
          throw failingErr;
        },
        async embed() {
          throw failingErr;
        },
      });

      const failed = await store.embedQuery("Vector indexing");
      expect(failed.kind).toBe("failed");
      if (failed.kind === "failed") {
        expect(isEmbedError(failed.error)).toBe(true);
        expect(failed.error.code).toBe("backend_unavailable");
      }

      // 4. Hybrid search with onDegraded reports vector lane degradation and still returns BM25 hits
      //    (even with no CODEX_LB_API_KEY configured in CI).
      const degradedEvents: Array<{ lane: "vec"; error: EmbedError }> = [];
      const results = await withTempEnv(
        { CODEX_LB_API_KEY: undefined, CODEX_LB_API_KEY_FILE: undefined },
        () => store.search({
          query: "Vector indexing",
          rerank: false,
          onDegraded: (info) => degradedEvents.push(info),
        }),
      );
      expect(results.length).toBeGreaterThan(0);
      expect(degradedEvents).toHaveLength(1);
      expect(degradedEvents[0]?.lane).toBe("vec");
      expect(degradedEvents[0]?.error.code).toBe("backend_unavailable");

      // 5. Phase 5 F1 / Astra P1: Without onDegraded, hybrid search still preserves BM25 fallback,
      //    and vector-only search entry points degrade to [] instead of throwing.
      const fallbackHybrid = await withTempEnv(
        { CODEX_LB_API_KEY: undefined, CODEX_LB_API_KEY_FILE: undefined },
        () => store.search({
          query: "Vector indexing",
          rerank: false,
        }),
      );
      expect(fallbackHybrid.length).toBeGreaterThan(0);
      expect(await store.searchVector("Vector indexing")).toEqual([]);
      const vecDegradedEvents: Array<{ lane: "vec"; error: EmbedError }> = [];
      expect(
        await store.searchVector("Vector indexing", {
          onDegraded: (info) => vecDegradedEvents.push(info),
        }),
      ).toEqual([]);
      expect(vecDegradedEvents).toHaveLength(1);
      expect(vecDegradedEvents[0]?.error.code).toBe("backend_unavailable");
      expect(await store.vsearch("Vector indexing", { expand: false })).toEqual([]);
      expect(await store.discoverCandidates({ query: "Vector indexing", lane: "vec", limit: 5 })).toEqual([]);

      // 6. Phase 5 Round 2 (Astra P1/P2 + Fable F1/F3): Typed EmbedError("aborted") MUST propagate
      //    (never degrade to []), AND non-embedding retrieval/DB errors MUST propagate (never swallowed).
      Object.assign(store.internal.llm!, {
        embedStrict: async () => {
          throw new EmbedError("aborted", "embedding cancelled");
        },
      });
      await expect(store.searchVector("Vector indexing")).rejects.toThrow("embedding cancelled");
      await expect(
        store.discoverCandidates({ query: "Vector indexing", lane: "vec", limit: 5 }),
      ).rejects.toThrow("embedding cancelled");

      const origSearchVec = store.internal.searchVec;
      store.internal.searchVec = async () => {
        throw new Error("SQLITE_IOERR: simulated disk I/O error during vector scan");
      };
      try {
        await expect(
          store.discoverCandidates({ query: "Vector indexing", lane: "vec", limit: 5 }),
        ).rejects.toThrow("SQLITE_IOERR");
        await expect(
          withTempEnv(
            { CODEX_LB_API_KEY: undefined, CODEX_LB_API_KEY_FILE: undefined },
            () => store.search({
              query: "Vector indexing",
              rerank: false,
              onDegraded: (info) => degradedEvents.push(info),
            }),
          ),
        ).rejects.toThrow("SQLITE_IOERR");
      } finally {
        store.internal.searchVec = origSearchVec;
      }
    } finally {
      await store.close();
    }
  });

  test("#8: decisionQuery forwards retries/retryBaseDelayMs, preserves sanitized cause on failure, and honors QMD_QUERY_TIMEOUT_MS=0", async () => {
    const dir = await makeTempDir("decision-cause");
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: { collections: { docs: { projected: true } } },
    });

    try {
      await store.upsertDocument("docs", "deploy.md", "# Deploy\n\nProduction staging release checklist.");

      // Part 1: Transient 503 succeeds on retry when retries=1 is passed.
      let attempts = 0;
      const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async () => {
        attempts += 1;
        if (attempts === 1) {
          return new Response("upstream overloaded", { status: 503 });
        }
        return Response.json({
          model: DEFAULT_DECISIONS_MODEL,
          answers: {
            usefulness: {
              type: "score",
              score: 3,
              confidence: 1,
              probabilities: { "0": 0, "1": 0, "2": 0, "3": 1 },
            },
          },
        });
      });

      const okResults = await withTempEnv({ QMD_QUERY_TIMEOUT_MS: "0" }, async () =>
        await store.search({
          query: "staging release",
          decisionModel: { apiKey: "sk-secret-key-9999", timeoutMs: 1000, retries: 1, retryBaseDelayMs: 1 },
        }),
      );
      expect(attempts).toBe(2);
      expect(okResults).toHaveLength(1);

      // Part 2: Persistent failure throws QmdError preserving sanitized cause without leaking apiKey.
      fetchSpy.mockImplementation(async () => {
        throw new Error("socket failed with Bearer sk-secret-key-9999");
      });

      let caught: unknown;
      try {
        await store.search({
          query: "staging release",
          decisionModel: { apiKey: "sk-secret-key-9999", timeoutMs: 1000, retries: 0 },
        });
      } catch (err) {
        caught = err;
      }
      expect(caught).toBeInstanceOf(QmdError);
      const qmdErr = caught as QmdError;
      expect(qmdErr.message).toContain("Decision model query scoring failed for 1 candidates");
      expect(qmdErr.cause).toBeInstanceOf(QmdError);
      const innerCause = (qmdErr.cause as QmdError).cause as Error & { code?: string } | undefined;
      expect(innerCause).toBeInstanceOf(Error);
      expect(innerCause?.message).toContain("Decision model request failed");
      expect(innerCause?.code).toBe("network_error");
      expect(innerCause?.message).not.toContain("sk-secret-key-9999");
    } finally {
      await store.close();
    }
  });
});

describe("Round 2 review regressions (Fable #1/#2/#4, Astra #1/#4/#5/#6/#7/#8/#9/#10/#11/#12/#13)", () => {
  test("Fable #1: unblock-memory sync(embed:false) -> purge -> embed() reuses prefix chunks (<=2 embeds) and retraction deletes 100%", async () => {
    const dir = await makeTempDir("unblock-memory-flow");
    const model = "hf:test/um-flow-model.gguf";
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: {
        models: { embed: model },
        collections: { sessions: { projected: true } },
      },
    });
    const { llm, stats } = createCountingFakeLlm(model, 8);
    store.internal.llm = llm;

    try {
      // Initial sync without embed, then separate embed().
      await store.syncProjectedCollection(
        "sessions",
        [{ path: "session-001.md", content: buildTranscript(300) }],
        { embed: false },
      );
      const initial = await store.embed({ chunkStrategy: "semantic" });
      expect(initial.complete).toBe(true);
      expect(initial.chunksEmbedded).toBe(300);

      // Append 1 turn via sync(embed:false) -> explicit purge -> separate embed().
      stats.embedCalls = 0;
      stats.batchTexts = 0;
      await store.syncProjectedCollection(
        "sessions",
        [{ path: "session-001.md", content: buildTranscript(301) }],
        { embed: false },
      );
      store.internal.cleanupOrphanedVectors();
      store.internal.cleanupOrphanedContent();

      const appended = await store.embed({ chunkStrategy: "semantic" });
      expect(appended.complete).toBe(true);
      expect(appended.chunksEmbedded).toBe(301);
      expect(appended.chunksReused).toBeGreaterThanOrEqual(299);
      expect(stats.embedCalls + stats.batchTexts).toBeLessThanOrEqual(2);
      // Obsolete Turn-300 chunk was purged after commit, leaving exactly 301 cached inputs.
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM embedding_inputs").get()).toEqual({ n: 301 });

      // Retracting + purging leaves ZERO cached vectors.
      await store.syncProjectedCollection("sessions", [], { embed: false });
      store.internal.cleanupOrphanedVectors();
      store.internal.cleanupOrphanedContent();
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM embedding_inputs").get()).toEqual({ n: 0 });
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM document_embedding_inputs").get()).toEqual({ n: 0 });
    } finally {
      await store.close();
    }
  });

  test("Astra #1: mid-batch retraction does not leave orphaned embedding_inputs rows", async () => {
    const dir = await makeTempDir("mid-batch-retract");
    const model = "hf:test/retract-race.gguf";
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: {
        models: { embed: model },
        collections: { sessions: { projected: true } },
      },
    });

    store.internal.llm = Object.assign(new LlamaCpp({ embedModel: model, inactivityTimeoutMs: 0 }), {
      async tokenize(text: string) {
        return new Array(Math.max(1, Math.ceil(text.length / 4))).fill(1);
      },
      async embed(text: string) {
        return { embedding: deterministicVec(text, 4), model };
      },
      async embedBatch(texts: string[]) {
        // Simulate a concurrent retraction while model inference is in flight.
        await store.retractDocument("sessions", "ephemeral.md");
        return texts.map(t => ({ embedding: deterministicVec(t, 4), model }));
      },
    });

    try {
      await store.upsertDocument("sessions", "ephemeral.md", "# Secret\n\nSensitive text retracted mid-embed.");
      await store.embed();

      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM content_vectors").get()).toEqual({ n: 0 });
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM embedding_inputs").get()).toEqual({ n: 0 });
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM document_embedding_inputs").get()).toEqual({ n: 0 });
    } finally {
      await store.close();
    }
  });

  test("Astra #10: scoped clearAllEmbeddings purges retracted (inactive) docs' cache entries without touching other collections", async () => {
    const dir = await makeTempDir("scoped-clear-inactive");
    const model = "hf:test/scoped-clear.gguf";
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: {
        models: { embed: model },
        collections: {
          alpha: { projected: true },
          beta: { projected: true },
        },
      },
    });
    const { llm } = createCountingFakeLlm(model, 4);
    store.internal.llm = llm;

    try {
      await store.upsertDocument("alpha", "retracted.md", "# Alpha\n\nAlpha exclusive retracted doc.");
      await store.upsertDocument("beta", "live.md", "# Beta\n\nBeta live doc.");
      await store.embed();
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM embedding_inputs").get()).toEqual({ n: 2 });

      // Retract alpha doc without running cleanup (leaves active=0 row in documents).
      await store.retractDocument("alpha", "retracted.md");

      // Scoped clear on alpha must still release the inactive alpha doc's cache entry,
      // while keeping beta's cached vector intact.
      clearAllEmbeddings(store.internal.db, "alpha");
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM embedding_inputs").get()).toEqual({ n: 1 });
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM document_embedding_inputs").get()).toEqual({ n: 1 });
    } finally {
      await store.close();
    }
  });

  test("Astra #6 / Fable #4: syncProjectedCollection throws in default mode on backend_unavailable and reports in report mode", async () => {
    const dir = await makeTempDir("sync-throw-unavail");
    const model = "hf:test/sync-unavail.gguf";
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: {
        models: { embed: model },
        collections: { sessions: { projected: true } },
      },
    });
    store.internal.llm = Object.assign(new LlamaCpp({ embedModel: model, inactivityTimeoutMs: 0 }), {
      async tokenize(text: string) {
        return new Array(Math.max(1, Math.ceil(text.length / 4))).fill(1);
      },
      async embed() {
        throw new EmbedError("backend_unavailable", "model server unreachable");
      },
      async embedBatch() {
        throw new EmbedError("backend_unavailable", "model server unreachable");
      },
    });

    try {
      await expect(
        store.syncProjectedCollection(
          "sessions",
          [{ path: "doc.md", content: "# Doc\n\nBody text." }],
          { embed: true },
        ),
      ).rejects.toThrow(/backend_unavailable/);

      const reported = await store.syncProjectedCollection(
        "sessions",
        [{ path: "doc.md", content: "# Doc\n\nBody text." }],
        { embed: true, onEmbedFailure: "report" },
      );
      expect(reported.embedResult?.complete).toBe(false);
      expect(reported.embedResult?.stopReason).toBe("backend_unavailable");
    } finally {
      await store.close();
    }
  });

  test("Astra #13: QMD_EMBED_CHUNK_RETRIES=1 performs 1 retry (2 total attempts) and 0 performs 0 retries (1 attempt)", async () => {
    const dir = await makeTempDir("chunk-retries");
    const model = "hf:test/retries-model.gguf";
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: {
        models: { embed: model },
        collections: { docs: { projected: true } },
      },
    });
    store.internal.llm = Object.assign(new LlamaCpp({ embedModel: model, inactivityTimeoutMs: 0 }), {
      async tokenize(text: string) {
        return new Array(Math.max(1, Math.ceil(text.length / 4))).fill(1);
      },
      async embed(text: string) {
        if (text.includes("dimension probe")) {
          return { embedding: deterministicVec(text, 4), model };
        }
        return null;
      },
      async embedBatch(texts: string[]) {
        return texts.map(() => null);
      },
    });

    try {
      await store.upsertDocument("docs", "fail.md", "# Fail\n\nAlways fails embedding.");

      const res1 = await withTempEnv({ QMD_EMBED_CHUNK_RETRIES: "1" }, () => store.embed());
      expect(res1.errors).toBe(1);
      expect(res1.failures?.[0]?.attempts).toBe(2);

      const res0 = await withTempEnv({ QMD_EMBED_CHUNK_RETRIES: "0" }, () => store.embed());
      expect(res0.errors).toBe(1);
      expect(res0.failures?.[0]?.attempts).toBe(1);
    } finally {
      await store.close();
    }
  });

  test("Astra #9: long heading (>200 words) respects dynamic per-document token budget without overflow", async () => {
    const dir = await makeTempDir("long-heading-budget");
    const model = "hf:test/long-heading.gguf";
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: {
        models: { embed: model },
        collections: { docs: { projected: true } },
      },
    });

    const formattedTokenCounts: number[] = [];
    const wordTokenize = (text: string) => text.trim().split(/\s+/).filter(Boolean).map((_, i) => i + 1);
    store.internal.llm = Object.assign(new LlamaCpp({ embedModel: model, inactivityTimeoutMs: 0 }), {
      async getEmbedModelIdentity() {
        return { modelId: model, maxInputTokens: 320 };
      },
      async tokenize(text: string) {
        return wordTokenize(text);
      },
      async detokenize(tokens: readonly number[]) {
        return tokens.map(() => "w").join(" ");
      },
      async embed(text: string) {
        return { embedding: deterministicVec(text, 4), model };
      },
      async embedBatch(texts: string[]) {
        for (const t of texts) formattedTokenCounts.push(wordTokenize(t).length);
        return texts.map(t => ({ embedding: deterministicVec(t, 4), model }));
      },
    });

    try {
      const longHeading = Array.from({ length: 210 }, (_, i) => `headingword${i}`).join(" ");
      const bodyParagraphs = Array.from(
        { length: 20 },
        (_, i) => `Paragraph ${i} adds fifteen distinct words to exceed the remaining per chunk budget cleanly.`,
      ).join("\n\n");
      await store.upsertDocument("docs", "long-title.md", `# ${longHeading}\n\n${bodyParagraphs}`);

      const res = await store.embed();
      expect(res.complete).toBe(true);
      expect(res.chunksEmbedded).toBeGreaterThan(2);
      // Every formatted chunk (including the 210-word title!) stays within maxInputTokens=320.
      expect(Math.max(...formattedTokenCounts)).toBeLessThanOrEqual(320);
    } finally {
      await store.close();
    }
  });

  test("Astra #11: forced semantic embed preserves boundary-atom cache entries after deferred force clear", async () => {
    const dir = await makeTempDir("force-semantic-atoms");
    const model = "hf:test/force-sem-atoms.gguf";
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: {
        models: { embed: model },
        collections: { notes: { projected: true } },
      },
    });
    const { llm, stats } = createCountingFakeLlm(model, 8);
    store.internal.llm = llm;

    const makeDoc = (count: number) =>
      Array.from(
        { length: count },
        (_, i) => `Paragraph ${i + 1}: detailed engineering discussion about module ${i + 1} with enough words to exceed semantic minTokens.`,
      ).join("\n\n");

    try {
      await store.upsertDocument("notes", "design.md", makeDoc(12));
      const forced = await store.embed({ force: true, chunkStrategy: "semantic" });
      expect(forced.complete).toBe(true);
      const forcedCalls = stats.embedCalls + stats.batchTexts;
      expect(forcedCalls).toBeGreaterThan(12);

      // Appending one paragraph must reuse the buffered boundary-atom vectors that survived the force clear.
      stats.embedCalls = 0;
      stats.batchTexts = 0;
      await store.upsertDocument("notes", "design.md", makeDoc(13));
      const appended = await store.embed({ chunkStrategy: "semantic" });
      expect(appended.complete).toBe(true);
      expect(stats.embedCalls + stats.batchTexts).toBeLessThan(forcedCalls / 2);
    } finally {
      await store.close();
    }
  });

  test("Astra #8 & #5: model_mismatch rejects even on 100% cache hit, and failed forced rebuild preserves existing vectors", async () => {
    const dir = await makeTempDir("mismatch-and-failed-force");
    const loadedModel = "hf:test/loaded-v1.gguf";
    const wrongModel = "hf:test/wrong-v2.gguf";
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: {
        models: { embed: loadedModel },
        collections: { docs: { projected: true } },
      },
    });
    const { llm } = createCountingFakeLlm(loadedModel, 4);
    store.internal.llm = Object.assign(llm, {
      async getEmbedModelIdentity() {
        return { modelId: loadedModel, maxInputTokens: 2048 };
      },
    });

    try {
      // Seed valid vectors with loadedModel.
      await store.upsertDocument("docs", "alpha.md", "# Alpha\n\nStable indexed content.");
      const first = await store.embed();
      expect(first.complete).toBe(true);
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM content_vectors").get()).toEqual({ n: 1 });

      // Astra #8: requesting a different model rejects with model_mismatch BEFORE consulting cache.
      let mismatchErr: unknown;
      try {
        await store.embed({ model: wrongModel, force: true });
      } catch (err) {
        mismatchErr = err;
      }
      expect(isEmbedError(mismatchErr)).toBe(true);
      expect(isEmbedError(mismatchErr) ? mismatchErr.code : null).toBe("model_mismatch");
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM content_vectors").get()).toEqual({ n: 1 });

      // Astra #5: forced rebuild where EVERY doc fails preparation must NOT wipe existing vectors or strategy.
      store.internal.llm = Object.assign(new LlamaCpp({ embedModel: loadedModel, inactivityTimeoutMs: 0 }), {
        async getEmbedModelIdentity() {
          return { modelId: loadedModel, maxInputTokens: 2048 };
        },
        async tokenize() {
          throw new EmbedError("input_rejected", "poison tokenizer failure");
        },
        async embed(text: string) {
          return { embedding: deterministicVec(text, 4), model: loadedModel };
        },
        async embedBatch(texts: string[]) {
          return texts.map(t => ({ embedding: deterministicVec(t, 4), model: loadedModel }));
        },
      });

      const failedForce = await store.embed({ force: true, chunkStrategy: "auto" });
      expect(failedForce.complete).toBe(false);
      expect(failedForce.docsFailed).toBe(1);
      expect(failedForce.docsEmbedded).toBe(0);
      // Existing vectors and chunk strategy remain completely intact!
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM content_vectors").get()).toEqual({ n: 1 });
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM vectors_vec").get()).toEqual({ n: 1 });
    } finally {
      await store.close();
    }
  });
});

describe("Round 3 review regressions (Fable #1, Astra #1/#2/#4)", () => {
  test("Fable #1: editing doc A to identical content as already-embedded doc B drops A's stale cached vectors", async () => {
    const dir = await makeTempDir("edit-to-existing-hash");
    const model = "hf:test/r3-fable1.gguf";
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: {
        models: { embed: model },
        collections: { sessions: { projected: true } },
      },
    });
    const { llm } = createCountingFakeLlm(model, 4);
    store.internal.llm = llm;

    try {
      const sharedPlaceholder = "# Redacted\n\n[redacted placeholder]";
      await store.syncProjectedCollection(
        "sessions",
        [
          { path: "doc-a.md", content: "# Secret A\n\nSensitive transcript content unique to A." },
          { path: "doc-b.md", content: sharedPlaceholder },
        ],
        { embed: true },
      );
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM embedding_inputs").get()).toEqual({ n: 2 });

      // Redact doc-a to the exact same content as already-embedded doc-b.
      await store.syncProjectedCollection(
        "sessions",
        [
          { path: "doc-a.md", content: sharedPlaceholder },
          { path: "doc-b.md", content: sharedPlaceholder },
        ],
        { embed: false },
      );
      store.internal.cleanupOrphanedVectors();
      store.internal.cleanupOrphanedContent();

      // Only doc-b's placeholder vector remains — zero stale doc-a vectors!
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM embedding_inputs").get()).toEqual({ n: 1 });
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM document_embedding_inputs").get()).toEqual({ n: 1 });
    } finally {
      await store.close();
    }
  });

  test.each(["regex", "semantic"] as const)(
    "Astra #1: editing doc A to empty string ('') purges all cached vectors (%s)",
    async (strategy) => {
      const dir = await makeTempDir(`empty-replace-${strategy}`);
      const model = `hf:test/r3-empty-${strategy}.gguf`;
      const store = await createStore({
        dbPath: join(dir, "index.sqlite"),
        config: {
          models: { embed: model },
          collections: { sessions: { projected: true } },
        },
      });
      const { llm } = createCountingFakeLlm(model, 4);
      store.internal.llm = llm;

      try {
        await store.syncProjectedCollection(
          "sessions",
          [{ path: "doc-a.md", content: "# Secret\n\nSensitive content to clear." }],
          { embed: true, chunkStrategy: strategy },
        );
        expect(
          (store.internal.db.prepare("SELECT COUNT(*) AS n FROM embedding_inputs").get() as { n: number }).n,
        ).toBeGreaterThan(0);

        // Replace doc-a with "" (zero chunks) and embed.
        await store.syncProjectedCollection(
          "sessions",
          [{ path: "doc-a.md", content: "" }],
          { embed: true, chunkStrategy: strategy },
        );
        expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM embedding_inputs").get()).toEqual({ n: 0 });
        expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM document_embedding_inputs").get()).toEqual({ n: 0 });
      } finally {
        await store.close();
      }
    },
  );

  test("Astra #2: forced rebuild where dimension probe succeeds but every doc fails inference preserves existing vectors and strategy", async () => {
    const dir = await makeTempDir("force-probe-ok-infer-fail");
    const model = "hf:test/r3-force-fail.gguf";
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: {
        models: { embed: model },
        collections: { docs: { projected: true } },
      },
    });
    const { llm } = createCountingFakeLlm(model, 4);
    store.internal.llm = llm;

    try {
      await store.upsertDocument("docs", "alpha.md", "# Alpha\n\nHealthy indexed document.");
      const initial = await store.embed({ chunkStrategy: "semantic" });
      expect(initial.complete).toBe(true);
      const beforeCv = store.internal.db.prepare("SELECT hash, seq, model FROM content_vectors").all();
      const beforeVec = store.internal.db.prepare("SELECT hash_seq FROM vectors_vec").all();
      expect(beforeCv).toHaveLength(1);

      // Swap in an LLM where dimension probe succeeds, but every document chunk fails inference.
      store.internal.llm = Object.assign(new LlamaCpp({ embedModel: model, inactivityTimeoutMs: 0 }), {
        async tokenize(text: string) {
          return new Array(Math.max(1, Math.ceil(text.length / 4))).fill(1);
        },
        async embed(text: string) {
          if (text.includes("dimension probe")) {
            return { embedding: deterministicVec(text, 4), model };
          }
          throw new EmbedError("input_rejected", "chunk inference rejected");
        },
        async embedBatch() {
          throw new EmbedError("input_rejected", "batch inference rejected");
        },
      });

      const failedForce = await withTempEnv({ QMD_EMBED_CHUNK_RETRIES: "0" }, () =>
        store.embed({ force: true, chunkStrategy: "auto" }),
      );
      expect(failedForce.complete).toBe(false);
      expect(failedForce.docsFailed).toBe(1);
      expect(failedForce.docsEmbedded).toBe(0);

      // Existing vectors AND persisted strategy ("semantic") MUST survive 100% intact.
      expect(store.internal.db.prepare("SELECT hash, seq, model FROM content_vectors").all()).toEqual(beforeCv);
      expect(store.internal.db.prepare("SELECT hash_seq FROM vectors_vec").all()).toEqual(beforeVec);
      expect(
        store.internal.db.prepare("SELECT value FROM store_config WHERE key = 'embedding_chunk_strategy'").get(),
      ).toEqual({ value: "semantic" });
    } finally {
      await store.close();
    }
  });

  test("Astra #4: oversized heading on a 64-token model is capped so every submitted input stays <= 64 tokens", async () => {
    const dir = await makeTempDir("oversized-heading-64");
    const model = "hf:test/r3-64tok.gguf";
    const store = await createStore({
      dbPath: join(dir, "index.sqlite"),
      config: {
        models: { embed: model },
        collections: { docs: { projected: true } },
      },
    });

    const submittedTokenCounts: number[] = [];
    const submittedTexts: string[] = [];
    // 1 token per character (worst-case density for testing 80+ char headings + speaker headers on a 64-token model).
    const charTokenize = (text: string) => Array.from(text, (_, i) => i + 1);
    store.internal.llm = Object.assign(new LlamaCpp({ embedModel: model, inactivityTimeoutMs: 0 }), {
      async getEmbedModelIdentity() {
        return { modelId: model, maxInputTokens: 64 };
      },
      async tokenize(text: string) {
        return charTokenize(text);
      },
      async detokenize(tokens: readonly number[]) {
        return "x".repeat(tokens.length);
      },
      async embed(text: string) {
        return { embedding: deterministicVec(text, 4), model };
      },
      async embedBatch(texts: string[]) {
        for (const t of texts) {
          submittedTexts.push(t);
          submittedTokenCounts.push(charTokenize(t).length);
        }
        return texts.map(t => ({ embedding: deterministicVec(t, 4), model }));
      },
    });

    try {
      const hugeHeading = "H".repeat(120);
      const longSpeaker = "S".repeat(40);
      const body = `**Speaker: "${longSpeaker}"**\nAlpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi.\n\n**Speaker: "${longSpeaker}"**\nSecond turn content with more text to trigger semantic boundary atoms.`;
      await store.upsertDocument("docs", "huge-heading.md", `# ${hugeHeading}\n\n${body}`);

      const res = await store.embed({ chunkStrategy: "semantic" });
      expect(res.complete).toBe(true);
      expect(submittedTokenCounts.length).toBeGreaterThan(1);
      expect(submittedTexts.some(t => t.includes('**Speaker: "'))).toBe(true);
      expect(Math.max(...submittedTokenCounts)).toBeLessThanOrEqual(60);
    } finally {
      await store.close();
    }
  });
});
