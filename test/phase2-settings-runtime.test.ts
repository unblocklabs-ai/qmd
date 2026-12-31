import { afterEach, describe, expect, test, vi } from "vitest";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { createDecisionClient, DecisionError, type DecisionClient } from "@unblocklabs/decisions";
import { EmbedError, QmdError, isEmbedError } from "../src/errors.js";
import {
  DEFAULT_DENSE_SCOPE_THRESHOLD,
  DEFAULT_EMBED_MAX_DURATION_MS,
  DEFAULT_SUGGESTION_BUDGET,
  REGISTERED_QMD_ENV_VARS,
  isLlmDisabled,
  isStrictCiEnv,
  resolveChangeDetection,
  resolveDenseScopeThreshold,
  resolveEmbedChunkRetries,
  resolveEmbedCommitGroup,
  resolveEmbedMaxDurationMs,
  resolveQueryTimeoutMs,
  resolveSetting,
  resolveSqliteBusyTimeoutMs,
  resolveSqliteSynchronous,
  resolveSuggestionBudget,
} from "../src/settings.js";
import { EmbeddingContextPool } from "../src/embedding/pool.js";
import {
  LlamaCpp,
  canUnloadLLM,
  classifyEmbedError,
  setNodeLlamaCppModuleForTest,
  withLLMSessionForLlm,
} from "../src/llm.js";
import { judgeQueryExcerpt } from "../src/decision-query.js";

type ContextRecord = {
  id: number;
  threads: number;
  disposed: boolean;
  getEmbeddingFor: ReturnType<typeof vi.fn>;
  dispose: ReturnType<typeof vi.fn>;
};

function installBudgetedFakeRuntime(options: {
  cpuMathCores?: number;
  gpu?: string | false;
  trainContextSize?: number;
  onEmbed?: (ctxId: number, input: string | readonly number[]) => Promise<{ vector: Float32Array }>;
} = {}) {
  const cpuMathCores = options.cpuMathCores ?? 12;
  const gpu = options.gpu ?? false;
  const trainContextSize = options.trainContextSize ?? 2048;
  const contexts: ContextRecord[] = [];
  const createEmbeddingContext = vi.fn(async (ctxOpts: { contextSize?: number; threads?: number } = {}) => {
    const id = contexts.length;
    const record: ContextRecord = {
      id,
      threads: ctxOpts.threads ?? 0,
      disposed: false,
      getEmbeddingFor: vi.fn(async (input: string | readonly number[]) => {
        if (options.onEmbed) {
          return await options.onEmbed(id, input);
        }
        const length = typeof input === "string" ? input.length : input.length;
        return { vector: new Float32Array([id, length]) };
      }),
      dispose: vi.fn(async () => {
        record.disposed = true;
      }),
    };
    contexts.push(record);
    return record;
  });

  setNodeLlamaCppModuleForTest({
    LlamaLogLevel: { error: "error" },
    resolveModelFile: vi.fn(async () => "/tmp/nonexistent-phase2-model.gguf"),
    LlamaChatSession: vi.fn() as never,
    getLlama: vi.fn(async () => ({
      gpu,
      cpuMathCores,
      getVramState: vi.fn(async () => ({ total: 8 * 1024 ** 3, used: 1024 ** 3, free: 7 * 1024 ** 3 })),
      loadModel: vi.fn(async () => ({
        trainContextSize,
        tokenize: (text: string) => Array.from(text, (_, i) => i + 1),
        detokenize: (tokens: readonly number[]) => tokens.map(() => "x").join(""),
        createEmbeddingContext,
        dispose: vi.fn(async () => {}),
      })),
      dispose: vi.fn(async () => {}),
    })) as never,
  });

  return { contexts, createEmbeddingContext };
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

afterEach(() => {
  vi.restoreAllMocks();
  setNodeLlamaCppModuleForTest(null);
});

describe("P7 SettingsRegistry & Error primitives", () => {
  test("resolves call > store > env > default and supports 0 = unlimited for duration/caps (F8)", () => {
    expect(resolveEmbedMaxDurationMs({ env: {} })).toBe(DEFAULT_EMBED_MAX_DURATION_MS);
    expect(resolveEmbedMaxDurationMs({ env: { QMD_EMBED_MAX_DURATION_MS: "0" } })).toBe(0);
    expect(resolveEmbedMaxDurationMs({
      store: 5_000,
      env: { QMD_EMBED_MAX_DURATION_MS: "9000" },
    })).toBe(5_000);
    expect(resolveEmbedMaxDurationMs({
      call: 0,
      store: 5_000,
      env: { QMD_EMBED_MAX_DURATION_MS: "9000" },
    })).toBe(0);

    expect(resolveEmbedCommitGroup({ env: {} })).toBe(32);
    expect(resolveEmbedCommitGroup({ env: { QMD_EMBED_COMMIT_GROUP: "64" } })).toBe(64);
    expect(resolveEmbedChunkRetries({ env: { QMD_EMBED_CHUNK_RETRIES: "0" } })).toBe(0);
    expect(resolveSetting("embed.cacheMaxEntries", { env: {} })).toBe(0);
    expect(resolveQueryTimeoutMs({ env: { QMD_QUERY_TIMEOUT_MS: "0" } })).toBe(0);
    expect(resolveSqliteSynchronous({ env: {} })).toBe("NORMAL");
    expect(resolveSqliteSynchronous({ env: { QMD_SQLITE_SYNCHRONOUS: "full" } })).toBe("FULL");

    // Phase 3 tunable retrieval & indexing settings (no arbitrary hardcoded caps).
    expect(resolveDenseScopeThreshold({ env: {} })).toBe(DEFAULT_DENSE_SCOPE_THRESHOLD);
    expect(resolveDenseScopeThreshold({ env: { QMD_DENSE_SCOPE_THRESHOLD: "0.5" } })).toBe(0.5);
    expect(resolveDenseScopeThreshold({ env: { QMD_DENSE_SCOPE_THRESHOLD: "0" } })).toBe(0);
    expect(resolveDenseScopeThreshold({ env: { QMD_DENSE_SCOPE_THRESHOLD: "-0.2" } })).toBe(0);
    expect(resolveDenseScopeThreshold({ env: { QMD_DENSE_SCOPE_THRESHOLD: "1.8" } })).toBe(1);
    expect(resolveDenseScopeThreshold({ call: 1.5, env: { QMD_DENSE_SCOPE_THRESHOLD: "0.2" } })).toBe(1);
    expect(resolveDenseScopeThreshold({ env: { QMD_DENSE_SCOPE_THRESHOLD: "not-a-number" } })).toBe(
      DEFAULT_DENSE_SCOPE_THRESHOLD,
    );

    expect(resolveChangeDetection({ env: {} })).toBe("stat");
    expect(resolveChangeDetection({ env: { QMD_CHANGE_DETECTION: "HASH" } })).toBe("hash");
    expect(resolveChangeDetection({ call: "stat", env: { QMD_CHANGE_DETECTION: "hash" } })).toBe("stat");
    expect(resolveChangeDetection({ env: { QMD_CHANGE_DETECTION: "invalid" } })).toBe("stat");

    expect(resolveSuggestionBudget({ env: {} })).toBe(DEFAULT_SUGGESTION_BUDGET);
    expect(resolveSuggestionBudget({ env: { QMD_SUGGESTION_BUDGET: "0" } })).toBe(0);
    expect(resolveSuggestionBudget({ env: { QMD_SUGGESTION_BUDGET: "2500" } })).toBe(2500);
    expect(resolveSuggestionBudget({ call: 0, store: 500, env: { QMD_SUGGESTION_BUDGET: "2500" } })).toBe(0);

    // Primary and legacy SQLite busy timeout env vars both resolve, with 0 = fail-fast.
    expect(resolveSqliteBusyTimeoutMs({ env: {} })).toBe(120_000);
    expect(resolveSqliteBusyTimeoutMs({ env: { QMD_SQLITE_BUSY_TIMEOUT: "0" } })).toBe(0);
    expect(resolveSqliteBusyTimeoutMs({
      env: { QMD_SQLITE_BUSY_TIMEOUT_MS: "45000", QMD_SQLITE_BUSY_TIMEOUT: "1000" },
    })).toBe(45_000);
  });

  test("strict CI parsing never disables LLM on CI=false or CI=0 (#22)", () => {
    expect(isStrictCiEnv({ CI: "true" })).toBe(true);
    expect(isStrictCiEnv({ CI: "TRUE" })).toBe(true);
    expect(isStrictCiEnv({ CI: "1" })).toBe(true);
    expect(isStrictCiEnv({ CI: "false" })).toBe(false);
    expect(isStrictCiEnv({ CI: "0" })).toBe(false);
    expect(isStrictCiEnv({ CI: "" })).toBe(false);
    expect(isStrictCiEnv({})).toBe(false);

    expect(isLlmDisabled({ env: { CI: "false" } })).toBe(false);
    expect(isLlmDisabled({ env: { CI: "0" } })).toBe(false);
    expect(isLlmDisabled({ env: { CI: "true" } })).toBe(true);
    expect(isLlmDisabled({ env: { QMD_DISABLE_LLM: "true", CI: "false" } })).toBe(true);
    expect(isLlmDisabled({ env: { QMD_DISABLE_LLM: "false", CI: "true" } })).toBe(false);
  });

  test("every QMD_* environment variable documented in README.md and CHANGELOG.md is registered in settings.ts", () => {
    const repoRoot = resolve(import.meta.dirname, "..");
    const docs = [
      readFileSync(resolve(repoRoot, "README.md"), "utf-8"),
      readFileSync(resolve(repoRoot, "CHANGELOG.md"), "utf-8"),
    ].join("\n");
    const documented = [...new Set(docs.match(/\bQMD_[A-Z0-9_]+\b/g) ?? [])].sort();
    const unregistered = documented.filter((name) => !REGISTERED_QMD_ENV_VARS.has(name));
    expect(documented.length).toBeGreaterThan(0);
    expect(unregistered).toEqual([]);
  });

  test("QmdError and EmbedError preserve code, cause, and type guard", () => {
    const rootCause = new Error("native failure");
    const err = new EmbedError("backend_unavailable", "embed failed", { cause: rootCause });
    expect(err).toBeInstanceOf(Error);
    expect(err).toBeInstanceOf(QmdError);
    expect(err).toBeInstanceOf(EmbedError);
    expect(isEmbedError(err)).toBe(true);
    expect(isEmbedError(new QmdError("other", "not embed"))).toBe(false);
    expect(err.code).toBe("backend_unavailable");
    expect(err.cause).toBe(rootCause);
  });
});

describe("P2 EmbeddingRuntime pool, work-stealing, model identity, and typed errors", () => {
  test("#1: tokenize() creates 0 contexts and subsequent embedBatch() scales to parallelism=3", async () => {
    await withTempEnv({ QMD_EMBED_PARALLELISM: "3", CI: "false", QMD_DISABLE_LLM: undefined }, async () => {
      const fake = installBudgetedFakeRuntime({ cpuMathCores: 12, gpu: false });
      const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
      try {
        const tokens = await llm.tokenize("hello world");
        expect(tokens.length).toBe("hello world".length);
        const text = await llm.detokenize(tokens);
        expect(text.length).toBe(tokens.length);
        expect(fake.createEmbeddingContext).toHaveBeenCalledTimes(0);

        const embeddings = await llm.embedBatch(["alpha", "beta", "gamma"]);
        expect(embeddings).toHaveLength(3);
        expect(fake.createEmbeddingContext).toHaveBeenCalledTimes(3);
        const active = fake.contexts.filter((ctx) => !ctx.disposed);
        expect(active).toHaveLength(3);
        expect(active.map((ctx) => ctx.threads)).toEqual([4, 4, 4]);
      } finally {
        await llm.dispose();
      }
    });
  });

  test("#1 CPU thread budget: embed() -> embedBatch() with default idleEmbeddingContexts replaces solo all-core context without oversubscription", async () => {
    await withTempEnv({ QMD_EMBED_PARALLELISM: "3", CI: "false", QMD_DISABLE_LLM: undefined }, async () => {
      const fake = installBudgetedFakeRuntime({ cpuMathCores: 12, gpu: false });
      const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
      try {
        const solo = await llm.embed("dimension probe");
        expect(solo).not.toBeNull();
        expect(fake.createEmbeddingContext).toHaveBeenCalledTimes(1);
        expect(fake.contexts[0]!.threads).toBe(12);
        expect(fake.contexts[0]!.disposed).toBe(false);

        const batch = await llm.embedBatch(["one", "two", "three", "four"]);
        expect(batch).toHaveLength(4);
        expect(batch.every((r) => r !== null)).toBe(true);

        // Solo 12-thread context must have been disposed before creating 3 homogeneous 4-thread contexts.
        expect(fake.contexts[0]!.disposed).toBe(true);
        const active = fake.contexts.filter((ctx) => !ctx.disposed);
        expect(active).toHaveLength(3);
        expect(active.map((ctx) => ctx.threads)).toEqual([4, 4, 4]);
        const activeThreadSum = active.reduce((sum, ctx) => sum + ctx.threads, 0);
        expect(activeThreadSum).toBeLessThanOrEqual(12);
      } finally {
        await llm.dispose();
      }
    });
  });

  test("B1 work-stealing queue preserves exact output ordering when one worker is slower", async () => {
    await withTempEnv({ QMD_EMBED_PARALLELISM: "3", CI: "false", QMD_DISABLE_LLM: undefined }, async () => {
      const itemsHandledByWorker = new Map<number, number>();
      installBudgetedFakeRuntime({
        cpuMathCores: 12,
        gpu: false,
        onEmbed: async (ctxId, input) => {
          itemsHandledByWorker.set(ctxId, (itemsHandledByWorker.get(ctxId) ?? 0) + 1);
          const text = String(input);
          // Worker 0 is significantly slower so workers 1 and 2 steal remaining items.
          await new Promise((resolve) => setTimeout(resolve, ctxId === 0 ? 45 : 2));
          const index = Number(text.replace("doc-", ""));
          return { vector: new Float32Array([index, index * 10]) };
        },
      });
      const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
      try {
        const inputs = Array.from({ length: 12 }, (_, i) => `doc-${i}`);
        const results = await llm.embedBatch(inputs);
        expect(results).toHaveLength(12);
        for (let i = 0; i < inputs.length; i++) {
          expect(results[i]?.embedding).toEqual([i, i * 10]);
        }
        // Fast workers must have stolen more items than the slow worker.
        const slowCount = itemsHandledByWorker.get(0) ?? 0;
        const fastCount = (itemsHandledByWorker.get(1) ?? 0) + (itemsHandledByWorker.get(2) ?? 0);
        expect(fastCount).toBeGreaterThan(slowCount * 2);
      } finally {
        await llm.dispose();
      }
    });
  });

  test("#10 & F11: model identity exposes clamped maxInputTokens without allocating contexts and rejects model_mismatch", async () => {
    await withTempEnv({ QMD_EMBED_CONTEXT_SIZE: "2048", CI: "false", QMD_DISABLE_LLM: undefined }, async () => {
      const fake = installBudgetedFakeRuntime({ trainContextSize: 512 });
      const loadedModel = "hf:test/embed-512.gguf";
      const llm = new LlamaCpp({ embedModel: loadedModel, inactivityTimeoutMs: 0 });
      try {
        const identity = await llm.getEmbedModelIdentity();
        expect(identity).toEqual({ modelId: loadedModel, maxInputTokens: 512 });
        expect(fake.createEmbeddingContext).toHaveBeenCalledTimes(0);

        const assertModelMismatch = async (run: () => Promise<unknown>) => {
          let caught: unknown;
          try {
            await run();
          } catch (err) {
            caught = err;
          }
          expect(isEmbedError(caught)).toBe(true);
          expect((caught as EmbedError).code).toBe("model_mismatch");
        };

        await assertModelMismatch(() => llm.embed("hello", { model: "hf:other/model.gguf" }));
        await assertModelMismatch(() => llm.embedStrict("hello", { model: "hf:other/model.gguf" }));
        await assertModelMismatch(() => llm.embedBatch(["hello"], { model: "hf:other/model.gguf" }));

        // Matching model with harmless surrounding whitespace succeeds and reports canonical loaded modelId.
        const ok = await llm.embed("hello", { model: `  ${loadedModel}  ` });
        expect(ok?.model).toBe(loadedModel);
      } finally {
        await llm.dispose();
      }
    });
  });

  test("#1 atomic solo lease: concurrent cold embedStrict() + embedBatch() never disposes solo context mid-eval", async () => {
    await withTempEnv({ QMD_EMBED_PARALLELISM: "3", CI: "false", QMD_DISABLE_LLM: undefined }, async () => {
      let soloStartedResolve: (() => void) | undefined;
      const soloStarted = new Promise<void>((resolve) => {
        soloStartedResolve = resolve;
      });
      let releaseSolo: (() => void) | undefined;
      const soloGate = new Promise<void>((resolve) => {
        releaseSolo = resolve;
      });
      let soloDisposedDuringEval = false;
      let soloFinishedBeforeDispose = false;
      let soloFinished = false;

      const fake = installBudgetedFakeRuntime({
        cpuMathCores: 12,
        gpu: false,
        onEmbed: async (ctxId, input) => {
          const text = String(input);
          if (text === "solo-call") {
            soloStartedResolve?.();
            await soloGate;
            if (fake.contexts[ctxId]?.disposed) {
              soloDisposedDuringEval = true;
            }
            soloFinished = true;
            return { vector: new Float32Array([ctxId, 999]) };
          }
          if (fake.contexts[ctxId]?.disposed) {
            throw new Error(`context ${ctxId} used after dispose`);
          }
          return { vector: new Float32Array([ctxId, text.length]) };
        },
      });
      const baseCreate = fake.createEmbeddingContext.getMockImplementation()!;
      fake.createEmbeddingContext.mockImplementation(async (...args: unknown[]) => {
        // Yield briefly so concurrent embedBatch() queues on scalePromise before create resolves.
        await new Promise((resolve) => setTimeout(resolve, 5));
        const ctx = await baseCreate(...args);
        if (ctx.id === 0) {
          const origDispose = ctx.dispose.getMockImplementation()!;
          ctx.dispose.mockImplementation(async () => {
            soloFinishedBeforeDispose = soloFinished;
            await origDispose();
          });
        }
        return ctx;
      });

      const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
      try {
        // Kick off cold embedStrict() and overlapping embedBatch() on the EXACT same tick
        // so both race through cold context creation and scale-up before getEmbeddingFor runs.
        const soloPromise = llm.embedStrict("solo-call");
        const batchPromise = llm.embedBatch(["a", "b", "c"]);
        await soloStarted;

        // Yield several ticks to give ensurePool() every chance to retire the solo context.
        await new Promise((resolve) => setTimeout(resolve, 20));
        expect(fake.contexts[0]!.disposed).toBe(false);

        releaseSolo?.();
        const [soloRes, batchRes] = await Promise.all([soloPromise, batchPromise]);
        expect(soloDisposedDuringEval).toBe(false);
        expect(soloFinishedBeforeDispose).toBe(true);
        expect(soloRes.embedding).toEqual([0, 999]);
        expect(batchRes).toHaveLength(3);
        expect(batchRes.every((r) => r !== null)).toBe(true);

        // Solo 12-thread context was retired after solo finished, leaving 3 homogeneous 4-thread contexts.
        expect(fake.contexts[0]!.disposed).toBe(true);
        const active = fake.contexts.filter((ctx) => !ctx.disposed);
        expect(active).toHaveLength(3);
        expect(active.map((ctx) => ctx.threads)).toEqual([4, 4, 4]);
      } finally {
        releaseSolo?.();
        await llm.dispose();
      }
    });
  });

  test("#22 & Astra #3: isDisabled() consistently blocks embedStrict, embed, embedBatch, embedBatchDetailed, and getEmbedModelIdentity", async () => {
    const fake = installBudgetedFakeRuntime();

    const assertBackendUnavailable = async (run: () => Promise<unknown>) => {
      let caught: unknown;
      try {
        await run();
      } catch (err) {
        caught = err;
      }
      expect(isEmbedError(caught)).toBe(true);
      expect((caught as EmbedError).code).toBe("backend_unavailable");
    };

    await withTempEnv({ CI: "false", QMD_DISABLE_LLM: undefined }, async () => {
      const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
      try {
        const results = await llm.embedBatch(["works"]);
        expect(results).toHaveLength(1);
        expect(results[0]).not.toBeNull();
      } finally {
        await llm.dispose();
      }
    });

    const contextsBeforeDisabled = fake.createEmbeddingContext.mock.calls.length;
    await withTempEnv({ CI: "true", QMD_DISABLE_LLM: undefined }, async () => {
      const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
      try {
        await assertBackendUnavailable(() => llm.embedStrict("blocked"));
        await assertBackendUnavailable(() => llm.embedBatch(["blocked"]));
        await assertBackendUnavailable(() => llm.embedBatchDetailed(["blocked"]));
        await assertBackendUnavailable(() => llm.getEmbedModelIdentity());
        expect(await llm.embed("blocked")).toBeNull();
        expect(llm.lastEmbedError?.code).toBe("backend_unavailable");
        // No contexts were allocated while disabled.
        expect(fake.createEmbeddingContext.mock.calls.length).toBe(contextsBeforeDisabled);
      } finally {
        await llm.dispose();
      }
    });

    await withTempEnv({ CI: "false", QMD_DISABLE_LLM: "true" }, async () => {
      const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
      try {
        await assertBackendUnavailable(() => llm.embedStrict("blocked"));
        await assertBackendUnavailable(() => llm.embedBatch(["blocked"]));
        await assertBackendUnavailable(() => llm.embedBatchDetailed(["blocked"]));
        expect(await llm.embed("blocked")).toBeNull();
        expect(llm.lastEmbedError?.code).toBe("backend_unavailable");
      } finally {
        await llm.dispose();
      }
    });

    // Unconditional isDisabled() check: disabling LLM AFTER model load still blocks
    // getEmbedModelIdentity(), tokenize(), and detokenize().
    await withTempEnv({ CI: "false", QMD_DISABLE_LLM: undefined }, async () => {
      const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
      try {
        const tokens = await llm.tokenize("loaded");
        expect(tokens.length).toBe(6);
        expect((await llm.getEmbedModelIdentity()).modelId).toBe(llm.embedModelName);

        process.env.QMD_DISABLE_LLM = "true";
        await assertBackendUnavailable(() => llm.getEmbedModelIdentity());
        await assertBackendUnavailable(() => llm.tokenize("blocked"));
        await assertBackendUnavailable(() => llm.detokenize(tokens));
      } finally {
        await llm.dispose();
      }
    });
  });

  test("EmbeddingContextPool.disposeAll generation guard disposes late in-flight contexts instead of storing them", async () => {
    const pool = new EmbeddingContextPool<{ id: number; dispose: ReturnType<typeof vi.fn> }>();
    let releaseCreate: (() => void) | undefined;
    const createGate = new Promise<void>((resolve) => {
      releaseCreate = resolve;
    });
    let createStartedResolve: (() => void) | undefined;
    const createStarted = new Promise<void>((resolve) => {
      createStartedResolve = resolve;
    });
    const created: Array<{ id: number; dispose: ReturnType<typeof vi.fn> }> = [];
    const disposeContext = vi.fn(async (ctx: { id: number; dispose: ReturnType<typeof vi.fn> }) => {
      await ctx.dispose();
    });

    const scalePromise = pool.ensurePool({
      target: 2,
      desiredThreads: 4,
      create: async () => {
        createStartedResolve?.();
        await createGate;
        const ctx = { id: created.length, dispose: vi.fn(async () => {}) };
        created.push(ctx);
        return ctx;
      },
      disposeContext,
    });

    await createStarted;
    await pool.disposeAll(disposeContext);
    releaseCreate?.();

    let caught: unknown;
    try {
      await scalePromise;
    } catch (err) {
      caught = err;
    }
    expect(isEmbedError(caught)).toBe(true);
    expect((caught as EmbedError).code).toBe("backend_unavailable");
    expect(pool.size).toBe(0);
    expect(created).toHaveLength(1);
    expect(created[0]!.dispose).toHaveBeenCalledTimes(1);
  });

  test("#5 & Fable #2: classifyEmbedError distinguishes load (backend_unavailable) vs per-text inference (input_rejected)", async () => {
    const loadErr = new Error("failed to open GGUF");
    const inferErr = new Error("malformed token sequence");
    const disposedErr = new Error("Object is disposed");
    const tooLongErr = new Error("input exceeds context size");

    expect(classifyEmbedError(loadErr, "load")).toMatchObject({ code: "backend_unavailable", cause: loadErr });
    expect(classifyEmbedError(new Error("Failed to load model: tensor size mismatch"), "load").code).toBe("backend_unavailable");
    expect(classifyEmbedError(inferErr, "inference")).toMatchObject({ code: "input_rejected", cause: inferErr });
    expect(classifyEmbedError(disposedErr, "inference")).toMatchObject({ code: "backend_unavailable", cause: disposedErr });
    expect(classifyEmbedError(tooLongErr, "inference")).toMatchObject({ code: "input_too_long", cause: tooLongErr });

    // GPU/CPU env parsing preserves exact legacy token semantics for "no"/"skip".
    const { resolveLlamaGpuMode } = await import("../src/llm.js");
    const stderrSpy = vi.spyOn(process.stderr, "write").mockImplementation(() => true);
    try {
      expect(resolveLlamaGpuMode(undefined, "no")).toBe(false);
      expect(resolveLlamaGpuMode(undefined, "skip")).toBe(false);
      expect(resolveLlamaGpuMode("no", "0")).toBe("auto");
      expect(resolveLlamaGpuMode("skip", "0")).toBe("auto");
    } finally {
      stderrSpy.mockRestore();
    }

    // Real runtime: inference throw in embedStrict -> input_rejected; load throw -> backend_unavailable.
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    installBudgetedFakeRuntime({
      onEmbed: async (_ctxId, input) => {
        if (String(input) === "bad-input") {
          throw inferErr;
        }
        return { vector: new Float32Array([1, 2, 3]) };
      },
    });
    const llm = new LlamaCpp({ inactivityTimeoutMs: 0, disabled: false });
    try {
      let caught: unknown;
      try {
        await llm.embedStrict("bad-input");
      } catch (err) {
        caught = err;
      }
      expect(isEmbedError(caught)).toBe(true);
      expect((caught as EmbedError).code).toBe("input_rejected");
      expect((caught as EmbedError).cause).toBe(inferErr);

      const fallback = await llm.embed("bad-input");
      expect(fallback).toBeNull();
      expect(llm.lastEmbedError?.code).toBe("input_rejected");
      expect(llm.lastEmbedError?.cause).toBe(inferErr);

      // Subsequent successful embed clears lastEmbedError.
      const ok = await llm.embed("good-input");
      expect(ok).not.toBeNull();
      expect(llm.lastEmbedError).toBeNull();
    } finally {
      errorSpy.mockRestore();
      await llm.dispose();
    }

    // Load failure produces backend_unavailable with preserved cause.
    setNodeLlamaCppModuleForTest({
      LlamaLogLevel: { error: "error" },
      resolveModelFile: vi.fn(async () => {
        throw loadErr;
      }),
      LlamaChatSession: vi.fn() as never,
      getLlama: vi.fn(async () => ({
        gpu: false,
        cpuMathCores: 4,
        loadModel: vi.fn(),
        dispose: vi.fn(async () => {}),
      })) as never,
    });
    const failingLlm = new LlamaCpp({ inactivityTimeoutMs: 0, disabled: false });
    try {
      let caught: unknown;
      try {
        await failingLlm.embedStrict("anything");
      } catch (err) {
        caught = err;
      }
      expect(isEmbedError(caught)).toBe(true);
      expect((caught as EmbedError).code).toBe("backend_unavailable");
      expect((caught as EmbedError).cause).toBe(loadErr);
    } finally {
      await failingLlm.dispose();
    }
  });

  test("Fable #2: embedBatchDetailed returns per-item input_rejected without aborting siblings or leaking lastEmbedError", async () => {
    await withTempEnv({ QMD_EMBED_PARALLELISM: "2", CI: "false", QMD_DISABLE_LLM: undefined }, async () => {
      const badInputError = new Error("unencodable text chunk");
      installBudgetedFakeRuntime({
        cpuMathCores: 8,
        gpu: false,
        onEmbed: async (_ctxId, input) => {
          const text = String(input);
          if (text === "poison") {
            throw badInputError;
          }
          return { vector: new Float32Array([text.length, 42]) };
        },
      });
      const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
      const llm = new LlamaCpp({ inactivityTimeoutMs: 0 });
      try {
        const results = await llm.embedBatchDetailed(["good-1", "poison", "good-2"]);
        expect(results).toHaveLength(3);
        expect(results[0]).toEqual({
          ok: true,
          result: { embedding: [6, 42], model: llm.embedModelName },
        });
        expect(results[1]?.ok).toBe(false);
        if (results[1] && !results[1].ok) {
          expect(results[1].error).toBeInstanceOf(EmbedError);
          expect(results[1].error.code).toBe("input_rejected");
          expect(results[1].error.cause).toBe(badInputError);
        }
        expect(results[2]).toEqual({
          ok: true,
          result: { embedding: [6, 42], model: llm.embedModelName },
        });
        // Per-item inference failure must not leak a stale shared lastEmbedError.
        expect(llm.lastEmbedError).toBeNull();
      } finally {
        errorSpy.mockRestore();
        await llm.dispose();
      }
    });
  });

  test("#21: per-instance session tracking isolates canUnloadLLM across LlamaCpp instances", async () => {
    const llmA = new LlamaCpp({ inactivityTimeoutMs: 0 });
    const llmB = new LlamaCpp({ inactivityTimeoutMs: 0 });
    try {
      expect(canUnloadLLM(llmA)).toBe(true);
      expect(canUnloadLLM(llmB)).toBe(true);

      await withLLMSessionForLlm(llmA, async () => {
        expect(canUnloadLLM(llmA)).toBe(false);
        expect(llmA.canUnload()).toBe(false);
        // Unrelated instance remains free to unload.
        expect(canUnloadLLM(llmB)).toBe(true);
        expect(llmB.canUnload()).toBe(true);
      });

      expect(canUnloadLLM(llmA)).toBe(true);
    } finally {
      await llmA.dispose();
      await llmB.dispose();
    }
  });
});

describe("#8 decision-query cause preservation and configurable retries", () => {
  const sampleState = {
    query: "deployment policy",
    timeContext: { asOf: "2026-12-31T00:00:00.000Z" },
    candidate: { excerpt: "Deploy requires sign-off.", sourcePath: "qmd://docs/policy.md" },
  };

  function createStubDecisionClient(impl: DecisionClient["decide"]): {
    client: DecisionClient;
    decideSpy: ReturnType<typeof vi.spyOn>;
  } {
    const client = createDecisionClient({ apiKey: "test-key" });
    const decideSpy = vi.spyOn(client, "decide").mockImplementation(impl);
    return { client, decideSpy };
  }

  test("preserves sanitized error cause and redacts sensitive bearer/API keys", async () => {
    const secretKey = "sk-super-secret-key-987654";
    const { client, decideSpy } = createStubDecisionClient(async () => {
      throw new Error(`upstream rejected Bearer ${secretKey} using ${secretKey}`);
    });

    let caught: unknown;
    try {
      await judgeQueryExcerpt(sampleState, {
        client,
        apiKey: secretKey,
        timeoutMs: 1000,
        signal: new AbortController().signal,
      });
    } catch (err) {
      caught = err;
    }

    expect(caught).toBeInstanceOf(QmdError);
    expect((caught as QmdError).message).toBe(
      "Decision model query scoring failed; use vsearch for local search",
    );
    expect((caught as QmdError).cause).toBeInstanceOf(Error);
    const causeMsg = ((caught as QmdError).cause as Error).message;
    expect(causeMsg).toContain("upstream rejected");
    expect(causeMsg).not.toContain(secretKey);
    expect(causeMsg).toContain("[REDACTED]");
    // Default retries=0 preserves fail-closed single attempt.
    expect(decideSpy).toHaveBeenCalledTimes(1);
  });

  test("retries transient errors when retries > 0 and succeeds once backend recovers", async () => {
    let attempts = 0;
    const { client } = createStubDecisionClient((async () => {
      attempts++;
      if (attempts < 3) {
        throw new DecisionError("upstream 503", "http_error", 503);
      }
      return {
        model: "liquid/d1.2-ultra",
        answers: {
          usefulness: {
            type: "score",
            score: 3,
            confidence: 0.95,
            probabilities: { "0": 0, "1": 0, "2": 0.05, "3": 0.95 },
          },
        },
      };
    }) as DecisionClient["decide"]);

    const judgment = await judgeQueryExcerpt(sampleState, {
      client,
      apiKey: "test-key",
      timeoutMs: 1000,
      signal: new AbortController().signal,
      retries: 2,
      retryBaseDelayMs: 1,
    });

    expect(attempts).toBe(3);
    expect(judgment.score).toBe(3);
    expect(judgment.confidence).toBe(0.95);
  });

  test("does not retry non-retryable 4xx client errors and preserves DecisionError cause", async () => {
    const authFailure = new DecisionError("unauthorized", "http_error", 401);
    const { client, decideSpy } = createStubDecisionClient(async () => {
      throw authFailure;
    });

    let caught: unknown;
    try {
      await judgeQueryExcerpt(sampleState, {
        client,
        apiKey: "test-key",
        timeoutMs: 1000,
        signal: new AbortController().signal,
        retries: 3,
        retryBaseDelayMs: 1,
      });
    } catch (err) {
      caught = err;
    }

    expect(decideSpy).toHaveBeenCalledTimes(1);
    expect(caught).toBeInstanceOf(QmdError);
    expect((caught as QmdError).cause).toBe(authFailure);
  });
});
