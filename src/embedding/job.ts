/**
 * embedding/job.ts — P4 EmbedJob orchestration.
 *
 * Implements:
 * - P3-lite (`embedding_inputs`) cache consultation for both final chunks (U1) and
 *   semantic boundary atoms (B10), including deferred buffering across `force: true` (Astra #11),
 *   active-document gating against mid-batch retractions (Astra #1), and immediate GC of
 *   obsolete chunks after a document commits (Fable #1).
 * - `#19`: Store-owned tokenizer passed explicitly into token chunking (never loads a
 *   second global LlamaCpp instance).
 * - `F11` / Astra #9: Dynamic per-document chunk token budget using actual tokenized
 *   format prefix + speaker header + control-token overhead.
 * - `#7` / `F7` / Astra #7 / Fable #2: Per-document failure isolation across both chunking
 *   (including semantic boundary embedding) and chunk embedding via `embedBatchDetailed`
 *   when available; constant-string dimension probe so a poison first document cannot kill
 *   healthy documents; no global 80% cutoff for document-local `input_rejected` errors.
 * - `#6`: Honest `EmbedResult` with `complete`, `stopReason`, `docsEmbedded`, `docsFailed`,
 *   `docsRemaining`, `chunksReused`, and accurate `docsProcessed === docsEmbedded + docsFailed`.
 * - `F8` / `U5` / Astra #13: Settings-driven `maxDurationMs` (`0 = unlimited`), `commitGroup`,
 *   `chunkRetries` (`maxAttempts = 1 + chunkRetries`), `maxDocsPerBatch`, and `maxBatchMb`.
 */

import type { Database } from "../db.js";
import { EmbedError, isEmbedError } from "../errors.js";
import {
  LlamaCpp,
  formatDocForEmbedding,
  withLLMSessionForLlm,
  type EmbedBatchItemResult,
  type EmbedModelIdentity,
  type EmbeddingResult,
  type ILLMSession,
} from "../llm.js";
import {
  chunkMarkdownSemantically,
  withSpeakerContext,
} from "../semantic-chunking.js";
import {
  resolveEmbedChunkRetries,
  resolveEmbedCommitGroup,
  resolveEmbedMaxDurationMs,
  resolveSetting,
} from "../settings.js";
import {
  computeEmbeddingInputKey,
  computeEmbeddingSpaceFingerprint,
  ensureEmbeddingInputCacheTables,
  evictEmbeddingInputsToCap,
  gcUnreferencedEmbeddingInputs,
  hasCachedSpaceDimensions,
  lookupCachedEmbeddingInputs,
  putCachedEmbeddingInputs,
  replaceDocumentEmbeddingInputs,
  type CachedEmbeddingInputEntry,
} from "./input-cache.js";

export type EmbedFailureStage = "chunk" | "embed" | "validate";

export type EmbedStopReason = "done" | "deadline" | "aborted" | "backend_unavailable";

export type EmbedFailure = {
  hash: string;
  path: string;
  error: EmbedError;
  stage: EmbedFailureStage;
  /** Chunk index (-1 for document-level chunking failures). */
  seq: number;
  attempts: number;
  reason: string;
};

export type EmbedProgress = {
  chunksEmbedded: number;
  totalChunks: number;
  bytesProcessed: number;
  totalBytes: number;
  /** Active failed chunks/documents still awaiting a successful retry. */
  errors: number;
  failures?: EmbedFailure[];
};

export type EmbedResult = {
  /** True only when every pending document succeeded (`docsRemaining === 0 && docsFailed === 0`). */
  complete: boolean;
  stopReason: EmbedStopReason;
  /** Actual attempted documents (`docsEmbedded + docsFailed`), never unattempted remaining docs. */
  docsProcessed: number;
  docsEmbedded: number;
  docsFailed: number;
  docsRemaining: number;
  chunksEmbedded: number;
  /** Chunk embeddings served from the content-addressed `embedding_inputs` cache. */
  chunksReused: number;
  /** Active failed chunks/documents that did not recover after retries. */
  errors: number;
  failures?: EmbedFailure[];
  durationMs: number;
  /** Recognized structural-only chunks omitted during this embedding pass. */
  structuralChunksOmitted?: number;
};

type EmbedJobChunkStrategy = "regex" | "auto" | "semantic";

export type EmbedOptions = {
  force?: boolean;
  model?: string;
  /**
   * Restrict embedding to documents in a single collection.
   * When omitted, all pending documents across every collection are embedded.
   */
  collection?: string;
  maxDocsPerBatch?: number;
  maxBatchBytes?: number;
  chunkStrategy?: EmbedJobChunkStrategy;
  /**
   * Max wall-clock duration for the whole embed session, in milliseconds. When the
   * cap is reached, remaining document batches are skipped (re-run `qmd embed` to
   * continue). A value <= 0 disables the cap. Defaults to `resolveEmbedMaxDurationMs()`.
   */
  maxDurationMs?: number;
  signal?: AbortSignal;
  onProgress?: (info: EmbedProgress) => void;
};

export type PendingEmbeddingDoc = {
  hash: string;
  path: string;
  bytes: number;
};

export type EmbeddingDoc = PendingEmbeddingDoc & {
  body: string;
};

export type ScopedHashProtection = {
  collection: string;
  activeModel: string;
  activeFingerprint: string;
};

type EmbedJobEmbeddingRow = {
  hash: string;
  seq: number;
  pos: number;
  embedding: Float32Array;
  totalChunks: number;
  chunkLen: number;
};

export type EmbedJobDeps = {
  db: Database;
  getLlm: () => LlamaCpp;
  defaultEmbedModel: string;
  defaultMaxDocsPerBatch: number;
  defaultMaxBatchBytes: number;
  chunkSizeTokens: number;
  chunkOverlapTokens: number;
  chunkWindowTokens: number;
  ensureVecTable: (dimensions: number) => void;
  getEmbeddingChunkStrategy: () => EmbedJobChunkStrategy;
  setEmbeddingChunkStrategy: (strategy: EmbedJobChunkStrategy) => void;
  getEmbeddingFingerprint: (model: string, chunkStrategy: EmbedJobChunkStrategy) => string;
  getForcedEmbeddingDocs: (collection: string | undefined, model: string, chunkStrategy: EmbedJobChunkStrategy) => PendingEmbeddingDoc[];
  getPendingEmbeddingDocs: (collection: string | undefined, model: string, chunkStrategy: EmbedJobChunkStrategy) => PendingEmbeddingDoc[];
  shouldProtectSharedHash: (hash: string, targetModel: string, targetFingerprint: string, protection?: ScopedHashProtection) => boolean;
  hasVectorsOutsideScopedClear: (collection: string) => boolean;
  clearAllEmbeddings: (collection?: string) => void;
  getEmbeddingDocsForBatch: (batch: PendingEmbeddingDoc[]) => EmbeddingDoc[];
  extractTitle: (content: string, filename: string) => string;
  chunkDocumentByTokens: (
    content: string,
    maxTokens?: number,
    overlapTokens?: number,
    windowTokens?: number,
    filepath?: string,
    chunkStrategy?: EmbedJobChunkStrategy,
    signal?: AbortSignal,
    tokenizer?: Pick<LlamaCpp, "tokenize" | "detokenize">,
  ) => Promise<{ text: string; pos: number; tokens: number }[]>;
  removeStaleEmbeddingChunks: (hash: string, model: string, fingerprint: string, protection?: ScopedHashProtection) => void;
  insertEmbeddings: (rows: readonly EmbedJobEmbeddingRow[], model: string, embeddedAt: string, fingerprint: string, requireActiveDocument: boolean) => number;
  insertEmbedding: (hash: string, seq: number, pos: number, embedding: Float32Array, model: string, embeddedAt: string, totalChunks: number, fingerprint: string, chunkLen: number, requireActiveDocument: boolean) => boolean;
  removeIncompleteEmbeddings: (expectedChunksByHash: Map<string, number>, model: string) => number;
};

type ChunkItem = {
  hash: string;
  path: string;
  title: string;
  text: string;
  formattedText: string;
  inputKey: string;
  seq: number;
  pos: number;
  chunkLen: number;
  tokens: number;
  bytes: number;
  expectedTotalChunks: number;
};

const CONTROL_TOKEN_RESERVE = 4;
const SEMANTIC_DEFAULT_MAX_TOKENS = 300;
const SEMANTIC_DEFAULT_MIN_TOKENS = 100;
const DIMENSION_PROBE_TEXT = "dimension probe";
const RETRY_AFTER_SUCCESSFUL_CHUNKS = 64;
const SPEAKER_HEADER_LINE_RE = /^\*\*Speaker: "(?:[^"\\\r\n]|\\.)*"\*\*$/u;

function resolveBatchLimits(
  options: EmbedOptions | undefined,
  defaultMaxDocsPerBatch: number,
  defaultMaxBatchBytes: number,
): { maxDocsPerBatch: number; maxBatchBytes: number } {
  let maxDocsPerBatch: number;
  if (options?.maxDocsPerBatch !== undefined) {
    if (!Number.isInteger(options.maxDocsPerBatch) || options.maxDocsPerBatch < 1) {
      throw new Error("maxDocsPerBatch must be a positive integer");
    }
    maxDocsPerBatch = options.maxDocsPerBatch;
  } else {
    const envDocs = resolveSetting("embed.maxDocsPerBatch");
    if (envDocs === 0) {
      maxDocsPerBatch = Number.MAX_SAFE_INTEGER;
    } else if (envDocs !== undefined) {
      maxDocsPerBatch = envDocs;
    } else {
      maxDocsPerBatch = defaultMaxDocsPerBatch;
    }
  }

  let maxBatchBytes: number;
  if (options?.maxBatchBytes !== undefined) {
    if (!Number.isInteger(options.maxBatchBytes) || options.maxBatchBytes < 1) {
      throw new Error("maxBatchBytes must be a positive integer");
    }
    maxBatchBytes = options.maxBatchBytes;
  } else {
    const envMb = resolveSetting("embed.maxBatchMb");
    if (envMb === 0) {
      maxBatchBytes = Number.MAX_SAFE_INTEGER;
    } else if (envMb !== undefined) {
      maxBatchBytes = Math.max(1, Math.floor(envMb * 1024 * 1024));
    } else {
      maxBatchBytes = defaultMaxBatchBytes;
    }
  }

  return { maxDocsPerBatch, maxBatchBytes };
}

function buildEmbeddingBatches(
  docs: PendingEmbeddingDoc[],
  maxDocsPerBatch: number,
  maxBatchBytes: number,
): PendingEmbeddingDoc[][] {
  const batches: PendingEmbeddingDoc[][] = [];
  let currentBatch: PendingEmbeddingDoc[] = [];
  let currentBytes = 0;

  for (const doc of docs) {
    const docBytes = Math.max(0, doc.bytes);
    const wouldExceedDocs = currentBatch.length >= maxDocsPerBatch;
    const wouldExceedBytes = currentBatch.length > 0 && (currentBytes + docBytes) > maxBatchBytes;

    if (wouldExceedDocs || wouldExceedBytes) {
      batches.push(currentBatch);
      currentBatch = [];
      currentBytes = 0;
    }

    currentBatch.push(doc);
    currentBytes += docBytes;
  }

  if (currentBatch.length > 0) {
    batches.push(currentBatch);
  }

  return batches;
}

function reasonFromError(error: unknown): string {
  const raw = error instanceof Error ? error.message : String(error);
  return raw.length > 180 ? `${raw.slice(0, 177)}...` : raw;
}

function toEmbedError(error: unknown, fallbackCode: EmbedError["code"] = "input_rejected"): EmbedError {
  if (isEmbedError(error)) return error;
  const message = error instanceof Error ? error.message : String(error);
  if (/disabled|unavailable|failed to load|model.*not found|ENOENT/i.test(message)) {
    return new EmbedError("backend_unavailable", message, { cause: error });
  }
  if (/mismatch/i.test(message) && /model/i.test(message)) {
    return new EmbedError("model_mismatch", message, { cause: error });
  }
  if (error instanceof Error && error.name === "AbortError") {
    return new EmbedError("aborted", message, { cause: error });
  }
  return new EmbedError(fallbackCode, message, { cause: error });
}

function isDimensionMismatchError(error: unknown): boolean {
  return error instanceof Error && /Embedding dimension mismatch/i.test(error.message);
}

function getExistingVecTableDimensions(db: Database): number | null {
  const row = db.prepare(`SELECT sql FROM sqlite_master WHERE type='table' AND name='vectors_vec'`).get() as { sql?: string } | undefined | null;
  if (!row?.sql) return null;
  if (!row.sql.includes("hash_seq") || !row.sql.includes("distance_metric=cosine")) return null;
  const match = row.sql.match(/float\[(\d+)\]/);
  if (!match?.[1]) return null;
  const dims = Number.parseInt(match[1], 10);
  return Number.isFinite(dims) && dims > 0 ? dims : null;
}

function hasModelVectorsInDb(db: Database, model: string): boolean {
  try {
    return db.prepare(`SELECT 1 FROM content_vectors WHERE model = ? LIMIT 1`).get(model) != null;
  } catch {
    return false;
  }
}

function hasOwnMethod(target: LlamaCpp, name: string): boolean {
  return Object.prototype.hasOwnProperty.call(target, name);
}

/**
 * Call `embedStrict` when the LLM is a real `LlamaCpp` or explicitly defines `embedStrict`;
 * otherwise use `session.embed` so test stubs overriding `embed()` work without loading real GGUF models.
 */
async function embedSingleStrict(
  session: ILLMSession,
  llm: LlamaCpp,
  text: string,
  options: { model?: string },
): Promise<EmbeddingResult> {
  const useStrict = typeof llm.embedStrict === "function"
    && (hasOwnMethod(llm, "embedStrict") || llm.embed === LlamaCpp.prototype.embed);
  if (useStrict) {
    return await session.embedStrict(text, options);
  }
  const result = await session.embed(text, options);
  if (!result) {
    throw llm.lastEmbedError ?? new EmbedError("input_rejected", "embedding returned no vector");
  }
  return result;
}

/**
 * Prefer `embedBatchDetailed` (per-item typed errors) when available on the runtime,
 * falling back cleanly to `session.embedBatch` for test stubs.
 */
async function embedBatchWithDetails(
  session: ILLMSession,
  llm: LlamaCpp,
  texts: string[],
  options: { model?: string },
): Promise<EmbedBatchItemResult[]> {
  const useDetailed =
    typeof llm.embedBatchDetailed === "function"
    && (hasOwnMethod(llm, "embedBatchDetailed") || llm.embedBatch === LlamaCpp.prototype.embedBatch);
  if (useDetailed) {
    return await session.embedBatchDetailed(texts, options);
  }
  const results = await session.embedBatch(texts, options);
  return results.map((result) =>
    result
      ? { ok: true as const, result }
      : {
          ok: false as const,
          error: llm.lastEmbedError ?? new EmbedError("input_rejected", "batch embedding returned no vector"),
        },
  );
}

async function resolveEmbedIdentity(
  session: ILLMSession,
  llm: LlamaCpp,
  fallbackModel: string,
): Promise<EmbedModelIdentity & { authoritative: boolean }> {
  const useIdentity = typeof llm.getEmbedModelIdentity === "function"
    && (
      hasOwnMethod(llm, "getEmbedModelIdentity")
      || (llm.embed === LlamaCpp.prototype.embed && llm.tokenize === LlamaCpp.prototype.tokenize)
    );
  if (!useIdentity) {
    return { modelId: fallbackModel, maxInputTokens: 0, authoritative: false };
  }
  const identity = await session.getEmbedModelIdentity();
  return { ...identity, authoritative: true };
}

function findLongestSpeakerHeader(body: string): string | null {
  if (!body.includes("**Speaker: ")) return null;
  let longest: string | null = null;
  let start = 0;
  while (start < body.length) {
    const nl = body.indexOf("\n", start);
    const end = nl === -1 ? body.length : nl;
    const line = body.slice(start, end);
    if (line.length <= 512 && SPEAKER_HEADER_LINE_RE.test(line)) {
      if (longest === null || line.length > longest.length) {
        longest = line;
      }
    }
    start = end + 1;
  }
  return longest;
}

function sliceWithoutSplitSurrogate(text: string, end: number): string {
  if (end <= 0) return "";
  if (end >= text.length) return text;
  let safeEnd = end;
  const code = text.charCodeAt(safeEnd - 1);
  if (code >= 0xd800 && code <= 0xdbff) {
    safeEnd -= 1;
  }
  return text.slice(0, safeEnd);
}

/**
 * Compute per-document effective title and chunk token budget using actual tokenized format
 * prefix (title + prompt template + speaker attribution + control token reserve) so oversized
 * headings are capped and formatted chunks stay strictly <= `maxInputTokens` (F11 / Astra #9 / #4).
 */
async function computeDocumentChunkBudget(
  llm: LlamaCpp,
  maxInputTokens: number,
  title: string,
  body: string,
  embedModelUri: string,
  chunkStrategy: EmbedJobChunkStrategy,
  defaultSizeTokens: number,
  defaultOverlapTokens: number,
  defaultWindowTokens: number,
): Promise<{ effectiveTitle: string; maxTokens: number; overlapTokens: number; windowTokens: number }> {
  if (!Number.isFinite(maxInputTokens) || maxInputTokens <= 0) {
    return {
      effectiveTitle: title,
      maxTokens: defaultSizeTokens,
      overlapTokens: defaultOverlapTokens,
      windowTokens: defaultWindowTokens,
    };
  }
  let speakerTokens = 0;
  if (chunkStrategy === "semantic") {
    const longestSpeaker = findLongestSpeakerHeader(body);
    if (longestSpeaker) {
      speakerTokens = (await llm.tokenize(`${longestSpeaker}\n`)).length;
    }
  }

  let effectiveTitle = title;
  let prefixText = formatDocForEmbedding("", effectiveTitle, embedModelUri);
  let prefixTokens = prefixText.length > 0 ? (await llm.tokenize(prefixText)).length : 0;
  let overhead = prefixTokens + speakerTokens + CONTROL_TOKEN_RESERVE;

  const maxOverhead = Math.max(CONTROL_TOKEN_RESERVE, Math.floor(maxInputTokens * 0.5));
  const maxTitleTokens = Math.max(0, Math.floor(maxInputTokens * 0.4));
  const rawTitleTokens = effectiveTitle.length > 0 ? (await llm.tokenize(effectiveTitle)).length : 0;

  if (effectiveTitle.length > 0 && (overhead > maxOverhead || overhead >= maxInputTokens || rawTitleTokens > maxTitleTokens)) {
    let low = 0;
    let high = effectiveTitle.length;
    let best = "";
    while (low <= high) {
      const mid = Math.floor((low + high) / 2);
      const candidate = sliceWithoutSplitSurrogate(effectiveTitle, mid).trimEnd();
      const candTitleTokens = candidate.length > 0 ? (await llm.tokenize(candidate)).length : 0;
      const candPrefix = formatDocForEmbedding("", candidate, embedModelUri);
      const candPrefixTokens = candPrefix.length > 0 ? (await llm.tokenize(candPrefix)).length : 0;
      const candOverhead = candPrefixTokens + speakerTokens + CONTROL_TOKEN_RESERVE;
      if (candTitleTokens <= maxTitleTokens && candOverhead <= maxOverhead && candOverhead < maxInputTokens) {
        best = candidate;
        low = mid + 1;
      } else {
        high = mid - 1;
      }
    }
    effectiveTitle = best;
    prefixText = formatDocForEmbedding("", effectiveTitle, embedModelUri);
    prefixTokens = prefixText.length > 0 ? (await llm.tokenize(prefixText)).length : 0;
    overhead = prefixTokens + speakerTokens + CONTROL_TOKEN_RESERVE;
  }

  const available = Math.max(1, maxInputTokens - overhead);
  const maxTokens = Math.min(defaultSizeTokens, available);
  const overlapTokens = Math.min(defaultOverlapTokens, Math.floor(maxTokens * 0.15));
  const windowTokens = Math.min(defaultWindowTokens, Math.floor(maxTokens * 0.25));
  return { effectiveTitle, maxTokens, overlapTokens, windowTokens };
}

/**
 * Hard safety clamp ensuring no formatted chunk or semantic boundary atom can
 * ever exceed `maxInputTokens - CONTROL_TOKEN_RESERVE` (even with long speaker
 * headers + titles on tiny context models) while keeping cache keys exact.
 */
async function clampFormattedTextToBudget(
  llm: LlamaCpp,
  formattedText: string,
  maxInputTokens: number,
): Promise<string> {
  if (!Number.isFinite(maxInputTokens) || maxInputTokens <= 0) {
    return formattedText;
  }
  const limit = maxInputTokens - CONTROL_TOKEN_RESERVE;
  if (limit <= 0) {
    throw new EmbedError(
      "input_too_long",
      `Embedding model maxInputTokens (${maxInputTokens}) leaves no token budget after control token reserve (${CONTROL_TOKEN_RESERVE}).`,
    );
  }
  if ((await llm.tokenize(formattedText)).length <= limit) {
    return formattedText;
  }
  let low = 1;
  let high = formattedText.length;
  let best: string | null = null;
  while (low <= high) {
    const mid = Math.floor((low + high) / 2);
    const candidate = sliceWithoutSplitSurrogate(formattedText, mid);
    if ((await llm.tokenize(candidate)).length <= limit) {
      best = candidate;
      low = mid + 1;
    } else {
      high = mid - 1;
    }
  }
  if (best === null) {
    throw new EmbedError(
      "input_too_long",
      `Formatted input cannot fit within embedding token limit (${limit} tokens).`,
    );
  }
  return best;
}

/**
 * Run a full embedding pass with P3-lite input caching, per-document failure isolation,
 * store-owned tokenization, dynamic model token-budget clamping, and honest stop/completion reporting.
 */
export async function runEmbedJob(
  deps: EmbedJobDeps,
  options?: EmbedOptions,
): Promise<EmbedResult> {
  const signal = options?.signal;
  signal?.throwIfAborted();
  const db = deps.db;
  ensureEmbeddingInputCacheTables(db);

  const llm = deps.getLlm();
  const activeModel = llm.embedModelName ?? deps.defaultEmbedModel;
  const model = options?.model ?? activeModel;
  const storedChunkStrategy = deps.getEmbeddingChunkStrategy();
  const chunkStrategy = options?.chunkStrategy ?? storedChunkStrategy;
  if (options?.collection && options.chunkStrategy && options.chunkStrategy !== storedChunkStrategy) {
    throw new Error("Changing chunk strategy requires embedding the full index; omit --collection");
  }

  // Validate all options BEFORE persisting chunk strategy or mutating embeddings (#2).
  const { maxDocsPerBatch, maxBatchBytes } = resolveBatchLimits(
    options,
    deps.defaultMaxDocsPerBatch,
    deps.defaultMaxBatchBytes,
  );
  const rawMaxDurationMs = resolveEmbedMaxDurationMs({ call: options?.maxDurationMs });
  const maxDurationMs = rawMaxDurationMs <= 0 ? 0 : rawMaxDurationMs;
  const commitGroupSize = resolveEmbedCommitGroup();
  // Astra #13: `embed.chunkRetries` is retries AFTER the initial attempt (`0` = 1 attempt, `1` = 2 attempts).
  const maxAttempts = 1 + resolveEmbedChunkRetries();

  const fingerprint = deps.getEmbeddingFingerprint(model, chunkStrategy);
  const activeFingerprint = deps.getEmbeddingFingerprint(activeModel, chunkStrategy);
  const scopedProtection: ScopedHashProtection | undefined = options?.collection
    ? { collection: options.collection, activeModel, activeFingerprint }
    : undefined;
  const now = new Date().toISOString();
  const encoder = new TextEncoder();

  // Defer clearAllEmbeddings (force) and setEmbeddingChunkStrategy until
  // after vector dimension validation succeeds (#2).
  let docsToEmbed = options?.force
    ? deps.getForcedEmbeddingDocs(options?.collection, model, chunkStrategy)
    : deps.getPendingEmbeddingDocs(options?.collection, model, chunkStrategy);
  if (scopedProtection) {
    docsToEmbed = docsToEmbed.filter(doc => !deps.shouldProtectSharedHash(
      doc.hash, model, fingerprint, scopedProtection,
    ));
  }

  if (docsToEmbed.length === 0) {
    if (options?.force) {
      deps.clearAllEmbeddings(options?.collection);
    }
    deps.setEmbeddingChunkStrategy(chunkStrategy);
    return {
      complete: true,
      stopReason: "done",
      docsProcessed: 0,
      docsEmbedded: 0,
      docsFailed: 0,
      docsRemaining: 0,
      chunksEmbedded: 0,
      chunksReused: 0,
      structuralChunksOmitted: 0,
      errors: 0,
      failures: [],
      durationMs: 0,
    };
  }

  const totalBytes = docsToEmbed.reduce((sum, doc) => sum + Math.max(0, doc.bytes), 0);
  const totalDocs = docsToEmbed.length;
  const startTime = Date.now();
  let structuralChunksOmitted = 0;
  const embedModelUri = model;
  const spaceFp = computeEmbeddingSpaceFingerprint(model);

  const runWithPool = <T>(fn: () => Promise<T>): Promise<T> =>
    typeof llm.withEmbeddingPool === "function" ? llm.withEmbeddingPool(fn) : fn();

  const sessionOutcome = await withLLMSessionForLlm(llm, (session) => runWithPool(async () => {
    let stopReason: EmbedStopReason = "done";
    let chunksEmbedded = 0;
    let chunksReused = 0;
    let bytesProcessed = 0;
    let totalChunks = 0;
    let vectorTableInitialized = false;
    let knownDims: number | undefined;
    let forceClearPending = Boolean(options?.force);
    let strategyPersisted = chunkStrategy === storedChunkStrategy;
    const deferredEmptyHashes = new Set<string>();
    // Astra #11: Hold newly computed semantic boundary-atom cache entries in memory while
    // `forceClearPending` is true, then flush them AFTER the deferred force clear executes.
    const pendingForceAtomEntries: CachedEmbeddingInputEntry[] = [];
    const pendingForceAtomVectors = new Map<string, Float32Array>();

    const completedDocHashes = new Set<string>();
    const failedDocHashes = new Set<string>();
    const failures = new Map<string, EmbedFailure>();
    const retryQueue = new Map<string, ChunkItem>();
    let successesSinceRetry = 0;

    const failureList = () => [...failures.values()];
    const activeErrorCount = () => failures.size;
    const chunkKey = (chunk: ChunkItem) => `${chunk.hash}:${chunk.seq}`;

    // F11 + Astra #8: Query model identity (loads only the model, zero contexts) BEFORE
    // consulting `embedding_inputs` so model mismatch rejects even on 100% cache hit.
    let modelMaxInputTokens = 0;
    try {
      const identity = await resolveEmbedIdentity(session, llm, model);
      if (
        identity.authoritative
        && options?.model !== undefined
        && identity.modelId.trim() !== ""
        && options.model.trim() !== identity.modelId.trim()
      ) {
        throw new EmbedError(
          "model_mismatch",
          `Requested embedding model "${options.model}" does not match loaded model "${identity.modelId}"`,
        );
      }
      modelMaxInputTokens = identity.maxInputTokens;
    } catch (error) {
      signal?.throwIfAborted();
      if (isEmbedError(error) && error.code === "model_mismatch") throw error;
      if (!session.isValid) {
        return {
          stopReason: "deadline" as EmbedStopReason,
          docsEmbedded: 0,
          docsFailed: 0,
          chunksEmbedded: 0,
          chunksReused: 0,
          failures: [],
        };
      }
      const embedError = toEmbedError(error, "backend_unavailable");
      if (embedError.code === "backend_unavailable") {
        return {
          stopReason: "backend_unavailable" as EmbedStopReason,
          docsEmbedded: 0,
          docsFailed: 0,
          chunksEmbedded: 0,
          chunksReused: 0,
          failures: [],
        };
      }
      throw error;
    }

    const flushPreparedHashes = (prepared: Iterable<string>, empty: Iterable<string>) => {
      for (const hash of prepared) {
        deps.removeStaleEmbeddingChunks(hash, model, fingerprint, scopedProtection);
        db.prepare("DELETE FROM content_embedding_empty WHERE hash = ? AND model = ?").run(hash, model);
      }
      for (const hash of empty) {
        db.prepare(`
          INSERT INTO content_embedding_empty (hash, model, embed_fingerprint)
          SELECT ?, ?, ? WHERE EXISTS (SELECT 1 FROM documents WHERE hash = ? AND active = 1)
        `).run(hash, model, fingerprint, hash);
      }
    };

    const flushDeferredEmptyHashes = () => {
      if (deferredEmptyHashes.size === 0) return;
      flushPreparedHashes(deferredEmptyHashes, deferredEmptyHashes);
      // Astra #12 & Astra #1: Count deferred empty docs as completed ONLY once flushed to SQLite,
      // and purge any transferred cache links so empty replacements leave zero stale vectors.
      for (const hash of deferredEmptyHashes) {
        replaceDocumentEmbeddingInputs(db, hash, [], now);
        completedDocHashes.add(hash);
      }
      gcUnreferencedEmbeddingInputs(db);
      deferredEmptyHashes.clear();
    };

    const flushPendingForceAtomEntries = () => {
      if (pendingForceAtomEntries.length === 0) return;
      putCachedEmbeddingInputs(db, pendingForceAtomEntries, now, undefined, { requireActiveDocument: true });
      pendingForceAtomEntries.length = 0;
      pendingForceAtomVectors.clear();
    };

    // Pending prepared/empty hashes for the current batch when forceClearPending defers mutation.
    let pendingBatchPreparedHashes: string[] = [];
    let pendingBatchEmptyHashes: string[] = [];

    /**
     * Execute deferred destructive mutations (`force` clear, chunkStrategy persistence,
     * deferred empty markers, and stale vector cleanup) ONLY right before committing the
     * first successfully inferred chunk or completing an all-empty forced run (Astra #2).
     */
    const commitDeferredMutationsBeforeWrite = () => {
      if (forceClearPending) {
        if (knownDims !== undefined) {
          if (options?.collection && deps.hasVectorsOutsideScopedClear(options.collection)) {
            deps.ensureVecTable(knownDims);
            deps.clearAllEmbeddings(options.collection);
          } else {
            deps.clearAllEmbeddings(options?.collection);
            deps.ensureVecTable(knownDims);
          }
        } else {
          deps.clearAllEmbeddings(options?.collection);
        }
        forceClearPending = false;
        // Astra #11: Persist semantic boundary-atom vectors computed before the deferred clear.
        flushPendingForceAtomEntries();
      }
      if (!strategyPersisted) {
        deps.setEmbeddingChunkStrategy(chunkStrategy);
        strategyPersisted = true;
      }
      flushDeferredEmptyHashes();
      if (pendingBatchPreparedHashes.length > 0 || pendingBatchEmptyHashes.length > 0) {
        flushPreparedHashes(pendingBatchPreparedHashes, pendingBatchEmptyHashes);
        if (pendingBatchEmptyHashes.length > 0) {
          for (const hash of pendingBatchEmptyHashes) {
            replaceDocumentEmbeddingInputs(db, hash, [], now);
            completedDocHashes.add(hash);
          }
          gcUnreferencedEmbeddingInputs(db);
        }
        pendingBatchPreparedHashes = [];
        pendingBatchEmptyHashes = [];
      }
    };

    const recordChunkFailure = (chunk: ChunkItem, error: EmbedError, stage: EmbedFailureStage) => {
      const key = chunkKey(chunk);
      const previous = failures.get(key);
      failures.set(key, {
        hash: chunk.hash,
        path: chunk.path,
        error,
        stage,
        seq: chunk.seq,
        attempts: (previous?.attempts ?? 0) + 1,
        reason: reasonFromError(error),
      });
      retryQueue.set(key, chunk);
    };

    const clearChunkFailure = (chunk: ChunkItem) => {
      const key = chunkKey(chunk);
      failures.delete(key);
      retryQueue.delete(key);
    };

    const ensureVectorTableReady = async (): Promise<boolean> => {
      if (vectorTableInitialized) return true;

      // Astra #4: Only skip live dimension probing on incremental runs when NEITHER
      // `force: true` NOR a chunk-strategy change is pending, AND existing `vectors_vec`
      // dimensions are already verified for this exact space/model.
      const existingDims = getExistingVecTableDimensions(db);
      if (
        existingDims !== null
        && !forceClearPending
        && strategyPersisted
        && (hasCachedSpaceDimensions(db, spaceFp, existingDims) || hasModelVectorsInDb(db, model))
      ) {
        knownDims = existingDims;
        vectorTableInitialized = true;
        flushDeferredEmptyHashes();
        return true;
      }

      // Constant-string dimension probe: never uses document 0's chunk so a poison
      // first document cannot kill the entire embed run (#7 / F7).
      // Astra #2: Validate dimensions here WITHOUT running `clearAllEmbeddings` yet —
      // force clear is deferred until right before committing the first successful chunk.
      try {
        const probeText = formatDocForEmbedding(DIMENSION_PROBE_TEXT, undefined, embedModelUri);
        const probeResult = await embedSingleStrict(session, llm, probeText, { model });
        signal?.throwIfAborted();
        const dims = probeResult.embedding.length;
        if (dims <= 0) {
          stopReason = "backend_unavailable";
          return false;
        }
        if (forceClearPending) {
          if (options?.collection && deps.hasVectorsOutsideScopedClear(options.collection)) {
            // Other collections keep vectors_vec alive; validate dimension compatibility now.
            deps.ensureVecTable(dims);
          }
          // Unscoped / sole-collection force defers drop+recreate until first successful write.
        } else {
          deps.ensureVecTable(dims);
        }
        knownDims = dims;
        vectorTableInitialized = true;
        if (!forceClearPending) {
          if (!strategyPersisted) {
            deps.setEmbeddingChunkStrategy(chunkStrategy);
            strategyPersisted = true;
          }
          flushDeferredEmptyHashes();
        }
        return true;
      } catch (error) {
        signal?.throwIfAborted();
        if (isDimensionMismatchError(error)) throw error;
        if (isEmbedError(error) && error.code === "model_mismatch") throw error;
        if (!session.isValid) {
          stopReason = "deadline";
          return false;
        }
        stopReason = "backend_unavailable";
        return false;
      }
    };

    const tryEmbedChunk = async (chunk: ChunkItem): Promise<"ok" | "failed" | "abort"> => {
      if (signal?.aborted) return "abort";
      if (!session.isValid) {
        stopReason = "deadline";
        return "abort";
      }
      try {
        const result = await embedSingleStrict(session, llm, chunk.formattedText, { model });
        if (signal?.aborted) return "abort";
        commitDeferredMutationsBeforeWrite();
        const vec = new Float32Array(result.embedding);
        let inserted: boolean;
        try {
          inserted = deps.insertEmbedding(
            chunk.hash, chunk.seq, chunk.pos, vec, model, now,
            chunk.expectedTotalChunks, fingerprint, chunk.chunkLen, true,
          );
        } catch (writeError) {
          recordChunkFailure(chunk, toEmbedError(writeError, "input_rejected"), "validate");
          return "failed";
        }
        if (inserted) {
          chunksEmbedded++;
          successesSinceRetry++;
          putCachedEmbeddingInputs(
            db,
            [{ inputKey: chunk.inputKey, spaceFp, embedding: vec, documentHash: chunk.hash }],
            now,
            undefined,
            { requireActiveDocument: true },
          );
        }
        clearChunkFailure(chunk);
        return "ok";
      } catch (error) {
        if (signal?.aborted) return "abort";
        if (isEmbedError(error) && error.code === "model_mismatch") throw error;
        if (!session.isValid) {
          stopReason = "deadline";
          return "abort";
        }
        const embedError = toEmbedError(error, "input_rejected");
        if (embedError.code === "backend_unavailable") {
          stopReason = "backend_unavailable";
          return "abort";
        }
        recordChunkFailure(chunk, embedError, "embed");
        return "failed";
      }
    };

    const retryFailedChunks = async (force = false): Promise<boolean> => {
      if (stopReason !== "done" || !session.isValid || retryQueue.size === 0) return stopReason === "done";
      if (!force && successesSinceRetry < RETRY_AFTER_SUCCESSFUL_CHUNKS) return true;
      successesSinceRetry = 0;

      do {
        let retried = 0;
        for (const [key, chunk] of [...retryQueue]) {
          if (signal?.aborted || stopReason !== "done") return false;
          const failure = failures.get(key);
          if (!failure || failure.attempts >= maxAttempts) continue;
          retried++;
          const outcome = await tryEmbedChunk(chunk);
          if (outcome === "abort") return false;
        }
        if (!force || retried === 0) break;
      } while (session.isValid && stopReason === "done" && [...retryQueue].some(([key]) => {
        const failure = failures.get(key);
        return !!failure && failure.attempts < maxAttempts;
      }));

      return stopReason === "done";
    };

    const batches = buildEmbeddingBatches(docsToEmbed, maxDocsPerBatch, maxBatchBytes);

    for (const batchMeta of batches) {
      signal?.throwIfAborted();
      if (!session.isValid) {
        stopReason = "deadline";
        console.warn(`⚠ Session expired — skipping remaining document batches`);
        break;
      }

      const batchDocs = deps.getEmbeddingDocsForBatch(batchMeta);
      const batchChunks: ChunkItem[] = [];
      const expectedChunksByHash = new Map<string, number>();
      const preparedDocHashes: string[] = [];
      const emptyDocHashes: string[] = [];
      const inputKeysByDocHash = new Map<string, Set<string>>();
      const batchBytes = batchMeta.reduce((sum, doc) => sum + Math.max(0, doc.bytes), 0);

      for (const doc of batchDocs) {
        signal?.throwIfAborted();
        if (!session.isValid) {
          stopReason = "deadline";
          break;
        }

        const title = deps.extractTitle(doc.body, doc.path);
        const docInputKeys = new Set<string>();
        inputKeysByDocHash.set(doc.hash, docInputKeys);

        try {
          // Astra #9: Dynamic per-document chunk token budget from actual tokenized prefix/speaker overhead.
          const docBudget = await computeDocumentChunkBudget(
            llm,
            modelMaxInputTokens,
            title,
            doc.body,
            embedModelUri,
            chunkStrategy,
            deps.chunkSizeTokens,
            deps.chunkOverlapTokens,
            deps.chunkWindowTokens,
          );

          let chunks: { text: string; pos: number; tokens: number }[];
          if (chunkStrategy === "semantic") {
            const { detectLanguage } = await import("../ast.js");
            chunks = detectLanguage(doc.path)
              ? await deps.chunkDocumentByTokens(
                doc.body,
                docBudget.maxTokens,
                docBudget.overlapTokens,
                docBudget.windowTokens,
                doc.path,
                "auto",
                session.signal,
                llm,
              )
              : await chunkMarkdownSemantically(doc.body, doc.path, {
                signal: session.signal,
                ...(docBudget.maxTokens < SEMANTIC_DEFAULT_MAX_TOKENS
                  ? {
                      maxTokens: docBudget.maxTokens,
                      minTokens: Math.min(SEMANTIC_DEFAULT_MIN_TOKENS, docBudget.maxTokens),
                    }
                  : {}),
                onStructuralOmission: () => { structuralChunksOmitted++; },
                countTokens: async (text) => (await llm.tokenize(text)).length,
                // B10: Consult `embedding_inputs` before calling `embedBatch` on semantic boundary atoms.
                embedBatch: async (texts) => {
                  const formatted = await Promise.all(
                    texts.map(text => clampFormattedTextToBudget(
                      llm,
                      formatDocForEmbedding(text, undefined, embedModelUri),
                      modelMaxInputTokens,
                    )),
                  );
                  const keys = formatted.map(text => computeEmbeddingInputKey(spaceFp, text));
                  for (const key of keys) docInputKeys.add(key);

                  const cached = forceClearPending
                    ? new Map<string, Float32Array>()
                    : lookupCachedEmbeddingInputs(db, spaceFp, keys, knownDims);
                  const missFormatted: string[] = [];
                  const missKeys: string[] = [];
                  const seenMissKey = new Set<string>();

                  for (let i = 0; i < formatted.length; i++) {
                    const key = keys[i]!;
                    if (cached.has(key) || pendingForceAtomVectors.has(key)) continue;
                    if (seenMissKey.has(key)) continue;
                    seenMissKey.add(key);
                    missFormatted.push(formatted[i]!);
                    missKeys.push(key);
                  }

                  const freshByKey = new Map<string, Float32Array>();
                  if (missFormatted.length > 0) {
                    const items = await embedBatchWithDetails(session, llm, missFormatted, { model });
                    const entriesToCache: CachedEmbeddingInputEntry[] = [];
                    for (let i = 0; i < missFormatted.length; i++) {
                      const item = items[i];
                      if (!item || !item.ok) {
                        throw item?.error ?? new EmbedError("input_rejected", "semantic boundary embedding returned no vector");
                      }
                      const vec = new Float32Array(item.result.embedding);
                      const key = missKeys[i]!;
                      freshByKey.set(key, vec);
                      entriesToCache.push({ inputKey: key, spaceFp, embedding: vec, documentHash: doc.hash });
                    }
                    if (forceClearPending) {
                      // Astra #11: Buffer until after deferred force clear runs.
                      for (const entry of entriesToCache) {
                        pendingForceAtomEntries.push(entry);
                        pendingForceAtomVectors.set(entry.inputKey, entry.embedding);
                      }
                    } else {
                      putCachedEmbeddingInputs(db, entriesToCache, now, undefined, { requireActiveDocument: true });
                    }
                  }

                  return keys.map((key) => {
                    const vec = cached.get(key) ?? pendingForceAtomVectors.get(key) ?? freshByKey.get(key);
                    if (!vec) {
                      throw new EmbedError("input_rejected", "semantic boundary embedding missing vector");
                    }
                    return Array.from(vec);
                  });
                },
              });
          } else {
            chunks = await deps.chunkDocumentByTokens(
              doc.body,
              docBudget.maxTokens,
              docBudget.overlapTokens,
              docBudget.windowTokens,
              doc.path,
              chunkStrategy,
              session.signal,
              llm,
            );
          }

          signal?.throwIfAborted();
          if (session.signal.aborted) {
            stopReason = "deadline";
            break;
          }

          preparedDocHashes.push(doc.hash);
          if (chunks.length === 0) {
            emptyDocHashes.push(doc.hash);
          }

          for (let seq = 0; seq < chunks.length; seq++) {
            const chunk = chunks[seq]!;
            const chunkText = chunkStrategy === "semantic"
              ? withSpeakerContext(doc.body, chunk.pos, chunk.text)
              : chunk.text;
            const formattedText = await clampFormattedTextToBudget(
              llm,
              formatDocForEmbedding(chunkText, docBudget.effectiveTitle, embedModelUri),
              modelMaxInputTokens,
            );
            const inputKey = computeEmbeddingInputKey(spaceFp, formattedText);
            docInputKeys.add(inputKey);
            batchChunks.push({
              hash: doc.hash,
              path: doc.path,
              title: docBudget.effectiveTitle,
              text: chunkText,
              formattedText,
              inputKey,
              seq,
              pos: chunk.pos,
              chunkLen: chunk.text.length,
              tokens: chunk.tokens,
              bytes: encoder.encode(chunk.text).length,
              expectedTotalChunks: chunks.length,
            });
          }
          expectedChunksByHash.set(doc.hash, chunks.length);
        } catch (error) {
          signal?.throwIfAborted();
          if (isDimensionMismatchError(error)) throw error;
          if (isEmbedError(error) && error.code === "model_mismatch") throw error;
          if (!session.isValid) {
            stopReason = "deadline";
            break;
          }
          const embedError = toEmbedError(error, "input_rejected");
          if (embedError.code === "backend_unavailable") {
            stopReason = "backend_unavailable";
            break;
          }

          // Document-local chunking failure (#7 / F7): isolate and continue remaining docs.
          failures.set(`${doc.hash}:-1`, {
            hash: doc.hash,
            path: doc.path,
            error: embedError,
            stage: "chunk",
            seq: -1,
            attempts: 1,
            reason: reasonFromError(embedError),
          });
          failedDocHashes.add(doc.hash);
        }
      }

      if (stopReason !== "done" && batchChunks.length === 0 && emptyDocHashes.length === 0) {
        break;
      }

      totalChunks += batchChunks.length;

      if (!vectorTableInitialized && batchChunks.length > 0) {
        const ready = await ensureVectorTableReady();
        if (!ready) {
          break;
        }
      }

      if (batchChunks.length === 0) {
        if (emptyDocHashes.length > 0) {
          if (!vectorTableInitialized || forceClearPending) {
            // Astra #12: Buffer without counting in `completedDocHashes` until flushed.
            for (const hash of emptyDocHashes) deferredEmptyHashes.add(hash);
          } else {
            flushPreparedHashes(preparedDocHashes, emptyDocHashes);
            for (const hash of emptyDocHashes) {
              replaceDocumentEmbeddingInputs(db, hash, [], now);
              completedDocHashes.add(hash);
            }
            gcUnreferencedEmbeddingInputs(db);
          }
        }
        bytesProcessed += batchBytes;
        options?.onProgress?.({
          chunksEmbedded,
          totalChunks,
          bytesProcessed,
          totalBytes,
          errors: activeErrorCount(),
          failures: failureList(),
        });
        if (stopReason !== "done") break;
        continue;
      }

      // Clean stale vectors and empty markers now when not deferring a force clear;
      // when `forceClearPending` is true, hold until first successful chunk inference (Astra #2).
      if (forceClearPending) {
        pendingBatchPreparedHashes = [...preparedDocHashes];
        pendingBatchEmptyHashes = [...emptyDocHashes];
      } else {
        flushPreparedHashes(preparedDocHashes, emptyDocHashes);
        if (emptyDocHashes.length > 0) {
          for (const hash of emptyDocHashes) {
            replaceDocumentEmbeddingInputs(db, hash, [], now);
            completedDocHashes.add(hash);
          }
          gcUnreferencedEmbeddingInputs(db);
        }
      }

      const totalBatchChunkBytes = batchChunks.reduce((sum, chunk) => sum + chunk.bytes, 0);
      let batchChunkBytesProcessed = 0;

      // U1: Consult `embedding_inputs` BEFORE calling `embedBatch` for final chunk embeddings.
      // When `forceClearPending` is true, bypass pre-clear cache so force actually re-embeds.
      const cachedChunkVectors = forceClearPending
        ? new Map<string, Float32Array>()
        : lookupCachedEmbeddingInputs(
            db,
            spaceFp,
            batchChunks.map(c => c.inputKey),
            knownDims,
          );

      const cachedChunks: { chunk: ChunkItem; embedding: Float32Array }[] = [];
      const missChunks: ChunkItem[] = [];
      for (const chunk of batchChunks) {
        const hit = cachedChunkVectors.get(chunk.inputKey);
        if (hit) {
          cachedChunks.push({ chunk, embedding: hit });
        } else {
          missChunks.push(chunk);
        }
      }

      // Persist all cache-reused chunks without invoking the model.
      if (cachedChunks.length > 0) {
        for (let start = 0; start < cachedChunks.length; start += commitGroupSize) {
          if (signal?.aborted) break;
          const group = cachedChunks.slice(start, start + commitGroupSize);
          const inserted = deps.insertEmbeddings(
            group.map(({ chunk, embedding }) => ({
              hash: chunk.hash,
              seq: chunk.seq,
              pos: chunk.pos,
              embedding,
              totalChunks: chunk.expectedTotalChunks,
              chunkLen: chunk.chunkLen,
            })),
            model,
            now,
            fingerprint,
            true,
          );
          chunksEmbedded += inserted;
          chunksReused += inserted;
          for (const { chunk } of group) {
            batchChunkBytesProcessed += chunk.bytes;
          }
        }
      }

      // Embed only cache-miss chunks in `commitGroupSize` groups.
      // Astra #7: No global 80% error-rate cutoff for document-local `input_rejected` failures —
      // only run-level `backend_unavailable` / `model_mismatch` / `aborted` / deadline stop the run.
      for (let batchStart = 0; batchStart < missChunks.length; batchStart += commitGroupSize) {
        if (signal?.aborted || stopReason !== "done") break;
        if (!session.isValid) {
          stopReason = "deadline";
          console.warn(`⚠ Session expired — skipping ${missChunks.length - batchStart} remaining chunks`);
          break;
        }

        const batchEnd = Math.min(batchStart + commitGroupSize, missChunks.length);
        const chunkBatch = missChunks.slice(batchStart, batchEnd);
        const texts = chunkBatch.map(chunk => chunk.formattedText);

        try {
          const items = await embedBatchWithDetails(session, llm, texts, { model });
          if (signal?.aborted) break;

          const rowsToInsert: EmbedJobEmbeddingRow[] = [];
          const cacheEntries: CachedEmbeddingInputEntry[] = [];
          let sawBackendUnavailable = false;
          let modelMismatchError: EmbedError | null = null;

          for (let i = 0; i < chunkBatch.length; i++) {
            const chunk = chunkBatch[i]!;
            const item = items[i];
            if (item?.ok) {
              const vec = new Float32Array(item.result.embedding);
              rowsToInsert.push({
                hash: chunk.hash,
                seq: chunk.seq,
                pos: chunk.pos,
                embedding: vec,
                totalChunks: chunk.expectedTotalChunks,
                chunkLen: chunk.chunkLen,
              });
              cacheEntries.push({ inputKey: chunk.inputKey, spaceFp, embedding: vec, documentHash: chunk.hash });
            } else {
              const err = item?.error ?? new EmbedError("input_rejected", "batch embedding returned no vector");
              if (err.code === "model_mismatch") {
                modelMismatchError = err;
              } else if (err.code === "backend_unavailable") {
                sawBackendUnavailable = true;
              }
            }
          }

          if (modelMismatchError) {
            throw modelMismatchError;
          }

          if (rowsToInsert.length > 0) {
            commitDeferredMutationsBeforeWrite();
            const inserted = deps.insertEmbeddings(rowsToInsert, model, now, fingerprint, true);
            chunksEmbedded += inserted;
            successesSinceRetry += inserted;
            if (inserted > 0) {
              // Astra #1: Only persist cache rows for documents still active in `documents`.
              putCachedEmbeddingInputs(db, cacheEntries, now, undefined, { requireActiveDocument: true });
            }
          }

          for (let i = 0; i < chunkBatch.length; i++) {
            const chunk = chunkBatch[i]!;
            const item = items[i];
            if (item?.ok) {
              clearChunkFailure(chunk);
            } else if (!sawBackendUnavailable) {
              const err = item?.error ?? new EmbedError("input_rejected", "batch embedding returned no vector");
              recordChunkFailure(chunk, err, "embed");
            }
            batchChunkBytesProcessed += chunk.bytes;
          }

          if (sawBackendUnavailable) {
            stopReason = "backend_unavailable";
            break;
          }

          await retryFailedChunks();
        } catch (error) {
          if (signal?.aborted) break;
          if (isDimensionMismatchError(error)) throw error;
          if (isEmbedError(error) && error.code === "model_mismatch") throw error;
          if (!session.isValid) {
            stopReason = "deadline";
            break;
          }
          const batchErr = toEmbedError(error, "input_rejected");
          if (batchErr.code === "backend_unavailable") {
            stopReason = "backend_unavailable";
            break;
          }

          // Batch failed — isolate per-chunk so healthy documents/chunks succeed (#7).
          for (const chunk of chunkBatch) {
            if (signal?.aborted || stopReason !== "done") break;
            const outcome = await tryEmbedChunk(chunk);
            batchChunkBytesProcessed += chunk.bytes;
            if (outcome === "abort") break;
            await retryFailedChunks();
          }
        }

        if (signal?.aborted || stopReason !== "done") break;
        const proportionalBytes = totalBatchChunkBytes === 0
          ? batchBytes
          : Math.min(batchBytes, Math.round((batchChunkBytesProcessed / totalBatchChunkBytes) * batchBytes));
        options?.onProgress?.({
          chunksEmbedded,
          totalChunks,
          bytesProcessed: bytesProcessed + proportionalBytes,
          totalBytes,
          errors: activeErrorCount(),
          failures: failureList(),
        });
      }

      if (stopReason === "done" && !signal?.aborted) {
        await retryFailedChunks(true);
      }

      // Clean up partial vectors for any incomplete document in this batch
      // (skip when forceClearPending is still true — nothing was written for this run).
      if (!forceClearPending) {
        const removedPartialChunks = deps.removeIncompleteEmbeddings(expectedChunksByHash, model);
        if (removedPartialChunks > 0) {
          chunksEmbedded = Math.max(0, chunksEmbedded - removedPartialChunks);
        }
      }

      // Finalize per-doc completion vs failure status and replace `document_embedding_inputs`
      // with the exact used keys so obsolete chunks from edits are immediately GC'd (Fable #1 / Astra #1).
      const countDocChunksStmt = db.prepare(`
        SELECT COUNT(*) AS count
        FROM content_vectors
        WHERE hash = ? AND model = ? AND embed_fingerprint = ?
      `);
      const activeDocStmt = db.prepare(`SELECT 1 FROM documents WHERE hash = ? AND active = 1 LIMIT 1`);
      let replacedAnyOwnership = false;

      for (const [docHash, expectedChunks] of expectedChunksByHash) {
        if (expectedChunks === 0) {
          if (!forceClearPending && !deferredEmptyHashes.has(docHash)) {
            replaceDocumentEmbeddingInputs(db, docHash, [], now);
            replacedAnyOwnership = true;
          }
          continue;
        }
        const isStillActive = activeDocStmt.get(docHash) != null;
        const hasDocFailure = [...failures.values()].some(f => f.hash === docHash);
        const storedCount = forceClearPending
          ? 0
          : (countDocChunksStmt.get(docHash, model, fingerprint) as { count: number }).count;

        if (!isStillActive) {
          // Document was retracted mid-batch: release any links and immediately purge unreferenced rows.
          replaceDocumentEmbeddingInputs(db, docHash, [], now);
          replacedAnyOwnership = true;
          if (!hasDocFailure) {
            completedDocHashes.add(docHash);
          } else {
            failedDocHashes.add(docHash);
          }
          continue;
        }

        if (!hasDocFailure && storedCount === expectedChunks) {
          completedDocHashes.add(docHash);
          const keys = inputKeysByDocHash.get(docHash);
          replaceDocumentEmbeddingInputs(db, docHash, keys ?? [], now);
          replacedAnyOwnership = true;
        } else if (hasDocFailure) {
          failedDocHashes.add(docHash);
        }
      }

      if (replacedAnyOwnership) {
        gcUnreferencedEmbeddingInputs(db);
      }

      // Discard batch-scoped pending buffers if force clear never fired for this batch.
      if (forceClearPending) {
        for (const hash of pendingBatchEmptyHashes) {
          deferredEmptyHashes.add(hash);
        }
        pendingBatchPreparedHashes = [];
        pendingBatchEmptyHashes = [];
      }

      signal?.throwIfAborted();
      if (stopReason !== "done") {
        break;
      }

      bytesProcessed += batchBytes;
      options?.onProgress?.({
        chunksEmbedded,
        totalChunks,
        bytesProcessed,
        totalBytes,
        errors: activeErrorCount(),
        failures: failureList(),
      });
    }

    // Flush deferred metadata only when the loop finished cleanly AND (either no documents
    // failed, or at least one non-empty document succeeded — Astra #2 / #5 / #12).
    if (stopReason === "done" && !signal?.aborted) {
      const canFinalizeDeferred = failedDocHashes.size === 0 || completedDocHashes.size > 0;
      if (canFinalizeDeferred) {
        commitDeferredMutationsBeforeWrite();
      }
    }

    // Respect `embed.cacheMaxEntries` LRU cap without removing active sync→embed entries prematurely.
    evictEmbeddingInputsToCap(db);

    return {
      stopReason,
      docsEmbedded: completedDocHashes.size,
      docsFailed: failedDocHashes.size,
      chunksEmbedded,
      chunksReused,
      failures: failureList(),
    };
  }), { maxDuration: maxDurationMs, name: "generateEmbeddings", signal }).catch((error: unknown) => {
    signal?.throwIfAborted();
    throw error;
  });

  const docsProcessed = sessionOutcome.docsEmbedded + sessionOutcome.docsFailed;
  const docsRemaining = Math.max(0, totalDocs - docsProcessed);
  const complete = docsRemaining === 0 && sessionOutcome.docsFailed === 0 && sessionOutcome.stopReason === "done";

  return {
    complete,
    stopReason: sessionOutcome.stopReason,
    docsProcessed,
    docsEmbedded: sessionOutcome.docsEmbedded,
    docsFailed: sessionOutcome.docsFailed,
    docsRemaining,
    chunksEmbedded: sessionOutcome.chunksEmbedded,
    chunksReused: sessionOutcome.chunksReused,
    structuralChunksOmitted,
    errors: sessionOutcome.failures.length,
    failures: sessionOutcome.failures,
    durationMs: Date.now() - startTime,
  };
}
