import { getDefaultLlamaCpp } from "./llm.js";
import { randomUUID } from "node:crypto";
import { EmbedError, QmdError, isEmbedError } from "./errors.js";
import {
  acquireAllowedPathScope,
  normalizeCollectionSelection,
  type CompiledAllowedPathScope,
} from "./retrieval/scope.js";
import { resolveQueryTimeoutMs } from "./settings.js";
import {
  chunkDocumentAsync,
  getEmbeddingChunkStrategy,
  getEmbeddingFingerprint,
  getStoredChunkSpans,
  normalizeCjkForFTS,
  searchRankedFTS,
  type Store,
  type HybridQueryOptions,
  type HybridQueryResult,
} from "./store.js";
import {
  judgeQueryExcerpt,
  MAX_QUERY_EXCERPT_CHARS,
  resolveQueryDecisionContext,
} from "./decision-query.js";

type RetrievalQuery = { type: "lex" | "vec" | "hyde"; query: string; expression?: string | null };
type Candidate = HybridQueryResult & { methods: Array<"vector" | "bm25">; retrievalScore: number };
const stopWords = new Set("a an and are as at be by can did do does for from how i in is it of on or that the their this to was were what when where which who why will with you".split(" "));
function queryTerms(query: string): string[] {
  const words = [...new Set(query.toLowerCase().match(/[\p{L}\p{N}_]+/gu) ?? [])];
  const meaningful = words.filter(word => !stopWords.has(word));
  return (meaningful.length ? meaningful : words).slice(0, 64);
}

/** `text.slice(start, end).replace(/\s/gu, "").length` without allocating. Every `\s`
 * code point is a single BMP code unit, and surrogate halves are never whitespace. */
function compactLength(text: string, start = 0, end = text.length): number {
  let count = 0;
  for (let i = Math.max(0, start); i < Math.min(end, text.length); i++) {
    const c = text.charCodeAt(i);
    if (!(c === 0x20 || (c >= 0x09 && c <= 0x0d) || (c >= 0xa0 && (c === 0xa0 || c === 0x1680
      || (c >= 0x2000 && c <= 0x200a) || c === 0x2028 || c === 0x2029 || c === 0x202f
      || c === 0x205f || c === 0x3000 || c === 0xfeff)))) count++;
  }
  return count;
}

/** Use FTS's actual matches, not a second tokenizer with different semantics.
 * CJK indexing inserts spaces. Whitespace-free offsets let us map its highlights
 * back to complete source chunks without changing the excerpt sent for scoring. */
export function selectLexicalChunk(chunks: readonly { pos: number; text: string }[], body: string,
  highlighted: string, marker: string, intent?: string): { pos: number; text: string } | undefined {
  // Non-empty matches in ascending, non-overlapping compact offsets. An empty
  // marker delimits nothing (and `indexOf("", from)` would never advance).
  const ranges: { start: number; end: number }[] = [];
  let offset = 0;
  for (let from = 0, i = 0; ; i++) {
    const next = marker ? highlighted.indexOf(marker, from) : -1;
    const end = offset + compactLength(highlighted, from, next === -1 ? highlighted.length : next);
    if (i % 2 === 1 && end > offset) ranges.push({ start: offset, end });
    offset = end;
    if (next === -1) break;
    from = next + marker.length;
  }
  const intentTerms = queryTerms(intent ?? "");
  let best: { chunk: { pos: number; text: string }; matches: number; intentMatches: number } | undefined;
  let sourcePos = 0, compactPos = 0, firstRange = 0;
  for (const chunk of chunks) {
    compactPos += compactLength(body, sourcePos, chunk.pos);
    sourcePos = chunk.pos;
    const end = compactPos + compactLength(chunk.text);
    // compactPos never decreases, so ranges ending before it never overlap a later chunk.
    while (firstRange < ranges.length && ranges[firstRange]!.end <= compactPos) firstRange++;
    let matches = 0;
    // A boundary cutting through a match must not outrank a chunk containing it whole.
    for (let i = firstRange; i < ranges.length && ranges[i]!.start < end; i++) {
      const range = ranges[i]!;
      matches += (Math.min(end, range.end) - Math.max(compactPos, range.start)) / (range.end - range.start);
    }
    const lower = intentTerms.length ? chunk.text.toLowerCase() : "";
    const intentMatches = intentTerms.filter(term => lower.includes(term)).length;
    if (!best || (matches - best.matches || intentMatches - best.intentMatches || best.chunk.pos - chunk.pos) > 0) {
      best = { chunk, matches, intentMatches };
    }
  }
  return best?.chunk;
}

export type CandidateDiscoveryOptions = Pick<HybridQueryOptions,
  "collection" | "allowedPaths" | "intent" | "chunkStrategy" | "signal" | "hooks" | "trace" | "onDegraded"> & {
  query: string;
  lane: "lex" | "vec";
  /** Exact backend depth, before invalid/duplicate excerpts are omitted. */
  limit: number;
};
/** score is the raw backend score (negative BM25 or vector similarity); rank is zero-based. */
export type DiscoveryCandidate = HybridQueryResult & { method: "vector" | "bm25"; rank: number };

/** Local single-lane discovery: no query expansion, remote scoring or merged cap. */
export async function discoverCandidates(store: Store, options: CandidateDiscoveryOptions,
  expression?: string | null, compiledAllowedPathScope?: CompiledAllowedPathScope): Promise<DiscoveryCandidate[]> {
  if (!Number.isInteger(options.limit) || options.limit < 1 || options.limit > 1500) throw new Error("discovery limit must be from 1 to 1500");
  if (!options.query.trim() || options.query.length > MAX_QUERY_EXCERPT_CHARS || (options.intent?.length ?? 0) > MAX_QUERY_EXCERPT_CHARS) {
    throw new Error("discovery query and intent must each be at most 12000 characters; query must not be blank");
  }
  options.signal?.throwIfAborted();
  // #15: Preserve explicit empty collection scope without firing hooks or retrieval.
  const collectionSelection = normalizeCollectionSelection(options.collection);
  if (collectionSelection.kind === "none") return [];
  const effectiveAllowedPaths = compiledAllowedPathScope ?? options.allowedPaths;
  const candidates = new Map<string, DiscoveryCandidate>();
  const add = (hit: HybridQueryResult, method: DiscoveryCandidate["method"], rank: number) => {
    if (!hit.bestChunk.trim() || hit.bestChunk.length > MAX_QUERY_EXCERPT_CHARS) return;
    const key = JSON.stringify([hit.file, hit.bestChunk.trim()]);
    if (!candidates.has(key)) candidates.set(key, { ...hit, method, rank });
  };
  if (options.lane === "vec") {
    if (!store.db.prepare("SELECT name FROM sqlite_master WHERE type='table' AND name='vectors_vec'").get()) return [];
    options.hooks?.onEmbedStart?.(1);
    const start = performance.now();
    const embedModel = (store.llm ?? getDefaultLlamaCpp()).embedModelName;
    let hits: Awaited<ReturnType<Store["searchVec"]>>;
    const notifyDegraded = options.onDegraded
      ? (error: EmbedError) => options.onDegraded!({ lane: "vec", error })
      : undefined;
    try {
      hits = notifyDegraded
        ? await store.searchVec(
          options.query, embedModel, options.limit, options.collection,
          undefined, undefined, options.trace, effectiveAllowedPaths, notifyDegraded,
        )
        : await store.searchVec(
          options.query, embedModel, options.limit, options.collection,
          undefined, undefined, options.trace, effectiveAllowedPaths,
        );
    } catch (error) {
      if (options.signal?.aborted) throw error;
      if (!notifyDegraded) throw error;
      const embedError = isEmbedError(error)
        ? error
        : new EmbedError(
            error instanceof Error && error.name === "AbortError" ? "aborted" : "backend_unavailable",
            error instanceof Error ? error.message : String(error),
            { cause: error },
          );
      notifyDegraded(embedError);
      hits = [];
    }
    options.signal?.throwIfAborted();
    options.hooks?.onEmbedDone?.(performance.now() - start);
    for (const [rank, hit] of hits.entries()) {
      const pos = hit.chunkPos, len = hit.chunkLen, body = hit.body ?? "";
      if (pos === undefined || len === undefined || pos < 0 || len <= 0 || pos + len > body.length) continue;
      add({ file: hit.filepath, displayPath: hit.displayPath, title: hit.title, body,
        bestChunk: body.slice(pos, pos + len), bestChunkPos: pos, score: hit.score,
        context: hit.context, docid: hit.docid, ...(hit.modifiedAt ? { modifiedAt: hit.modifiedAt } : {}),
        ref: hit.ref }, "vector", rank);
    }
  } else {
    const terms = expression === undefined
      ? queryTerms(options.query).map(term => `"${normalizeCjkForFTS(term).trim()}"`).join(" OR ") : expression;
    if (!terms) return [];
    const collections = collectionSelection.kind === "selected" ? collectionSelection.names : undefined;
    const marker = `qmd-match-${randomUUID()}`;
    const rows = searchRankedFTS(store.db, terms, options.limit, collections, effectiveAllowedPaths, marker);
    const embedModel = (store.llm ?? getDefaultLlamaCpp()).embedModelName;
    const embedFingerprint = getEmbeddingFingerprint(embedModel, getEmbeddingChunkStrategy(store.db));
    for (const [rank, row] of rows.entries()) {
      options.signal?.throwIfAborted();
      const file = `qmd://${row.collection}/${row.path}`;
      const stored = getStoredChunkSpans(store.db, row.hash, {
        model: embedModel,
        fingerprint: embedFingerprint,
        doc: row.doc,
      }).map(span => ({ pos: span.pos, text: row.doc.slice(span.pos, span.pos + span.chunk_len) }));
      const chunks = stored.length ? stored : await chunkDocumentAsync(row.doc,
        undefined, undefined, undefined, file, options.chunkStrategy === "semantic" ? "regex" : options.chunkStrategy);
      const selected = selectLexicalChunk(chunks, row.doc, row.highlighted, marker, options.intent);
      if (!selected) continue;
      add({ file, displayPath: `${row.collection}/${row.path}`, title: row.title, body: row.doc,
        bestChunk: selected.text, bestChunkPos: selected.pos, score: row.rank,
        context: store.getContextForFile(file), docid: row.hash.slice(0, 6),
        ...(row.modified_at ? { modifiedAt: row.modified_at } : {}),
        ref: { collection: row.collection, path: row.path, docHash: row.hash,
          chunkPos: selected.pos, chunkLen: selected.text.length, seq: null, embedFingerprint: null },
      }, "bm25", rank);
    }
  }
  return [...candidates.values()];
}

/** Shared query implementation for CLI, MCP and SDK. vsearch does not call this. */
export async function decisionQuery(store: Store, query: string, options: HybridQueryOptions = {},
  searches?: readonly RetrievalQuery[]): Promise<HybridQueryResult[]> {
  const limit = options.limit ?? 10;
  const minScore = options.minScore ?? 0;
  const candidateLimit = options.candidateLimit;
  const timeoutMs = options.decisionModel?.timeoutMs ?? 10_000;
  if (!Number.isInteger(limit) || limit < 1 || limit > 500) throw new Error("query limit must be an integer from 1 to 500");
  if (!Number.isFinite(minScore) || minScore < 0 || minScore > 1) throw new Error("query minScore must be from 0 to 1");
  if (candidateLimit !== undefined && (!Number.isInteger(candidateLimit) || candidateLimit < 1 || candidateLimit > 1500)) {
    throw new Error("query candidateLimit must be an integer from 1 to 1500");
  }
  if (!Number.isInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > 30_000) throw new Error("Decision model timeoutMs must be from 1 to 30000");
  if (!query.trim() || query.length > MAX_QUERY_EXCERPT_CHARS || (options.intent?.length ?? 0) > MAX_QUERY_EXCERPT_CHARS) {
    throw new Error("query and intent must each be at most 12000 characters; query must not be blank");
  }
  const overallTimeoutMs = resolveQueryTimeoutMs();
  const timeoutSignal = overallTimeoutMs > 0 ? AbortSignal.timeout(overallTimeoutMs) : undefined;
  const signal = options.signal && timeoutSignal
    ? AbortSignal.any([options.signal, timeoutSignal])
    : (options.signal ?? timeoutSignal ?? new AbortController().signal);
  signal.throwIfAborted();
  // #15: Preserve explicit empty collection scope before credential checks or retrieval.
  const collectionSelection = normalizeCollectionSelection(options.collection);
  if (collectionSelection.kind === "none") return [];
  // Credential resolution precedes retrieval. No local-reranker fallback or guessed key.
  const decision = options.skipRerank ? undefined : await resolveQueryDecisionContext(options.decisionModel);
  const apiKey = decision?.apiKey;
  const client = decision?.client;
  const policy = decision?.policy;
  const retries = decision?.retries ?? 0;
  const retryBaseDelayMs = decision?.retryBaseDelayMs;
  const from = options.timeContext?.sessionStartedFrom;
  const to = options.timeContext?.sessionStartedTo;
  if ((from !== undefined && !Number.isFinite(Date.parse(from))) ||
      (to !== undefined && !Number.isFinite(Date.parse(to))) ||
      (from !== undefined && to !== undefined && Date.parse(from) > Date.parse(to))) {
    throw new Error("query timeContext must contain valid ordered session-start dates");
  }
  const timeContext = { asOf: new Date().toISOString(),
    ...(from !== undefined ? { sessionStartedFrom: from } : {}),
    ...(to !== undefined ? { sessionStartedTo: to } : {}),
  };
  const perMethod = Math.ceil(limit * 1.5);
  const terms = queryTerms(query);
  const requests: readonly RetrievalQuery[] = searches ?? [
    { type: "vec", query },
    { type: "lex", query, expression: terms.map(term => `"${normalizeCjkForFTS(term).trim()}"`).join(" OR ") },
  ];
  const candidates = new Map<string, Candidate>();
  const add = (hit: HybridQueryResult, method: "vector" | "bm25", rank: number) => {
    if (!hit.bestChunk.trim()) return;
    if (hit.bestChunk.length > MAX_QUERY_EXCERPT_CHARS) return;
    // Identical text in another source can concern a different person or project.
    const key = JSON.stringify([hit.file, hit.bestChunk.trim()]);
    const existing = candidates.get(key);
    const retrievalScore = 1 / (rank + 1);
    if (existing) {
      if (!existing.methods.includes(method)) existing.methods.push(method);
      existing.retrievalScore = Math.max(existing.retrievalScore, retrievalScore);
      if (!existing.modifiedAt && hit.modifiedAt) existing.modifiedAt = hit.modifiedAt;
      // Equal excerpt text can occur at different offsets. Only enrich the retained span.
      const previous = existing.ref;
      const incoming = hit.ref;
      if (previous?.seq === null && incoming && incoming.seq !== null &&
        previous.docHash === incoming.docHash && previous.chunkPos === incoming.chunkPos &&
        previous.chunkLen === incoming.chunkLen) {
        existing.ref = incoming;
      }
    } else candidates.set(key, { ...hit, methods: [method], retrievalScore });
  };
  // Compile allowedPaths once across all retrieval lanes (FTS + vector) to avoid
  // double temp-table materialization, releasing immediately after discovery.
  const candidateCollections = collectionSelection.kind === "selected" ? collectionSelection.names : undefined;
  const acquiredScope = acquireAllowedPathScope(store.db, options.allowedPaths, candidateCollections);
  try {
    for (const request of requests) {
      signal.throwIfAborted();
      // Embeddings remain sequential, matching the native store concurrency contract.
      const hits = await discoverCandidates(
        store,
        { ...options, signal, query: request.query, lane: request.type === "lex" ? "lex" : "vec", limit: perMethod },
        request.expression,
        acquiredScope.scope,
      );
      for (const { method, rank, ...hit } of hits) {
        add(hit, method, rank);
      }
    }
  } finally {
    acquiredScope.release();
  }
  const shortlist = [...candidates.values()].sort((a, b) => b.retrievalScore - a.retrievalScore)
    .slice(0, candidateLimit);
  let failed = 0;
  let firstFailure: unknown;
  const results: HybridQueryResult[] = [];
  let next = 0;
  const started = performance.now();
  if (apiKey) options.hooks?.onRerankStart?.(shortlist.length);
  await Promise.all(Array.from({ length: Math.min(6, shortlist.length) }, async () => {
    while (next < shortlist.length) {
      signal.throwIfAborted();
      const hit = shortlist[next++]!;
      let judgment: Awaited<ReturnType<typeof judgeQueryExcerpt>> | undefined;
      if (apiKey && client) {
        try {
          judgment = await judgeQueryExcerpt({ query, intent: options.intent, timeContext,
            candidate: { excerpt: hit.bestChunk, sourcePath: hit.file,
              ...(hit.modifiedAt ? { modifiedAt: hit.modifiedAt } : {}) } },
            { client, apiKey, signal, timeoutMs, retries, retryBaseDelayMs });
        } catch (error) {
          failed++;
          if (firstFailure === undefined) firstFailure = error;
          continue;
        }
      }
      const score = judgment ? judgment.score / 3 : hit.retrievalScore;
      const { methods, retrievalScore: _retrievalScore, ...result } = hit;
      results.push({ ...result, score, ...(options.explain ? { explain: {
        ranking: apiKey ? "decision" as const : "retrieval" as const,
        methods, score, asOf: timeContext.asOf,
        ...(judgment ? { confidence: judgment.confidence, probabilities: judgment.probabilities, policy } : {}),
      } } : {}) });
    }
  }));
  signal.throwIfAborted();
  if (apiKey) options.hooks?.onRerankDone?.(performance.now() - started);
  // Array-only CLI/SDK contract cannot reliably communicate an empty partial batch.
  // Fail explicitly while preserving the sanitized cause (#8).
  if (failed) {
    const code = firstFailure instanceof QmdError ? firstFailure.code : "decision_failed";
    throw new QmdError(
      code,
      `Decision model query scoring failed for ${failed} candidates; use vsearch for local search`,
      firstFailure !== undefined ? { cause: firstFailure } : undefined,
    );
  }
  return results.sort((a, b) => b.score - a.score || a.file.localeCompare(b.file) || a.bestChunkPos - b.bestChunkPos)
    .filter(hit => hit.score >= minScore).slice(0, limit);
}
