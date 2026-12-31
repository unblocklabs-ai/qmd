/**
 * QMD Store - Core data access and retrieval functions
 *
 * This module provides all database operations, search functions, and document
 * retrieval for QMD. It returns raw data structures that can be formatted by
 * CLI or MCP consumers.
 *
 * Usage:
 *   const store = createStore("/path/to/db.sqlite");
 *   // or use default path:
 *   const store = createStore();
 */

import { openDatabase, openReadOnlyDatabase, loadSqliteVec } from "./db.js";
import type { Database } from "./db.js";
import { decisionQuery } from "./query.js";
import type { DecisionModelOptions } from "./decision-query.js";
import picomatch from "picomatch";
import { createHash } from "crypto";
import { realpathSync, mkdirSync } from "node:fs";
import { performance } from "node:perf_hooks";
// Note: node:path resolve is not imported — we export our own cross-platform resolve()
import { qmdHomedir } from "./paths.js";
import {
  escapeLikePattern,
  isDocid,
  matchesContextPathPrefix,
  normalizeContextPrefix,
  normalizeDocid,
  parseDocRef,
} from "./docref.js";
import {
  reconcileCollection,
  type ReindexProgress,
  type ReindexResult,
  type SourceUnavailable,
  type SourceUnavailableReason,
} from "./sync/reconcile.js";
import {
  CompiledAllowedPathScope,
  acquireAllowedPathScope,
  estimateScopeDensity,
  shouldUseUnfilteredKnn,
  type AllowedDocumentPaths,
  type AllowedPathScopeInput,
  type AllowedPathScopeStats,
} from "./retrieval/scope.js";
import { resolveSuggestionBudget, type ChangeDetectionMode } from "./settings.js";
export { escapeLikePattern, isDocid, normalizeDocid };
export type {
  AllowedDocumentPaths,
  ReindexProgress,
  ReindexResult,
  SourceUnavailable,
  SourceUnavailableReason,
};
import {
  LlamaCpp,
  getDefaultLlamaCpp,
  formatQueryForEmbedding,
  formatDocForEmbedding,
  DEFAULT_EMBED_MODEL_URI,
  EMBED_CONTEXT_SIZE,
  DEFAULT_RERANK_MODEL_URI,
  DEFAULT_GENERATE_MODEL_URI,
  SessionReleasedError,
  type RerankDocument,
  type ILLMSession,
} from "./llm.js";
import { EmbedError, isEmbedError } from "./errors.js";
import {
  clearAllEmbeddingInputs,
  cleanupInactiveEmbeddingInputs,
  computeEmbeddingSpaceFingerprint,
  ensureEmbeddingInputCacheTables,
  gcUnreferencedEmbeddingInputs,
  releaseDocumentEmbeddingInputs,
  transferDocumentEmbeddingInputs,
} from "./embedding/input-cache.js";
import {
  LEDGER_SCHEMA_VERSION,
  assertSchemaVersionSupported,
  findEmbedSpace,
  gcEmbeddingLedger,
  getLedgerSchemaVersion,
  getServingManifestSpans,
  hasLedgerTables,
  migrateToEmbeddingLedger,
  removePreMigrationBackup,
  scanLedgerSpaceVectors,
  spaceVecTableName,
  type EmbedSpaceRow,
  type LedgerVectorMatch,
} from "./embedding/ledger.js";
import {
  runEmbedJob,
  type EmbedFailure,
  type EmbedFailureStage,
  type EmbedOptions,
  type EmbedProgress,
  type EmbedResult,
  type EmbedStopReason,
  type EmbeddingDoc,
  type PendingEmbeddingDoc,
  type ScopedHashProtection,
} from "./embedding/job.js";
export type {
  EmbedFailure,
  EmbedFailureStage,
  EmbedOptions,
  EmbedProgress,
  EmbedResult,
  EmbedStopReason,
};
import type {
  NamedCollection,
  CollectionConfig,
  ContextMap,
} from "./collections.js";
import {
  SEMANTIC_CHUNKING_VERSION,
} from "./semantic-chunking.js";

// =============================================================================
// Configuration
// =============================================================================

export const DEFAULT_EMBED_MODEL = DEFAULT_EMBED_MODEL_URI;
export const DEFAULT_RERANK_MODEL = DEFAULT_RERANK_MODEL_URI;
export const DEFAULT_QUERY_MODEL = DEFAULT_GENERATE_MODEL_URI;
export const DEFAULT_GLOB = "**/*.md";

export type VectorSearchStage =
  | "index_check"
  | "embedding"
  | "scope_resolution"
  | "vector_scan_knn"
  | "hydration"
  | "result_mapping";

export interface VectorSearchTiming {
  stage: VectorSearchStage;
  durationMs: number;
  /** Present for stages that can repeat while adaptive over-fetch finds unique documents. */
  attempt?: number;
  /** Native KNN candidate count requested for this attempt. */
  candidateK?: number;
}

export type VectorSearchTrace = (timing: VectorSearchTiming) => void;

/**
 * Split a collection glob mask into glob patterns.
 *
 * `--mask "a.md,*.txt"` is a comma-separated union (issue #557), but
 * Glob matching treats a comma outside `{...}` as a literal character, so
 * the joined string matches nothing. Brace form `{a.md,*.txt}` is
 * already valid glob syntax and is left intact.
 *
 * Commas inside `{...}` or `[...]` are not separators. Empty segments
 * after the split are dropped.
 */
export function splitGlobMask(mask: string): string[] {
  const parts: string[] = [];
  let current = "";
  let braceDepth = 0;
  let bracketDepth = 0;

  for (const ch of mask) {
    if (ch === "{") {
      braceDepth++;
      current += ch;
    } else if (ch === "}" && braceDepth > 0) {
      braceDepth--;
      current += ch;
    } else if (ch === "[") {
      bracketDepth++;
      current += ch;
    } else if (ch === "]" && bracketDepth > 0) {
      bracketDepth--;
      current += ch;
    } else if (ch === "," && braceDepth === 0 && bracketDepth === 0) {
      const trimmed = current.trim();
      if (trimmed) parts.push(trimmed);
      current = "";
    } else {
      current += ch;
    }
  }

  const trimmed = current.trim();
  if (trimmed) parts.push(trimmed);
  return parts.length > 0 ? parts : [mask];
}

function isAsciiAlphaNumeric(code: number): boolean {
  return (code >= 48 && code <= 57) || (code >= 65 && code <= 90) || (code >= 97 && code <= 122);
}

function isHex(code: number): boolean {
  return isAsciiAlphaNumeric(code) && (code <= 57 || (code >= 65 && code <= 70) || code >= 97 && code <= 102);
}

function isDataUriDelimiter(content: string, index: number, unquotedHtmlAttribute: boolean): boolean {
  const character = content[index];
  return character === undefined
    || character === "\""
    || character === "'"
    || character === "("
    || character === ")"
    || character === "<"
    || character === ">"
    || character === "]"
    || /\s/.test(character)
    || (unquotedHtmlAttribute && character === "/" && content[index + 1] === ">");
}

/** Replace embedded base64 data URI payloads in Markdown before indexing. */
export function normalizeContentForIndex(content: string, filename: string): string {
  const lowerFilename = filename.toLowerCase();
  if (!lowerFilename.endsWith(".md") && !lowerFilename.endsWith(".markdown")) {
    return content;
  }

  const dataUriMarker = /data:/gi;
  const output: string[] = [];
  let copiedThrough = 0;

  for (let match = dataUriMarker.exec(content); match; match = dataUriMarker.exec(content)) {
    const start = match.index;

    const previous = content.charCodeAt(start - 1);
    if (isAsciiAlphaNumeric(previous) || previous === 36 || previous === 45 || previous === 47 || previous === 92 || previous === 95) {
      continue;
    }

    const unquotedHtmlAttribute = previous === 61;
    let tokenEnd = start + 5;
    let comma = -1;
    while (!isDataUriDelimiter(content, tokenEnd, unquotedHtmlAttribute)) {
      if (comma === -1 && content[tokenEnd] === ",") comma = tokenEnd;
      tokenEnd++;
    }

    if (comma < start + 12 || content.slice(comma - 7, comma).toLowerCase() !== ";base64") {
      dataUriMarker.lastIndex = tokenEnd;
      continue;
    }

    const payloadStart = comma + 1;
    let payloadEnd = payloadStart;
    while (payloadEnd < tokenEnd) {
      const code = content.charCodeAt(payloadEnd);
      if (code === 35) break; // Preserve URI fragments.
      if (isAsciiAlphaNumeric(code) || code === 43 || code === 47 || code === 61) {
        payloadEnd++;
        continue;
      }
      if (code === 37 && isHex(content.charCodeAt(payloadEnd + 1)) && isHex(content.charCodeAt(payloadEnd + 2))) {
        payloadEnd += 3;
        continue;
      }
      break;
    }

    const validEnd = payloadEnd === tokenEnd || content[payloadEnd] === "#";
    if (payloadEnd === payloadStart || !validEnd) {
      dataUriMarker.lastIndex = tokenEnd;
      continue;
    }

    output.push(
      content.slice(copiedThrough, payloadStart),
      "[omitted]",
      content.slice(payloadEnd, tokenEnd),
    );
    copiedThrough = tokenEnd;
    dataUriMarker.lastIndex = tokenEnd;
  }

  if (output.length === 0) return content;
  output.push(content.slice(copiedThrough));
  return output.join("");
}

export const DEFAULT_MULTI_GET_MAX_BYTES = 64 * 1024; // 64KB
export const DEFAULT_EMBED_MAX_DOCS_PER_BATCH = 64;
export const DEFAULT_EMBED_MAX_BATCH_BYTES = 64 * 1024 * 1024; // 64MB

const EMBED_FINGERPRINT_PROBE_QUERY = "__qmd_embedding_query_probe__";
const EMBED_FINGERPRINT_PROBE_TITLE = "__qmd_embedding_title_probe__";
const EMBED_FINGERPRINT_PROBE_DOC = "__qmd_embedding_document_probe__";

// Chunking: 900 tokens per chunk with 15% overlap
// Increased from 800 to accommodate smart chunking finding natural break points
const CHUNK_SIZE_TOKENS = 900;
const CHUNK_OVERLAP_TOKENS = Math.floor(CHUNK_SIZE_TOKENS * 0.15);  // 135 tokens (15% overlap)
// Fallback char-based approximation for sync chunking (~4 chars per token)
const CHUNK_SIZE_CHARS = CHUNK_SIZE_TOKENS * 4;  // 3600 chars
const CHUNK_OVERLAP_CHARS = CHUNK_OVERLAP_TOKENS * 4;  // 540 chars
// Search window for finding optimal break points (in tokens, ~200 tokens)
const CHUNK_WINDOW_TOKENS = 200;
const CHUNK_WINDOW_CHARS = CHUNK_WINDOW_TOKENS * 4;  // 800 chars

export function getEmbeddingFingerprint(
  model: string = DEFAULT_EMBED_MODEL,
  chunkStrategy: ChunkStrategy = "regex",
): string {
  const significant = [
    `model:${model}`,
    `context_tokens:${EMBED_CONTEXT_SIZE}`,
    `query:${formatQueryForEmbedding(EMBED_FINGERPRINT_PROBE_QUERY, model)}`,
    `doc:${formatDocForEmbedding(EMBED_FINGERPRINT_PROBE_DOC, EMBED_FINGERPRINT_PROBE_TITLE, model)}`,
    `chunk_tokens:${CHUNK_SIZE_TOKENS}`,
    `chunk_overlap_tokens:${CHUNK_OVERLAP_TOKENS}`,
  ];
  // Regex is the default; other chunking strategies add their own identity.
  if (chunkStrategy !== "regex") significant.push(`chunk_strategy:${chunkStrategy}`);
  if (chunkStrategy === "semantic") significant.push(`semantic_chunking_version:${SEMANTIC_CHUNKING_VERSION}`);
  // Namespace full-input vectors separately from the old unversioned hashes.
  return `v2-${createHash("sha256").update(significant.join("\n")).digest("hex").slice(0, 6)}`;
}

/**
 * Get the LlamaCpp instance for a store — prefers the store's own instance,
 * falls back to the global singleton.
 */
function getLlm(store: Store): LlamaCpp {
  return store.llm ?? getDefaultLlamaCpp();
}

/**
 * Resolve the active embedding model URI for a store without leaking
 * `getDefaultLlamaCpp()` singleton lookups into downstream query modules.
 */
export function getStoreEmbedModel(store: Store): string {
  return getLlm(store).embedModelName;
}

// =============================================================================
// Smart Chunking - Break Point Detection
// =============================================================================

/**
 * A potential break point in the document with a base score indicating quality.
 */
export interface BreakPoint {
  pos: number;    // character position
  score: number;  // base score (higher = better break point)
  type: string;   // for debugging: 'h1', 'h2', 'blank', etc.
}

/**
 * A region where a code fence exists (between ``` markers).
 * We should never split inside a code fence.
 */
export interface CodeFenceRegion {
  start: number;  // position of opening ```
  end: number;    // position of closing ``` (or document end if unclosed)
}

/**
 * Patterns for detecting break points in markdown documents.
 * Higher scores indicate better places to split.
 * Scores are spread wide so headings decisively beat lower-quality breaks.
 * Order matters for scoring - more specific patterns first.
 */
const BREAK_PATTERNS: [RegExp, number, string][] = [
  [/\n#{1}(?!#)/g, 100, 'h1'],     // # but not ##
  [/\n#{2}(?!#)/g, 90, 'h2'],      // ## but not ###
  [/\n#{3}(?!#)/g, 80, 'h3'],      // ### but not ####
  [/\n#{4}(?!#)/g, 70, 'h4'],      // #### but not #####
  [/\n#{5}(?!#)/g, 60, 'h5'],      // ##### but not ######
  [/\n#{6}(?!#)/g, 50, 'h6'],      // ######
  [/\n```/g, 80, 'codeblock'],     // code block boundary (same as h3)
  [/\n(?:---|\*\*\*|___)\s*\n/g, 60, 'hr'],  // horizontal rule
  [/\n\n+/g, 20, 'blank'],         // paragraph boundary
  [/\n[-*]\s/g, 5, 'list'],        // unordered list item
  [/\n\d+\.\s/g, 5, 'numlist'],    // ordered list item
  [/\n/g, 1, 'newline'],           // minimal break
];

/**
 * Scan text for all potential break points.
 * Returns sorted array of break points with higher-scoring patterns taking precedence
 * when multiple patterns match the same position.
 */
export function scanBreakPoints(text: string): BreakPoint[] {
  const points: BreakPoint[] = [];
  const seen = new Map<number, BreakPoint>();  // pos -> best break point at that pos

  for (const [pattern, score, type] of BREAK_PATTERNS) {
    for (const match of text.matchAll(pattern)) {
      const pos = match.index!;
      const existing = seen.get(pos);
      // Keep higher score if position already seen
      if (!existing || score > existing.score) {
        const bp = { pos, score, type };
        seen.set(pos, bp);
      }
    }
  }

  // Convert to array and sort by position
  for (const bp of seen.values()) {
    points.push(bp);
  }
  return points.sort((a, b) => a.pos - b.pos);
}

/**
 * Find all code fence regions in the text.
 * Code fences are delimited by ``` and we should never split inside them.
 */
export function findCodeFences(text: string): CodeFenceRegion[] {
  const regions: CodeFenceRegion[] = [];
  const fencePattern = /\n```/g;
  let inFence = false;
  let fenceStart = 0;

  for (const match of text.matchAll(fencePattern)) {
    if (!inFence) {
      fenceStart = match.index!;
      inFence = true;
    } else {
      regions.push({ start: fenceStart, end: match.index! + match[0].length });
      inFence = false;
    }
  }

  // Handle unclosed fence - extends to end of document
  if (inFence) {
    regions.push({ start: fenceStart, end: text.length });
  }

  return regions;
}

/**
 * Check if a position is inside a sorted, non-overlapping code fence region.
 * Uses binary search for O(log F) lookups on large documents.
 */
export function isInsideCodeFence(pos: number, fences: CodeFenceRegion[]): boolean {
  const len = fences.length;
  if (len === 0) return false;
  if (len <= 4) {
    for (let i = 0; i < len; i++) {
      const f = fences[i]!;
      if (pos > f.start && pos < f.end) return true;
    }
    return false;
  }
  let lo = 0;
  let hi = len - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >>> 1;
    const fence = fences[mid]!;
    if (pos <= fence.start) {
      hi = mid - 1;
    } else if (pos >= fence.end) {
      lo = mid + 1;
    } else {
      return true;
    }
  }
  return false;
}

/**
 * Find the best cut position using scored break points with distance decay.
 *
 * Uses squared distance for gentler early decay - headings far back still win
 * over low-quality breaks near the target. Uses binary search + moving fence
 * cursor over sorted breakPoints/codeFences for O(log B + W) per chunk.
 *
 * @param breakPoints - Pre-scanned break points from scanBreakPoints()
 * @param targetCharPos - The ideal cut position (e.g., maxChars boundary)
 * @param windowChars - How far back to search for break points (default ~200 tokens)
 * @param decayFactor - How much to penalize distance (0.7 = 30% score at window edge)
 * @param codeFences - Code fence regions to avoid splitting inside
 * @returns The best position to cut at
 */
export function findBestCutoff(
  breakPoints: BreakPoint[],
  targetCharPos: number,
  windowChars: number = CHUNK_WINDOW_CHARS,
  decayFactor: number = 0.7,
  codeFences: CodeFenceRegion[] = []
): number {
  const bpLen = breakPoints.length;
  if (bpLen === 0) return targetCharPos;

  const windowStart = targetCharPos - windowChars;
  let bestScore = -1;
  let bestPos = targetCharPos;

  // Binary search for the first breakpoint with pos >= windowStart.
  let lo = 0;
  let hi = bpLen;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (breakPoints[mid]!.pos < windowStart) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }

  // Binary search for the first code fence with end > windowStart, then advance monotonically.
  const fenceLen = codeFences.length;
  let fenceIdx = 0;
  if (fenceLen > 0) {
    let flo = 0;
    let fhi = fenceLen;
    while (flo < fhi) {
      const mid = (flo + fhi) >>> 1;
      if (codeFences[mid]!.end <= windowStart) {
        flo = mid + 1;
      } else {
        fhi = mid;
      }
    }
    fenceIdx = flo;
  }

  for (let i = lo; i < bpLen; i++) {
    const bp = breakPoints[i]!;
    if (bp.pos > targetCharPos) break;  // sorted, so we can stop

    // Skip break points inside code fences using moving cursor.
    if (fenceLen > 0) {
      while (fenceIdx < fenceLen && codeFences[fenceIdx]!.end <= bp.pos) {
        fenceIdx++;
      }
      if (fenceIdx < fenceLen) {
        const fence = codeFences[fenceIdx]!;
        if (bp.pos > fence.start && bp.pos < fence.end) continue;
      }
    }

    const distance = targetCharPos - bp.pos;
    // Squared distance decay: gentle early, steep late
    // At target: multiplier = 1.0
    // At 25% back: multiplier = 0.956
    // At 50% back: multiplier = 0.825
    // At 75% back: multiplier = 0.606
    // At window edge: multiplier = 0.3
    const normalizedDist = distance / windowChars;
    const multiplier = 1.0 - (normalizedDist * normalizedDist) * decayFactor;
    const finalScore = bp.score * multiplier;

    if (finalScore > bestScore) {
      bestScore = finalScore;
      bestPos = bp.pos;
    }
  }

  return bestPos;
}

// =============================================================================
// Chunk Strategy
// =============================================================================

export type ChunkStrategy = "auto" | "regex" | "semantic";

/**
 * Merge two sets of break points (e.g. regex + AST), keeping the highest
 * score at each position. Result is sorted by position.
 */
export function mergeBreakPoints(a: BreakPoint[], b: BreakPoint[]): BreakPoint[] {
  const seen = new Map<number, BreakPoint>();
  for (const bp of a) {
    const existing = seen.get(bp.pos);
    if (!existing || bp.score > existing.score) {
      seen.set(bp.pos, bp);
    }
  }
  for (const bp of b) {
    const existing = seen.get(bp.pos);
    if (!existing || bp.score > existing.score) {
      seen.set(bp.pos, bp);
    }
  }
  return Array.from(seen.values()).sort((a, b) => a.pos - b.pos);
}

/**
 * True if `pos` sits between a UTF-16 high surrogate (at pos-1) and a low
 * surrogate (at pos) — i.e. slicing at `pos` would split an astral-plane
 * character (emoji, etc.) into two unpaired surrogates.
 */
function isSurrogatePairBoundary(content: string, pos: number): boolean {
  if (pos <= 0 || pos >= content.length) return false;
  const high = content.charCodeAt(pos - 1);
  const low = content.charCodeAt(pos);
  return high >= 0xd800 && high <= 0xdbff && low >= 0xdc00 && low <= 0xdfff;
}

/**
 * Nudges `pos` off a surrogate-pair boundary so a slice ending or starting
 * at `pos` never contains an unpaired surrogate. Prefers retreating by one
 * code unit (excludes the pair from this slice, deferring it to the next
 * chunk); when that would violate forward progress (`pos - 1 <= floor`,
 * the caller-supplied lower bound, e.g. the previous chunk's start),
 * advances by one code unit instead (includes the whole pair in this
 * slice, slightly exceeding the caller's target width).
 *
 * Advancing is always safe: `isSurrogatePairBoundary` only returns true
 * for `pos < content.length`, so `pos + 1 <= content.length`; and every
 * call site already guarantees `pos > floor` before calling this function,
 * so `pos + 1 > floor` too. This means a surrogate pair is never split —
 * unlike a plain "give up and leave pos unchanged" fallback, which would
 * let recursive re-chunking (e.g. chunkDocumentByTokens shrinking maxChars
 * toward 1 for astral-dense content) reproduce the exact bug this exists
 * to prevent.
 */
function adjustSurrogateBoundary(content: string, pos: number, floor: number): number {
  if (!isSurrogatePairBoundary(content, pos)) return pos;
  const retreat = pos - 1;
  return retreat > floor ? retreat : pos + 1;
}

/**
 * Core chunk algorithm that operates on precomputed break points and code fences.
 * This is the shared implementation used by both regex-only and AST-aware chunking.
 */
export function chunkDocumentWithBreakPoints(
  content: string,
  breakPoints: BreakPoint[],
  codeFences: CodeFenceRegion[],
  maxChars: number = CHUNK_SIZE_CHARS,
  overlapChars: number = CHUNK_OVERLAP_CHARS,
  windowChars: number = CHUNK_WINDOW_CHARS
): { text: string; pos: number }[] {
  if (content.length <= maxChars) {
    return [{ text: content, pos: 0 }];
  }

  const chunks: { text: string; pos: number }[] = [];
  let charPos = 0;

  while (charPos < content.length) {
    const targetEndPos = Math.min(charPos + maxChars, content.length);
    let endPos = targetEndPos;

    if (endPos < content.length) {
      const bestCutoff = findBestCutoff(
        breakPoints,
        targetEndPos,
        windowChars,
        0.7,
        codeFences
      );

      if (bestCutoff > charPos && bestCutoff <= targetEndPos) {
        endPos = bestCutoff;
      }
    }

    if (endPos <= charPos) {
      endPos = Math.min(charPos + maxChars, content.length);
    }

    // Never slice through the middle of a surrogate pair (e.g. an emoji) —
    // an unpaired surrogate in the chunk text breaks JSON serialization for
    // remote embedding APIs.
    endPos = adjustSurrogateBoundary(content, endPos, charPos);

    chunks.push({ text: content.slice(charPos, endPos), pos: charPos });

    if (endPos >= content.length) {
      break;
    }
    charPos = endPos - overlapChars;
    const lastChunkPos = chunks.at(-1)!.pos;
    if (charPos <= lastChunkPos) {
      charPos = endPos;
    }
    charPos = adjustSurrogateBoundary(content, charPos, lastChunkPos);
  }

  return chunks;
}

/**
 * A typed query expansion result. Decoupled from llm.ts internal Queryable —
 * same shape, but store.ts owns its own public API type.
 *
 * - lex: keyword variant → routes to FTS only
 * - vec: semantic variant → routes to vector only
 * - hyde: hypothetical document → routes to vector only
 */
export type ExpandedQuery = {
  type: 'lex' | 'vec' | 'hyde';
  query: string;
  /** Optional line number for error reporting (CLI parser) */
  line?: number;
};

// =============================================================================
// Path utilities
// =============================================================================

export function homedir(): string {
  return qmdHomedir();
}

/**
 * Check if a path is absolute.
 * Supports:
 * - Unix paths: /path/to/file
 * - Windows native: C:\path or C:/path
 * - Git Bash: /c/path or /C/path (C-Z drives, excluding A/B floppy drives)
 * 
 * Note: /c without trailing slash is treated as Unix path (directory named "c"),
 * while /c/ or /c/path are treated as Git Bash paths (C: drive).
 */
export function isAbsolutePath(path: string): boolean {
  if (!path) return false;
  
  // Unix absolute path
  if (path.startsWith('/')) {
    // Check if it's a Git Bash style path like /c/ or /c/Users (C-Z only, not A or B)
    // Requires path[2] === '/' to distinguish from Unix paths like /c or /cache
    // Skipped on WSL where /c/ is a valid drvfs mount point, not a drive letter
    if (!isWSL() && path.length >= 3 && path[2] === '/') {
      const driveLetter = path[1];
      if (driveLetter && /[c-zC-Z]/.test(driveLetter)) {
        return true;
      }
    }
    // Any other path starting with / is Unix absolute
    return true;
  }
  
  // Windows native path: C:\ or C:/ (any letter A-Z)
  if (path.length >= 2 && /[a-zA-Z]/.test(path[0]!) && path[1] === ':') {
    return true;
  }
  
  return false;
}

/**
 * Normalize path separators to forward slashes.
 * Converts Windows backslashes to forward slashes.
 */
export function normalizePathSeparators(path: string): string {
  return path.replace(/\\/g, '/');
}

/**
 * Detect if running inside WSL (Windows Subsystem for Linux).
 * On WSL, paths like /c/work/... are valid drvfs mount points, not Git Bash paths.
 */
function isWSL(): boolean {
  return !!(process.env.WSL_DISTRO_NAME || process.env.WSL_INTEROP);
}

/**
 * Get the relative path from a prefix.
 * Returns null if path is not under prefix.
 * Returns empty string if path equals prefix.
 */
export function getRelativePathFromPrefix(path: string, prefix: string): string | null {
  // Empty prefix is invalid
  if (!prefix) {
    return null;
  }
  
  const normalizedPath = normalizePathSeparators(path);
  const normalizedPrefix = normalizePathSeparators(prefix);
  
  // Ensure prefix ends with / for proper matching
  const prefixWithSlash = !normalizedPrefix.endsWith('/') 
    ? normalizedPrefix + '/' 
    : normalizedPrefix;
  
  // Exact match
  if (normalizedPath === normalizedPrefix) {
    return '';
  }
  
  // Check if path starts with prefix
  if (normalizedPath.startsWith(prefixWithSlash)) {
    return normalizedPath.slice(prefixWithSlash.length);
  }
  
  return null;
}

export function resolve(...paths: string[]): string {
  if (paths.length === 0) {
    throw new Error("resolve: at least one path segment is required");
  }
  
  // Normalize all paths to use forward slashes
  const normalizedPaths = paths.map(normalizePathSeparators);
  
  let result = '';
  let windowsDrive = '';
  
  // Check if first path is absolute
  const firstPath = normalizedPaths[0]!;
  if (isAbsolutePath(firstPath)) {
    result = firstPath;
    
    // Extract Windows drive letter if present
    if (firstPath.length >= 2 && /[a-zA-Z]/.test(firstPath[0]!) && firstPath[1] === ':') {
      windowsDrive = firstPath.slice(0, 2);
      result = firstPath.slice(2);
    } else if (!isWSL() && firstPath.startsWith('/') && firstPath.length >= 3 && firstPath[2] === '/') {
      // Git Bash style: /c/ -> C: (C-Z drives only, not A or B)
      // Skipped on WSL where /c/ is a valid drvfs mount point, not a drive letter
      const driveLetter = firstPath[1];
      if (driveLetter && /[c-zC-Z]/.test(driveLetter)) {
        windowsDrive = driveLetter.toUpperCase() + ':';
        result = firstPath.slice(2);
      }
    }
  } else {
    // Start with PWD or cwd, then append the first relative path
    const pwd = normalizePathSeparators(process.env.PWD || process.cwd());
    
    // Extract Windows drive from PWD if present
    if (pwd.length >= 2 && /[a-zA-Z]/.test(pwd[0]!) && pwd[1] === ':') {
      windowsDrive = pwd.slice(0, 2);
      result = pwd.slice(2) + '/' + firstPath;
    } else {
      result = pwd + '/' + firstPath;
    }
  }
  
  // Process remaining paths
  for (let i = 1; i < normalizedPaths.length; i++) {
    const p = normalizedPaths[i]!;
    if (isAbsolutePath(p)) {
      // Absolute path replaces everything
      result = p;
      
      // Update Windows drive if present
      if (p.length >= 2 && /[a-zA-Z]/.test(p[0]!) && p[1] === ':') {
        windowsDrive = p.slice(0, 2);
        result = p.slice(2);
      } else if (!isWSL() && p.startsWith('/') && p.length >= 3 && p[2] === '/') {
        // Git Bash style (C-Z drives only, not A or B)
        // Skipped on WSL where /c/ is a valid drvfs mount point, not a drive letter
        const driveLetter = p[1];
        if (driveLetter && /[c-zC-Z]/.test(driveLetter)) {
          windowsDrive = driveLetter.toUpperCase() + ':';
          result = p.slice(2);
        } else {
          windowsDrive = '';
        }
      } else {
        windowsDrive = '';
      }
    } else {
      // Relative path - append
      result = result + '/' + p;
    }
  }
  
  // Normalize . and .. components
  const parts = result.split('/').filter(Boolean);
  const normalized: string[] = [];
  for (const part of parts) {
    if (part === '..') {
      normalized.pop();
    } else if (part !== '.') {
      normalized.push(part);
    }
  }
  
  // Build final path
  const finalPath = '/' + normalized.join('/');
  
  // Prepend Windows drive if present
  if (windowsDrive) {
    return windowsDrive + finalPath;
  }
  
  return finalPath;
}

// Flag to indicate production mode (set by qmd.ts at startup)
let _productionMode = false;

export function enableProductionMode(): void {
  _productionMode = true;
}

/** Reset production mode flag — only for testing. */
export function _resetProductionModeForTesting(): void {
  _productionMode = false;
}

export function getDefaultDbPath(indexName: string = "index"): string {
  // Always allow override via INDEX_PATH (for testing)
  if (process.env.INDEX_PATH) {
    return process.env.INDEX_PATH;
  }

  // In non-production mode (tests), require explicit path
  if (!_productionMode) {
    throw new Error(
      "Database path not set. Tests must set INDEX_PATH env var or use createStore() with explicit path. " +
      "This prevents tests from accidentally writing to the global index."
    );
  }

  const cacheDir = process.env.XDG_CACHE_HOME || resolve(homedir(), ".cache");
  const qmdCacheDir = resolve(cacheDir, "qmd");
  try { mkdirSync(qmdCacheDir, { recursive: true }); } catch { }
  return resolve(qmdCacheDir, `${indexName}.sqlite`);
}

export function getPwd(): string {
  return process.env.PWD || process.cwd();
}

export function getRealPath(path: string): string {
  try {
    return realpathSync(path);
  } catch {
    return resolve(path);
  }
}

/**
 * True if `target` is `dir` or a descendant, after resolving symlinks.
 * Used to keep indexing and qmd:// filesystem resolution inside a collection.
 */
export function isPathInsideDir(dir: string, target: string): boolean {
  const realDir = getRealPath(dir);
  try {
    return getRelativePathFromPrefix(realpathSync(target), realDir) !== null;
  } catch {
    // Unreadable or dangling: realpath fails. Compare lexically so a mode-0
    // file inside the collection is not treated as an escape (macOS /var vs
    // /private/var). Readable out-of-tree symlinks still hit the try path.
    return getRelativePathFromPrefix(resolve(target), resolve(dir)) !== null;
  }
}


// =============================================================================
// Virtual Path Utilities (qmd://)
// =============================================================================

export type VirtualPath = {
  collectionName: string;
  path: string;  // relative path within collection
  indexName?: string;
};

/**
 * Normalize explicit virtual path formats to standard qmd:// format.
 * Only handles paths that are already explicitly virtual:
 * - qmd://collection/path.md (already normalized)
 * - qmd:////collection/path.md (extra slashes - normalize)
 * - //collection/path.md (missing qmd: prefix - add it)
 *
 * Does NOT handle:
 * - collection/path.md (bare paths - could be filesystem relative)
 * - :linenum suffix (should be parsed separately before calling this)
 */
export function normalizeVirtualPath(input: string): string {
  let path = input.trim();

  // Handle qmd:// with extra slashes: qmd:////collection/path -> qmd://collection/path
  if (path.startsWith('qmd:')) {
    // Remove qmd: prefix and normalize slashes
    path = path.slice(4);
    // Remove leading slashes and re-add exactly two
    path = path.replace(/^\/+/, '');
    return `qmd://${path}`;
  }

  // Handle //collection/path (missing qmd: prefix)
  if (path.startsWith('//')) {
    path = path.replace(/^\/+/, '');
    return `qmd://${path}`;
  }

  // Return as-is for other cases (filesystem paths, docids, bare collection/path, etc.)
  return path;
}

/**
 * Parse a virtual path like "qmd://collection-name/path/to/file.md"
 * into its components.
 * Also supports collection root: "qmd://collection-name/" or "qmd://collection-name"
 */
export function parseVirtualPath(virtualPath: string): VirtualPath | null {
  // Normalize the path first
  const normalized = normalizeVirtualPath(virtualPath);
  const [pathPart = normalized, queryString = ""] = normalized.split("?");

  // Match: qmd://collection-name[/optional-path]
  // Allows: qmd://name, qmd://name/, qmd://name/path
  const match = pathPart.match(/^qmd:\/\/([^\/]+)\/?(.*)$/);
  if (!match?.[1]) return null;
  const indexName = new URLSearchParams(queryString).get("index")?.trim() || undefined;
  return {
    collectionName: match[1],
    path: match[2] ?? '',  // Empty string for collection root
    ...(indexName ? { indexName } : {}),
  };
}

/**
 * Build a virtual path from collection name and relative path.
 */
export function buildVirtualPath(collectionName: string, path: string, indexName?: string): string {
  const base = `qmd://${collectionName}/${path}`;
  return indexName ? `${base}?index=${encodeURIComponent(indexName)}` : base;
}

/**
 * Check if a path is explicitly a virtual path.
 * Only recognizes explicit virtual path formats:
 * - qmd://collection/path.md
 * - //collection/path.md
 *
 * Does NOT consider bare collection/path.md as virtual - that should be
 * handled separately by checking if the first component is a collection name.
 */
export function isVirtualPath(path: string): boolean {
  const trimmed = path.trim();

  // Explicit qmd:// prefix (with any number of slashes)
  if (trimmed.startsWith('qmd:')) return true;

  // //collection/path format (missing qmd: prefix)
  if (trimmed.startsWith('//')) return true;

  return false;
}

/**
 * Resolve a virtual path to absolute filesystem path.
 */
export function resolveVirtualPath(db: Database, virtualPath: string): string | null {
  const parsed = parseVirtualPath(virtualPath);
  if (!parsed) return null;

  const coll = getStoreCollection(db, parsed.collectionName);
  if (!coll || coll.projected) return null;

  const resolved = resolve(coll.path, parsed.path);
  if (!isPathInsideDir(coll.path, resolved)) return null;
  return resolved;
}

/**
 * Convert an absolute filesystem path to a virtual path.
 * Returns null if the file is not in any indexed collection.
 */
export function toVirtualPath(db: Database, absolutePath: string): string | null {
  // Get all collections from DB
  const collections = getStoreCollections(db);

  // Find which collection this absolute path belongs to
  for (const coll of collections) {
    if (coll.projected) continue;
    if (absolutePath.startsWith(coll.path + '/') || absolutePath === coll.path) {
      // Extract relative path
      const relativePath = absolutePath.startsWith(coll.path + '/')
        ? absolutePath.slice(coll.path.length + 1)
        : '';

      // Verify this document exists in the database
      const doc = db.prepare(`
        SELECT d.path
        FROM documents d
        WHERE d.collection = ? AND d.path = ? AND d.active = 1
        LIMIT 1
      `).get(coll.name, relativePath) as { path: string } | null;

      if (doc) {
        return buildVirtualPath(coll.name, relativePath);
      }
    }
  }

  return null;
}

// =============================================================================
// Database initialization
// =============================================================================


function createSqliteVecUnavailableError(reason: string): Error {
  return new Error(
    "sqlite-vec extension is unavailable. " +
    `${reason}. ` +
    "Install Homebrew SQLite so the sqlite-vec extension can be loaded, " +
    "and set BREW_PREFIX if Homebrew is installed in a non-standard location."
  );
}

let _sqliteVecUnavailableReason: string | null = null;

function getErrorMessage(err: unknown): string {
  return err instanceof Error ? err.message : String(err);
}

export function verifySqliteVecLoaded(db: Database): void {
  try {
    const row = db.prepare(`SELECT vec_version() AS version`).get() as { version?: string } | null;
    if (!row?.version || typeof row.version !== "string") {
      throw new Error("vec_version() returned no version");
    }
  } catch (err) {
    const message = getErrorMessage(err);
    throw createSqliteVecUnavailableError(`sqlite-vec probe failed (${message})`);
  }
}

let _sqliteVecAvailable: boolean | null = null;

const CJK_CHAR_PATTERN = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/u;
const CJK_RUN_PATTERN = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]+/gu;
const FTS_CJK_NORMALIZED_VERSION = "1";

// Schema version 1 introduced single-write FTS sync triggers; schema version 2
// introduces the Phase 4 embedding ledger (`LEDGER_SCHEMA_VERSION`).
const FTS_TRIGGERS_SCHEMA_VERSION = 1;
const STORE_SCHEMA_VERSION = LEDGER_SCHEMA_VERSION;

/**
 * FTS5's unicode61 tokenizer does not segment CJK text into searchable words.
 * Normalize CJK runs by spacing every character so exact CJK queries can be
 * translated into phrase queries while Latin text keeps the default tokenizer.
 */
export function normalizeCjkForFTS(text: string): string {
  return text.replace(CJK_RUN_PATTERN, run => ` ${Array.from(run).join(' ')} `);
}

function containsCjk(text: string): boolean {
  return CJK_CHAR_PATTERN.test(text);
}

function splitPunctuatedTerm(term: string): string[] {
  return normalizeCjkForFTS(term)
    .split(/[^\p{L}\p{M}\p{N}'_]+/u)
    .map(part => sanitizeFTS5Term(part))
    .filter(Boolean);
}

function sanitizeFTS5Phrase(phrase: string): string {
  // Split internal punctuation separators (., /, :, @, -, etc.) into adjacent
  // phrase tokens matching how the porter unicode61 tokenizer indexes them (#757, #9).
  return splitPunctuatedTerm(phrase).join(' ');
}

// Single-write FTS (B8): TypeScript write helpers populate CJK-normalized FTS rows
// once via writeDocumentFts(). Drop the legacy raw documents_ai / documents_au
// triggers that wrote un-normalized rows only for rebuildDocumentFTS() to delete
// and rewrite them, keeping only lightweight delete/deactivation cleanup triggers.
function installFtsSyncTriggers(db: Database): void {
  db.exec(`DROP TRIGGER IF EXISTS documents_ai`);
  db.exec(`DROP TRIGGER IF EXISTS documents_au`);

  db.exec(`DROP TRIGGER IF EXISTS documents_ad`);
  db.exec(`
    CREATE TRIGGER documents_ad AFTER DELETE ON documents BEGIN
      DELETE FROM documents_fts WHERE rowid = old.id;
    END
  `);

  db.exec(`DROP TRIGGER IF EXISTS documents_au_deactivate`);
  db.exec(`
    CREATE TRIGGER documents_au_deactivate AFTER UPDATE OF active ON documents
    WHEN new.active = 0
    BEGIN
      DELETE FROM documents_fts WHERE rowid = old.id;
    END
  `);
}

function ftsSyncTriggersAreCurrent(db: Database): boolean {
  if (getLedgerSchemaVersion(db) < FTS_TRIGGERS_SCHEMA_VERSION) return false;
  const rows = db.prepare(
    `SELECT name FROM sqlite_master WHERE type = 'trigger' AND tbl_name = 'documents'`
  ).all() as { name: string }[];
  const names = new Set(rows.map(r => r.name));
  return !names.has("documents_ai")
    && !names.has("documents_au")
    && names.has("documents_ad")
    && names.has("documents_au_deactivate");
}

function applyFtsSyncTriggers(db: Database): void {
  if (ftsSyncTriggersAreCurrent(db)) return;
  db.exec(`BEGIN IMMEDIATE`);
  try {
    if (!ftsSyncTriggersAreCurrent(db)) {
      installFtsSyncTriggers(db);
      if (getLedgerSchemaVersion(db) < FTS_TRIGGERS_SCHEMA_VERSION) {
        db.exec(`PRAGMA user_version = ${FTS_TRIGGERS_SCHEMA_VERSION}`);
      }
    }
    db.exec(`COMMIT`);
  } catch (err) {
    db.exec(`ROLLBACK`);
    throw err;
  }
}

/**
 * True when documents_fts is the current standalone (filepath, title, body)
 * table. Older schemas used fts5(name, body, content='documents'), and
 * CREATE VIRTUAL TABLE IF NOT EXISTS will not replace them. A CJK rebuild
 * then runs `DELETE FROM documents_fts`, which FTS5 compiles against the
 * external content table as `SELECT T.name FROM documents AS T` — documents
 * has no `name` column, so open throws `no such column: T.name` (#792).
 *
 * sqlite_master.sql is the usual signal, but PRAGMA table_info is the live
 * virtual-table schema: a leftover `name` column with no `filepath` is never
 * current, even if CREATE IF NOT EXISTS rewrote the sql text.
 */
function documentsFtsColumnNames(db: Database): string[] {
  try {
    const cols = db.prepare(`PRAGMA table_info(documents_fts)`).all() as { name?: string }[];
    return cols.map(c => (c.name ?? "").toLowerCase()).filter(Boolean);
  } catch {
    return [];
  }
}

function documentsFtsSchemaIsCurrent(db: Database): boolean {
  const row = db.prepare(
    `SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'documents_fts'`
  ).get() as { sql?: string } | undefined | null;
  const sql = (row?.sql ?? "").toLowerCase().replace(/\s+/g, "");
  if (!sql.includes("filepath") || !sql.includes("title") || sql.includes("content=")) {
    return false;
  }
  const names = new Set(documentsFtsColumnNames(db));
  return names.has("filepath") && names.has("title") && names.has("body") && !names.has("name");
}

function isAlreadyExistsError(err: unknown): boolean {
  return /already exists/i.test(getErrorMessage(err));
}

function documentsFtsExists(db: Database): boolean {
  const row = db.prepare(
    `SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'documents_fts'`
  ).get() as { name?: string } | undefined | null;
  return Boolean(row?.name);
}

// FTS5 CREATE VIRTUAL TABLE IF NOT EXISTS is not atomic across WAL connections.
// Two first-open processes can both observe a missing table on their schema
// snapshot; the loser then throws `table documents_fts already exists`
// (Bun/macOS CI). IF NOT EXISTS still helps the uncontended path, and a
// concurrent "already exists" is treated as success when the table is present.
const DOCUMENTS_FTS_DDL = `
  CREATE VIRTUAL TABLE IF NOT EXISTS documents_fts USING fts5(
    filepath, title, body,
    tokenize='porter unicode61'
  )
`;

function createDocumentsFtsTable(db: Database): void {
  try {
    db.exec(DOCUMENTS_FTS_DDL);
  } catch (err) {
    if (!isAlreadyExistsError(err) || !documentsFtsExists(db)) throw err;
  }
}

function recreateDocumentsFts(db: Database): void {
  db.exec(`DROP TRIGGER IF EXISTS documents_ai`);
  db.exec(`DROP TRIGGER IF EXISTS documents_ad`);
  db.exec(`DROP TRIGGER IF EXISTS documents_au`);
  db.exec(`DROP TRIGGER IF EXISTS documents_au_deactivate`);
  db.exec(`DROP TABLE IF EXISTS documents_fts`);
  createDocumentsFtsTable(db);
  db.exec(`DELETE FROM store_config WHERE key = 'fts_cjk_normalized_version'`);
}

// Missing-table create and legacy-schema repair share one IMMEDIATE
// transaction with a double-checked read, matching applyFtsSyncTriggers:
// the DROP+CREATE (or first CREATE) is atomic across connections, and
// losers skip once any process has published the current table.
function ensureDocumentsFtsSchema(db: Database): void {
  if (documentsFtsSchemaIsCurrent(db)) return;
  db.exec(`BEGIN IMMEDIATE`);
  try {
    if (!documentsFtsSchemaIsCurrent(db)) {
      if (documentsFtsExists(db)) {
        recreateDocumentsFts(db);
        // recreateDocumentsFts dropped the sync triggers. applyFtsSyncTriggers
        // only reinstalls them when user_version is stale, so a DB that already
        // has the current user_version would otherwise be left untriggered.
        if (getLedgerSchemaVersion(db) >= FTS_TRIGGERS_SCHEMA_VERSION) {
          installFtsSyncTriggers(db);
        }
      } else {
        createDocumentsFtsTable(db);
      }
    }
    db.exec(`COMMIT`);
  } catch (err) {
    db.exec(`ROLLBACK`);
    throw err;
  }
}

function cjkRebuildVersion(db: Database): string | undefined {
  const version = db.prepare(`SELECT value FROM store_config WHERE key = 'fts_cjk_normalized_version'`).get() as { value?: string } | undefined;
  return version?.value;
}

function quoteSqlIdentifier(identifier: string): string {
  return `"${identifier.replace(/"/g, '""')}"`;
}

function dropTableIfExists(db: Database, tableName: string): void {
  db.exec(`DROP TABLE IF EXISTS ${quoteSqlIdentifier(tableName)}`);
}

function rebuildFTSForCjkNormalization(db: Database): void {
  // Repair leftover content-external FTS *before* the version check or the
  // later `DELETE FROM documents_fts`. A stamped CJK version with a legacy
  // `name` column would otherwise skip the rebuild, and DELETE still compiles
  // as SELECT T.name FROM documents (#792).
  ensureDocumentsFtsSchema(db);
  if (cjkRebuildVersion(db) === FTS_CJK_NORMALIZED_VERSION) return;

  // Clean up the legacy fixed-name shadow table left by an interrupted older
  // rebuild implementation. New concurrent rebuilds use per-process names below.
  dropTableIfExists(db, "documents_fts_rebuild");

  // Stream rows from disk and build into a per-process shadow FTS table. A fixed
  // shadow name made concurrent cold opens collide (`database is locked`, then
  // `no such table: documents_fts_rebuild`) before the schema version could be
  // stamped. The final live-table swap is protected by BEGIN IMMEDIATE and a
  // double-checked version read, so only one process publishes the rebuild.
  const BATCH_SIZE = 500;
  const rebuildTable = `documents_fts_rebuild_${process.pid}_${Date.now()}_${Math.random().toString(36).slice(2)}`;
  const quotedRebuildTable = quoteSqlIdentifier(rebuildTable);

  try {
    db.exec(`
      CREATE VIRTUAL TABLE ${quotedRebuildTable} USING fts5(
        filepath, title, body,
        tokenize='porter unicode61'
      )
    `);

    type FtsRow = { id: number; collection: string; path: string; title: string; body: string };

    const insert = db.prepare(`INSERT INTO ${quotedRebuildTable}(rowid, filepath, title, body) VALUES (?, ?, ?, ?)`);

    // The transaction closes over a mutable `batch` buffer rather than taking the
    // batch as an argument: the wrapper's transaction() type only accepts scalar
    // SQLiteValue args, and we want each commit to wrap a bounded set of inserts.
    let batch: FtsRow[] = [];
    const flushBatch = db.transaction(() => {
      for (const row of batch) {
        insert.run(
          row.id,
          normalizeCjkForFTS(`${row.collection}/${row.path}`),
          normalizeCjkForFTS(row.title),
          normalizeCjkForFTS(row.body)
        );
      }
    });

    // Pull bounded batches and finalize each SELECT before starting the insert
    // transaction. Holding a better-sqlite3 iterator open while beginning a
    // transaction on the same connection raises "database is busy".
    const selectBatch = db.prepare(`
      SELECT d.id, d.collection, d.path, d.title, content.doc as body
      FROM documents d
      JOIN content ON content.hash = d.hash
      WHERE d.active = 1
        AND d.id > ?
      ORDER BY d.id
      LIMIT ?
    `);

    let lastId = 0;
    for (;;) {
      batch = selectBatch.all(lastId, BATCH_SIZE) as FtsRow[];
      if (batch.length === 0) break;
      flushBatch();
      lastId = batch[batch.length - 1]!.id;
    }

    // Atomic publish: copy the completed shadow index into the live table and
    // stamp the version while holding the writer lock. If another process won
    // the race while this one was building its shadow, skip the publish and only
    // drop this process's private shadow table.
    db.exec(`BEGIN IMMEDIATE`);
    try {
      if (cjkRebuildVersion(db) !== FTS_CJK_NORMALIZED_VERSION) {
        db.exec(`DELETE FROM documents_fts`);
        db.exec(
          `INSERT INTO documents_fts(rowid, filepath, title, body)
           SELECT rowid, filepath, title, body FROM ${quotedRebuildTable}`
        );
        db.prepare(`
          INSERT OR REPLACE INTO store_config(key, value)
          VALUES ('fts_cjk_normalized_version', ?)
        `).run(FTS_CJK_NORMALIZED_VERSION);
      }
      db.exec(`COMMIT`);
    } catch (err) {
      db.exec(`ROLLBACK`);
      throw err;
    }
  } finally {
    dropTableIfExists(db, rebuildTable);
  }
}

const dbPathByConnection = new WeakMap<Database, string>();

function initializeDatabase(db: Database, dbPath?: string): void {
  if (dbPath) {
    dbPathByConnection.set(db, dbPath);
  }
  // Forward-compat gate: refuse writes on DBs written by a newer QMD schema version.
  assertSchemaVersionSupported(db, STORE_SCHEMA_VERSION);

  try {
    loadSqliteVec(db);
    verifySqliteVecLoaded(db);
    _sqliteVecAvailable = true;
    _sqliteVecUnavailableReason = null;
  } catch (err) {
    // sqlite-vec is optional — vector search won't work but FTS is fine
    _sqliteVecAvailable = false;
    _sqliteVecUnavailableReason = getErrorMessage(err);
    console.warn(_sqliteVecUnavailableReason);
  }
  db.exec("PRAGMA foreign_keys = ON");

  // Drop legacy tables that are now managed in YAML
  db.exec(`DROP TABLE IF EXISTS path_contexts`);
  db.exec(`DROP TABLE IF EXISTS collections`);

  // Content-addressable storage - the source of truth for document content
  db.exec(`
    CREATE TABLE IF NOT EXISTS content (
      hash TEXT PRIMARY KEY,
      doc TEXT NOT NULL,
      created_at TEXT NOT NULL,
      byte_length INTEGER
    )
  `);
  ensureContentByteLengthColumn(db);

  // Documents table - file system layer mapping virtual paths to content hashes
  // Collections are now managed in ~/.config/qmd/index.yml
  db.exec(`
    CREATE TABLE IF NOT EXISTS documents (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      collection TEXT NOT NULL,
      path TEXT NOT NULL,
      title TEXT NOT NULL,
      hash TEXT NOT NULL,
      created_at TEXT NOT NULL,
      modified_at TEXT NOT NULL,
      active INTEGER NOT NULL DEFAULT 1,
      FOREIGN KEY (hash) REFERENCES content(hash) ON DELETE CASCADE,
      UNIQUE(collection, path)
    )
  `);

  db.exec(`
    CREATE TABLE IF NOT EXISTS file_observations (
      document_id INTEGER PRIMARY KEY REFERENCES documents(id) ON DELETE CASCADE,
      size_bytes INTEGER NOT NULL,
      mtime_ns TEXT NOT NULL,
      normalizer_version TEXT NOT NULL
    )
  `);

  db.exec(`CREATE INDEX IF NOT EXISTS idx_documents_collection ON documents(collection, active)`);
  db.exec(`CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(hash)`);
  db.exec(`CREATE INDEX IF NOT EXISTS idx_documents_path ON documents(path, active)`);

  db.exec(`
    CREATE TABLE IF NOT EXISTS collection_generations (
      collection TEXT PRIMARY KEY,
      generation INTEGER NOT NULL DEFAULT 0,
      updated_at TEXT NOT NULL
    )
  `);

  // Cache table for LLM API calls
  db.exec(`
    CREATE TABLE IF NOT EXISTS llm_cache (
      hash TEXT PRIMARY KEY,
      result TEXT NOT NULL,
      created_at TEXT NOT NULL
    )
  `);

  // Content vectors. Avoid PRAGMA schema probes during startup; legacy vector
  // columns are repaired lazily when a vector/embedding query first needs them.
  db.exec(`
    CREATE TABLE IF NOT EXISTS content_vectors (
      hash TEXT NOT NULL,
      seq INTEGER NOT NULL DEFAULT 0,
      pos INTEGER NOT NULL DEFAULT 0,
      chunk_len INTEGER NOT NULL DEFAULT 0,
      model TEXT NOT NULL,
      embed_fingerprint TEXT NOT NULL DEFAULT '',
      total_chunks INTEGER NOT NULL DEFAULT 1,
      embedded_at TEXT NOT NULL,
      PRIMARY KEY (hash, seq)
    )
  `);

  ensureContentVectorsStatusIndex(db);

  ensureEmptyEmbeddingTable(db);

  ensureEmbeddingInputCacheTables(db);

  // Store collections — makes the DB self-contained (no external config needed)
  db.exec(`
    CREATE TABLE IF NOT EXISTS store_collections (
      name TEXT PRIMARY KEY,
      path TEXT NOT NULL,
      pattern TEXT NOT NULL DEFAULT '**/*.md',
      ignore_patterns TEXT,
      include_by_default INTEGER DEFAULT 1,
      update_command TEXT,
      context TEXT,
      projected INTEGER NOT NULL DEFAULT 0
    )
  `);
  ensureProjectedCollectionColumn(db);

  // Store config — key-value metadata (e.g. config_hash for sync optimization)
  db.exec(`
    CREATE TABLE IF NOT EXISTS store_config (
      key TEXT PRIMARY KEY,
      value TEXT
    )
  `);

  // FTS - index filepath (collection/path), title, and content.
  // Do not CREATE VIRTUAL TABLE here as an autocommit statement: FTS5
  // IF NOT EXISTS races under WAL (see createDocumentsFtsTable).
  ensureDocumentsFtsSchema(db);
  applyFtsSyncTriggers(db);

  rebuildFTSForCjkNormalization(db);

  // Phase 4 v1 -> v2 embedding ledger migration (creates <dbPath>.pre-v2.bak on
  // disk when migrating v1 vectors, backfills embed_spaces/chunk_vectors/vec_s<id>/
  // doc_manifests/manifest_chunks, keeps legacy tables intact, sets user_version = 2).
  migrateToEmbeddingLedger(db, {
    dbPath,
    resolveFormatFp: computeEmbeddingSpaceFingerprint,
    isSemanticFingerprint: (modelId, embedFingerprint) =>
      embedFingerprint !== "" && embedFingerprint === getEmbeddingFingerprint(modelId, "semantic"),
  });
}

// =============================================================================
// Store Collections — DB accessor functions
// =============================================================================

const contentByteLengthColumnCache = new WeakMap<Database, boolean>();

function hasContentByteLengthColumn(db: Database): boolean {
  const cached = contentByteLengthColumnCache.get(db);
  if (cached !== undefined) return cached;
  const exists = !!db.prepare(
    "SELECT 1 FROM pragma_table_info('content') WHERE name = 'byte_length'"
  ).get();
  contentByteLengthColumnCache.set(db, exists);
  return exists;
}

function contentByteLengthExpr(db: Database, alias: string = "content"): string {
  return hasContentByteLengthColumn(db)
    ? `COALESCE(${alias}.byte_length, length(CAST(${alias}.doc AS BLOB)))`
    : `length(CAST(${alias}.doc AS BLOB))`;
}

function ensureContentByteLengthColumn(db: Database): void {
  const hasCol = () => !!db.prepare(
    "SELECT 1 FROM pragma_table_info('content') WHERE name = 'byte_length'"
  ).get();
  if (hasCol()) {
    contentByteLengthColumnCache.set(db, true);
    return;
  }
  db.transaction(() => {
    if (!hasCol()) {
      db.exec("ALTER TABLE content ADD COLUMN byte_length INTEGER");
    }
  }).immediate();
  contentByteLengthColumnCache.set(db, true);
}

function ensureProjectedCollectionColumn(db: Database): void {
  const hasProjectedColumn = () => !!db.prepare(
    "SELECT 1 FROM pragma_table_info('store_collections') WHERE name = 'projected'"
  ).get();
  if (hasProjectedColumn()) return;
  db.transaction(() => {
    if (!hasProjectedColumn()) {
      db.exec("ALTER TABLE store_collections ADD COLUMN projected INTEGER NOT NULL DEFAULT 0");
    }
  }).immediate();
}

type StoreCollectionRow = {
  name: string;
  path: string;
  pattern: string;
  ignore_patterns: string | null;
  include_by_default: number;
  update_command: string | null;
  context: string | null;
  projected: number;
};

function rowToNamedCollection(row: StoreCollectionRow): NamedCollection {
  return {
    name: row.name,
    path: row.path,
    pattern: row.pattern,
    ...(row.ignore_patterns ? { ignore: JSON.parse(row.ignore_patterns) as string[] } : {}),
    ...(row.include_by_default === 0 ? { includeByDefault: false } : {}),
    ...(row.update_command ? { update: row.update_command } : {}),
    ...(row.context ? { context: JSON.parse(row.context) as ContextMap } : {}),
    ...(row.projected === 1 ? { projected: true } : {}),
  };
}

export function getStoreCollections(db: Database): NamedCollection[] {
  const rows = db.prepare(`SELECT * FROM store_collections`).all() as StoreCollectionRow[];
  return rows.map(rowToNamedCollection);
}

export function getStoreCollection(db: Database, name: string): NamedCollection | null {
  const row = db.prepare(`SELECT * FROM store_collections WHERE name = ?`).get(name) as StoreCollectionRow | null | undefined;
  if (row == null) return null;
  return rowToNamedCollection(row);
}

export function getStoreGlobalContext(db: Database): string | undefined {
  const row = db.prepare(`SELECT value FROM store_config WHERE key = 'global_context'`).get() as { value: string } | null | undefined;
  if (row == null) return undefined;
  return row.value || undefined;
}

const EMBEDDING_CHUNK_STRATEGY_KEY = "embedding_chunk_strategy";

export function getEmbeddingChunkStrategy(db: Database): ChunkStrategy {
  const row = db.prepare(`SELECT value FROM store_config WHERE key = ?`).get(EMBEDDING_CHUNK_STRATEGY_KEY) as { value: string } | null | undefined;
  return row?.value === "auto" || row?.value === "semantic" || row?.value === "regex"
    ? row.value
    : "regex";
}

function setEmbeddingChunkStrategy(db: Database, strategy: ChunkStrategy): void {
  db.prepare(`
    INSERT INTO store_config (key, value) VALUES (?, ?)
    ON CONFLICT(key) DO UPDATE SET value = excluded.value
  `).run(EMBEDDING_CHUNK_STRATEGY_KEY, strategy);
}

export function getStoreContexts(db: Database): Array<{ collection: string; path: string; context: string }> {
  const results: Array<{ collection: string; path: string; context: string }> = [];

  // Global context
  const globalCtx = getStoreGlobalContext(db);
  if (globalCtx) {
    results.push({ collection: "*", path: "/", context: globalCtx });
  }

  // Collection contexts
  const rows = db.prepare(`SELECT name, context FROM store_collections WHERE context IS NOT NULL`).all() as { name: string; context: string }[];
  for (const row of rows) {
    const ctxMap = JSON.parse(row.context) as ContextMap;
    for (const [path, context] of Object.entries(ctxMap)) {
      results.push({ collection: row.name, path, context });
    }
  }

  return results;
}

export function upsertStoreCollection(db: Database, name: string, collection: CollectionConfig["collections"][string]): void {
  db.prepare(`
    INSERT INTO store_collections (name, path, pattern, ignore_patterns, include_by_default, update_command, context, projected)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(name) DO UPDATE SET
      path = excluded.path,
      pattern = excluded.pattern,
      ignore_patterns = excluded.ignore_patterns,
      include_by_default = excluded.include_by_default,
      update_command = excluded.update_command,
      context = excluded.context,
      projected = excluded.projected
  `).run(
    name,
    collection.path ?? "",
    collection.pattern || '**/*.md',
    collection.ignore ? JSON.stringify(collection.ignore) : null,
    collection.includeByDefault === false ? 0 : 1,
    collection.update || null,
    collection.context ? JSON.stringify(collection.context) : null,
    collection.projected ? 1 : 0,
  );
}

export function deleteStoreCollection(db: Database, name: string): boolean {
  const result = db.prepare(`DELETE FROM store_collections WHERE name = ?`).run(name);
  return result.changes > 0;
}

function renameStoreCollection(db: Database, oldName: string, newName: string): boolean {
  // Check target doesn't exist
  const existing = db.prepare(`SELECT name FROM store_collections WHERE name = ?`).get(newName) as { name: string } | null | undefined;
  if (existing != null) {
    throw new Error(`Collection '${newName}' already exists`);
  }

  const result = db.prepare(`UPDATE store_collections SET name = ? WHERE name = ?`).run(newName, oldName);
  return result.changes > 0;
}

export function updateStoreContext(db: Database, collectionName: string, path: string, text: string): boolean {
  const row = db.prepare(`SELECT context FROM store_collections WHERE name = ?`).get(collectionName) as { context: string | null } | null | undefined;
  if (row == null) return false;

  const ctxMap: ContextMap = row.context ? JSON.parse(row.context) : {};
  ctxMap[path] = text;
  db.prepare(`UPDATE store_collections SET context = ? WHERE name = ?`).run(JSON.stringify(ctxMap), collectionName);
  return true;
}

export function removeStoreContext(db: Database, collectionName: string, path: string): boolean {
  const row = db.prepare(`SELECT context FROM store_collections WHERE name = ?`).get(collectionName) as { context: string | null } | null | undefined;
  if (row == null) return false;
  if (!row.context) return false;

  const ctxMap: ContextMap = JSON.parse(row.context);
  if (!(path in ctxMap)) return false;

  delete ctxMap[path];
  const newCtx = Object.keys(ctxMap).length > 0 ? JSON.stringify(ctxMap) : null;
  db.prepare(`UPDATE store_collections SET context = ? WHERE name = ?`).run(newCtx, collectionName);
  return true;
}

export function setStoreGlobalContext(db: Database, value: string | undefined): void {
  if (value === undefined) {
    db.prepare(`DELETE FROM store_config WHERE key = 'global_context'`).run();
  } else {
    db.prepare(`INSERT INTO store_config (key, value) VALUES ('global_context', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value`).run(value);
  }
}

/**
 * Sync external config (YAML/inline) into SQLite store_collections.
 * External config always wins. Skips sync if config hash hasn't changed.
 */
export function syncConfigToDb(db: Database, config: CollectionConfig): void {
  // Config sync can be called on an older DB before a Store has opened it.
  ensureProjectedCollectionColumn(db);
  const configJson = JSON.stringify(config);
  const hash = createHash('sha256').update(configJson).digest('hex');

  db.transaction(() => {
    const existingHash = db.prepare(`SELECT value FROM store_config WHERE key = 'config_hash'`).get() as { value: string } | null | undefined;
    if (existingHash != null && existingHash.value === hash) {
      return; // Config unchanged, skip sync
    }

    const configNames = new Set(Object.keys(config.collections));
    for (const [name, coll] of Object.entries(config.collections)) {
      upsertStoreCollection(db, name, coll);
    }

    const dbCollections = db.prepare(`SELECT name FROM store_collections`).all() as { name: string }[];
    for (const row of dbCollections) {
      if (!configNames.has(row.name)) {
        db.prepare(`DELETE FROM store_collections WHERE name = ?`).run(row.name);
      }
    }

    if (config.global_context !== undefined) {
      setStoreGlobalContext(db, config.global_context);
    } else {
      setStoreGlobalContext(db, undefined);
    }

    db.prepare(`INSERT INTO store_config (key, value) VALUES ('config_hash', ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value`).run(hash);
  }).immediate();
}


function isSqliteVecAvailable(): boolean {
  return _sqliteVecAvailable === true;
}

function ensureVecTableInternal(db: Database, dimensions: number): void {
  if (!_sqliteVecAvailable) {
    throw createSqliteVecUnavailableError(
      _sqliteVecUnavailableReason ?? "vector operations require a SQLite build with extension loading support"
    );
  }
  const tableInfo = db.prepare(`SELECT sql FROM sqlite_master WHERE type='table' AND name='vectors_vec'`).get() as { sql: string } | null;
  if (tableInfo) {
    const match = tableInfo.sql.match(/float\[(\d+)\]/);
    const hasHashSeq = tableInfo.sql.includes('hash_seq');
    const hasCosine = tableInfo.sql.includes('distance_metric=cosine');
    const existingDims = match?.[1] ? parseInt(match[1], 10) : null;
    if (existingDims === dimensions && hasHashSeq && hasCosine) return;
    if (existingDims !== null && existingDims !== dimensions) {
      throw new Error(
        `Embedding dimension mismatch: existing vectors are ${existingDims}d but the current model produces ${dimensions}d. ` +
        `Run 'qmd embed -f' to re-embed with the new model.`
      );
    }
    db.exec("DROP TABLE IF EXISTS vectors_vec");
  }
  db.exec(`CREATE VIRTUAL TABLE vectors_vec USING vec0(hash_seq TEXT PRIMARY KEY, embedding float[${dimensions}] distance_metric=cosine)`);
}

// =============================================================================
// Store Factory
// =============================================================================

export type Store = {
  db: Database;
  dbPath: string;
  /** Optional LlamaCpp instance for this store (overrides the global singleton) */
  llm?: LlamaCpp;
  close: () => void;
  ensureVecTable: (dimensions: number) => void;

  // Index health
  getHashesNeedingEmbedding: (model?: string) => number;
  getIndexHealth: (model?: string) => IndexHealthInfo;
  getStatus: (model?: string) => IndexStatus;

  // Caching
  getCacheKey: typeof getCacheKey;
  getCachedResult: (cacheKey: string) => string | null;
  setCachedResult: (cacheKey: string, result: string) => void;
  clearCache: () => void;

  // Cleanup and maintenance
  deleteLLMCache: () => number;
  deleteInactiveDocuments: () => number;
  cleanupOrphanedContent: () => number;
  cleanupOrphanedVectors: () => number;
  vacuumDatabase: () => void;

  // Context
  getContextForFile: (filepath: string) => string | null;
  getContextForPath: (collectionName: string, path: string) => string | null;
  getCollectionByName: (name: string) => { name: string; pwd: string; glob_pattern: string } | null;
  getCollectionsWithoutContext: () => { name: string; pwd: string; doc_count: number }[];
  getTopLevelPathsWithoutContext: (collectionName: string) => string[];

  // Virtual paths
  parseVirtualPath: typeof parseVirtualPath;
  buildVirtualPath: typeof buildVirtualPath;
  isVirtualPath: typeof isVirtualPath;
  resolveVirtualPath: (virtualPath: string) => string | null;
  toVirtualPath: (absolutePath: string) => string | null;

  // Search
  searchFTS: (query: string, limit?: number, collectionName?: string | readonly string[], allowedPaths?: AllowedPathScopeInput) => SearchResult[];
  searchVec: (query: string, model: string, limit?: number, collectionName?: string | readonly string[], session?: ILLMSession, precomputedEmbedding?: number[], trace?: VectorSearchTrace, allowedPaths?: AllowedPathScopeInput, onEmbedError?: (error: EmbedError) => void) => Promise<SearchResult[]>;

  // Query expansion & reranking
  expandQuery: (query: string, model?: string) => Promise<ExpandedQuery[]>;
  /** Drop the cached expansion for a query so the next call regenerates. */
  invalidateExpansionCache: (query: string) => void;
  rerank: (query: string, documents: { file: string; text: string }[], model?: string, intent?: string) => Promise<{ file: string; score: number }[]>;

  // Document retrieval
  findDocument: (filename: string, options?: { includeBody?: boolean }) => DocumentResult | DocumentLookupError;
  getDocumentBody: (doc: DocumentResult | { filepath: string }, fromLine?: number, maxLines?: number) => string | null;
  findDocuments: (pattern: string, options?: { includeBody?: boolean; maxBytes?: number }) => { docs: MultiGetResult[]; errors: string[] };

  // Fuzzy matching and docid lookup
  findSimilarFiles: (query: string, maxDistance?: number, limit?: number) => string[];
  matchFilesByGlob: (pattern: string) => { filepath: string; displayPath: string; bodyLength: number }[];
  findDocumentByDocid: (docid: string) => { filepath: string; hash: string } | null;

  // Document indexing operations
  insertContent: (hash: string, content: string, createdAt: string) => void;
  insertDocument: (collectionName: string, path: string, title: string, hash: string, createdAt: string, modifiedAt: string) => void;
  findActiveDocument: (collectionName: string, path: string) => { id: number; hash: string; title: string } | null;
  findOrMigrateLegacyDocument: (collectionName: string, path: string) => { id: number; hash: string; title: string } | null;
  updateDocumentTitle: (documentId: number, title: string, modifiedAt: string) => void;
  updateDocument: (documentId: number, title: string, hash: string, modifiedAt: string) => void;
  deactivateDocument: (collectionName: string, path: string) => void;
  getActiveDocumentPaths: (collectionName: string) => string[];

  // Vector/embedding operations
  getHashesForEmbedding: () => { hash: string; body: string; path: string }[];
  clearAllEmbeddings: () => void;
  insertEmbedding: (hash: string, seq: number, pos: number, embedding: Float32Array, model: string, embeddedAt: string, totalChunks?: number, fingerprint?: string, chunkLen?: number) => void;
};

// =============================================================================
// Reindex & Embed — pure-logic functions for SDK and CLI
// =============================================================================

/**
 * Re-index a single collection by scanning the filesystem and updating the database.
 * Pure function — no console output, no db lifecycle management.
 * Delegates to the unified CollectionReconciler in src/sync/reconcile.ts.
 */
export async function reindexCollection(
  store: Store,
  collectionPath: string,
  globPattern: string,
  collectionName: string,
  options?: {
    ignorePatterns?: string[];
    onProgress?: (info: ReindexProgress) => void;
    /** Files per batch before yielding to the event loop (default 8; 0 disables). */
    yieldEveryFiles?: number;
    /** Change detection strategy ('stat' skips reading unchanged files; 'hash' always hashes). */
    changeDetection?: ChangeDetectionMode;
  }
): Promise<ReindexResult> {
  return reconcileCollection(
    {
      db: store.db,
      splitGlobMask,
      getStoreCollection,
      getRealPath,
      resolvePath: resolve,
      normalizePathSeparators,
      isPathInsideDir,
      normalizeContentForIndex,
      hashContent,
      extractTitle,
      findOrMigrateLegacyDocument,
      updateDocumentTitle,
      insertContent,
      updateDocument,
      insertDocument: insertDocumentReturningId,
      bumpCollectionGeneration,
      getActiveDocumentPaths,
      cleanupOrphanedContent,
      cleanupOrphanedVectors,
    },
    collectionPath,
    globPattern,
    collectionName,
    options,
  );
}

const CONTENT_VECTOR_DESIRED_COLUMNS: { name: string; definition: string }[] = [
  { name: "seq", definition: "INTEGER NOT NULL DEFAULT 0" },
  { name: "pos", definition: "INTEGER NOT NULL DEFAULT 0" },
  { name: "chunk_len", definition: "INTEGER NOT NULL DEFAULT 0" },
  { name: "model", definition: "TEXT NOT NULL DEFAULT ''" },
  { name: "embed_fingerprint", definition: "TEXT NOT NULL DEFAULT ''" },
  { name: "total_chunks", definition: "INTEGER NOT NULL DEFAULT 1" },
  { name: "embedded_at", definition: "TEXT NOT NULL DEFAULT ''" },
];

function isContentVectorColumnError(error: unknown): boolean {
  const message = error instanceof Error ? error.message : String(error);
  if (!/(no such column|has no column named)/i.test(message)) {
    return false;
  }
  return CONTENT_VECTOR_DESIRED_COLUMNS.some(col => message.includes(col.name));
}

/**
 * Covering index for the embedding-status aggregations over content_vectors
 * (getHashesNeedingEmbedding and the legacy-fingerprint scans). Without it,
 * SQLite materializes a transient "automatic covering index" over the whole
 * table on every execution — measured at ~3.3s per call on an 81k-row index,
 * and the MCP server runs that query synchronously inside every `initialize`.
 * Legacy databases can predate the (model, embed_fingerprint, total_chunks)
 * columns: skip creation there so startup stays probe-free, and let
 * runContentVectorColumnRepairs() add the index right after it adds the
 * missing columns.
 */
function ensureContentVectorsStatusIndex(db: Database): void {
  try {
    db.exec(`
      CREATE INDEX IF NOT EXISTS idx_content_vectors_model_fingerprint
      ON content_vectors(model, embed_fingerprint, hash, total_chunks)
    `);
  } catch (error) {
    if (!isContentVectorColumnError(error)) {
      throw error;
    }
  }
}

function runContentVectorColumnRepairs(db: Database): void {
  for (const column of CONTENT_VECTOR_DESIRED_COLUMNS) {
    try {
      db.exec(`ALTER TABLE content_vectors ADD COLUMN ${column.name} ${column.definition}`);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      // The repair series is intentionally idempotent: most columns should
      // already exist, and another caller may have repaired a missing column
      // between the failed query and this ALTER series.
      if (!message.includes("duplicate column name")) {
        throw error;
      }
    }
  }
  ensureContentVectorsStatusIndex(db);
}

function ensureEmptyEmbeddingTable(db: Database): void {
  // A successful semantic pass can intentionally produce no searchable chunks.
  db.exec(`CREATE TABLE IF NOT EXISTS content_embedding_empty (
    hash TEXT NOT NULL REFERENCES content(hash) ON DELETE CASCADE,
    model TEXT NOT NULL,
    embed_fingerprint TEXT NOT NULL,
    PRIMARY KEY (hash, model, embed_fingerprint)
  )`);
}

function withLazyContentVectorMigration<T>(db: Database, operation: () => T): T {
  let repaired = false;
  let repairedEmpty = false;
  while (true) {
    try {
      return operation();
    } catch (error) {
      if (!repairedEmpty && error instanceof Error && /no such table: (?:main\.)?content_embedding_empty/u.test(error.message)) {
        ensureEmptyEmbeddingTable(db);
        repairedEmpty = true;
        continue;
      }
      if (repaired || !isContentVectorColumnError(error)) {
        throw error;
      }
      runContentVectorColumnRepairs(db);
      repaired = true;
    }
  }
}

/**
 * Stored source spans for lexical chunk selection (A1).
 *
 * Only returns a complete, contiguous (`seq = 0..N-1`) span set for a single
 * `(model, embed_fingerprint)` group where every span has valid bounds
 * (`pos >= 0`, `chunk_len > 0`, `pos + chunk_len <= doc.length`), `rows.length`
 * satisfies `total_chunks`, and (for non-semantic spans when `doc` is supplied)
 * the spans cover the document body without truncated tails or gaps.
 * Interrupted or partial embeds return `[]` so callers fall back to deterministic chunking.
 */
export function getStoredChunkSpans(
  db: Database,
  hash: string,
  options?: { model?: string; fingerprint?: string; doc?: string },
): { pos: number; chunk_len: number }[] {
  if (hasLedgerTables(db)) {
    let spaceId: number | undefined;
    let shouldCheckLedger = true;
    if (options?.model !== undefined) {
      const space = findEmbedSpace(db, options.model, computeEmbeddingSpaceFingerprint(options.model));
      if (space) {
        spaceId = space.id;
      } else {
        shouldCheckLedger = false;
      }
    }
    if (shouldCheckLedger) {
      const ledgerSpans = getServingManifestSpans(db, hash, spaceId);
      if (ledgerSpans && ledgerSpans.length > 0) {
        const docLength = options?.doc?.length;
        const valid = ledgerSpans.every(
          span => span.pos >= 0 && span.len > 0 && (docLength === undefined || span.pos + span.len <= docLength),
        );
        if (valid) {
          return ledgerSpans
            .map(span => ({ pos: span.pos, chunk_len: span.len }))
            .sort((a, b) => a.pos - b.pos);
        }
      }
    }
  }

  return withLazyContentVectorMigration(db, () => {
    type SpanRow = {
      seq: number;
      pos: number;
      chunk_len: number;
      total_chunks: number;
      model: string;
      embed_fingerprint: string;
    };
    const allRows = db.prepare(
      "SELECT seq, pos, chunk_len, total_chunks, model, embed_fingerprint FROM content_vectors WHERE hash = ? ORDER BY seq",
    ).all<SpanRow>(hash);
    if (allRows.length === 0) return [];

    // Prefer the current (model, fingerprint) group when available; otherwise
    // only accept a single unambiguous (model, fingerprint) group.
    let rows = allRows;
    if (options?.model !== undefined && options?.fingerprint !== undefined) {
      const matching = allRows.filter(
        r => r.model === options.model && r.embed_fingerprint === options.fingerprint,
      );
      if (matching.length > 0) {
        rows = matching;
      }
    }
    const firstModel = rows[0]!.model;
    const firstFingerprint = rows[0]!.embed_fingerprint;
    if (rows.some(r => r.model !== firstModel || r.embed_fingerprint !== firstFingerprint)) {
      return [];
    }

    // Verify contiguous seq = 0..N-1 and completeness against total_chunks.
    let maxTotalChunks = 0;
    let explicitTotalChunks: number | null = null;
    const docLength = options?.doc?.length;
    for (let i = 0; i < rows.length; i++) {
      const row = rows[i]!;
      if (row.seq !== i) return [];
      if (!Number.isInteger(row.total_chunks) || row.total_chunks < 1) return [];
      if (row.total_chunks > 1) {
        if (explicitTotalChunks !== null && explicitTotalChunks !== row.total_chunks) return [];
        explicitTotalChunks = row.total_chunks;
      }
      if (row.total_chunks > maxTotalChunks) maxTotalChunks = row.total_chunks;
      if (row.pos < 0 || row.chunk_len <= 0) return [];
      if (docLength !== undefined && row.pos + row.chunk_len > docLength) return [];
    }
    if (rows.length < maxTotalChunks) return [];
    if (explicitTotalChunks !== null && rows.length !== explicitTotalChunks) return [];

    const ordered = rows
      .map(r => ({ pos: r.pos, chunk_len: r.chunk_len }))
      .sort((a, b) => a.pos - b.pos);

    // For non-semantic chunking, verify the spans cover the document without
    // non-whitespace gaps or an uncovered tail (catches partial embeds even when
    // total_chunks defaulted to 1).
    if (options?.doc !== undefined) {
      const isSemantic = firstFingerprint !== ""
        && firstFingerprint === getEmbeddingFingerprint(firstModel, "semantic");
      if (!isSemantic) {
        let coveredEnd = 0;
        for (const span of ordered) {
          if (span.pos > coveredEnd && options.doc.slice(coveredEnd, span.pos).trim().length > 0) {
            return [];
          }
          const spanEnd = span.pos + span.chunk_len;
          if (spanEnd > coveredEnd) coveredEnd = spanEnd;
        }
        if (options.doc.slice(coveredEnd).trim().length > 0) {
          return [];
        }
      }
    }

    return ordered;
  });
}

function isHashSharedWithOtherCollection(db: Database, hash: string, collection: string): boolean {
  return db.prepare(`
    SELECT 1 FROM documents
    WHERE hash = ? AND active = 1 AND collection != ?
    LIMIT 1
  `).get(hash, collection) != null;
}

function hasEmbeddingVectorsFor(db: Database, hash: string, model: string, fingerprint: string): boolean {
  const space = findEmbedSpace(db, model, computeEmbeddingSpaceFingerprint(model));
  if (space) {
    const ledgerRow = db.prepare(`
      SELECT 1 FROM doc_manifests
      WHERE doc_hash = ? AND space_id = ? AND chunker_fp = ? AND state = 'complete' AND last_error IS NULL
      LIMIT 1
    `).get(hash, space.id, fingerprint);
    return ledgerRow != null;
  }
  if (hasLegacyMigrationRan(db)) {
    return false;
  }
  return withLazyContentVectorMigration(db, () => db.prepare(`
    SELECT 1 FROM content_vectors
    WHERE hash = ? AND model = ? AND embed_fingerprint = ?
    LIMIT 1
  `).get(hash, model, fingerprint) != null);
}

function shouldProtectSharedHash(
  db: Database,
  hash: string,
  targetModel: string,
  targetFingerprint: string,
  protection?: ScopedHashProtection,
): boolean {
  if (!protection) return false;
  if (targetModel === protection.activeModel && targetFingerprint === protection.activeFingerprint) {
    return false;
  }
  return isHashSharedWithOtherCollection(db, hash, protection.collection)
    && hasEmbeddingVectorsFor(db, hash, protection.activeModel, protection.activeFingerprint);
}

function getForcedEmbeddingDocs(
  db: Database,
  collection?: string,
  model: string = DEFAULT_EMBED_MODEL,
  chunkStrategy: ChunkStrategy = getEmbeddingChunkStrategy(db),
): PendingEmbeddingDoc[] {
  const fingerprint = getEmbeddingFingerprint(model, chunkStrategy);
  const bytesExpr = contentByteLengthExpr(db, "c");
  if (!collection) {
    return db.prepare(`
      SELECT d.hash, MIN(d.path) as path, ${bytesExpr} as bytes
      FROM documents d
      JOIN content c ON d.hash = c.hash
      WHERE d.active = 1
      GROUP BY d.hash
      ORDER BY MIN(d.path)
    `).all() as PendingEmbeddingDoc[];
  }
  const space = findEmbedSpace(db, model, computeEmbeddingSpaceFingerprint(model));
  if (space) {
    // Mirror clearAllEmbeddings(db, collection): exclusive hashes are always
    // re-embedded on force; shared hashes are only included if pending.
    return db.prepare(`
      SELECT d.hash, MIN(d.path) as path, ${bytesExpr} as bytes
      FROM documents d
      JOIN content c ON d.hash = c.hash
      LEFT JOIN doc_manifests m
        ON m.doc_hash = d.hash
        AND m.space_id = ?
        AND m.chunker_fp = ?
        AND m.state IN ('complete', 'empty')
        AND m.last_error IS NULL
      WHERE d.active = 1
        AND d.collection = ?
        AND (
          NOT EXISTS (
            SELECT 1 FROM documents d2
            WHERE d2.hash = d.hash AND d2.active = 1 AND d2.collection != d.collection
          )
          OR m.id IS NULL
        )
      GROUP BY d.hash
      ORDER BY MIN(d.path)
    `).all(space.id, fingerprint, collection) as PendingEmbeddingDoc[];
  }
  if (hasLegacyMigrationRan(db)) {
    return withLazyContentVectorMigration(db, () => {
      db.prepare(`SELECT 1 FROM content_vectors WHERE embed_fingerprint = '' LIMIT 0`).get();
      return db.prepare(`
        SELECT d.hash, MIN(d.path) as path, ${bytesExpr} as bytes
        FROM documents d
        JOIN content c ON d.hash = c.hash
        LEFT JOIN content_embedding_empty e ON e.hash = d.hash AND e.model = ? AND e.embed_fingerprint = ?
        WHERE d.active = 1
          AND d.collection = ?
          AND (
            NOT EXISTS (
              SELECT 1 FROM documents d2
              WHERE d2.hash = d.hash AND d2.active = 1 AND d2.collection != d.collection
            )
            OR e.hash IS NULL
          )
        GROUP BY d.hash
        ORDER BY MIN(d.path)
      `).all(model, fingerprint, collection) as PendingEmbeddingDoc[];
    });
  }
  return withLazyContentVectorMigration(db, () => {
    // Mirror clearAllEmbeddings(db, collection): exclusive hashes are always
    // re-embedded on force; shared hashes are only included if pending.
    return db.prepare(`
      SELECT d.hash, MIN(d.path) as path, ${bytesExpr} as bytes
      FROM documents d
      JOIN content c ON d.hash = c.hash
      LEFT JOIN (
        SELECT hash, COUNT(*) AS chunk_count, MAX(total_chunks) AS expected_chunks
        FROM content_vectors
        WHERE model = ? AND embed_fingerprint = ?
        GROUP BY hash, model, embed_fingerprint
      ) v ON d.hash = v.hash
      LEFT JOIN content_embedding_empty e ON e.hash = d.hash AND e.model = ? AND e.embed_fingerprint = ?
      WHERE d.active = 1
        AND d.collection = ?
        AND (
          NOT EXISTS (
            SELECT 1 FROM documents d2
            WHERE d2.hash = d.hash AND d2.active = 1 AND d2.collection != d.collection
          )
          OR (e.hash IS NULL AND (v.hash IS NULL OR v.chunk_count < v.expected_chunks))
        )
      GROUP BY d.hash
      ORDER BY MIN(d.path)
    `).all(model, fingerprint, model, fingerprint, collection) as PendingEmbeddingDoc[];
  });
}

function hasVectorsOutsideScopedClear(db: Database, collection: string): boolean {
  const exclusiveSubquery = `
    SELECT DISTINCT d.hash
    FROM documents d
    WHERE d.collection = ? AND d.active = 1
      AND NOT EXISTS (
        SELECT 1 FROM documents d2
        WHERE d2.hash = d.hash AND d2.active = 1 AND d2.collection != d.collection
      )
  `;
  if (hasLedgerTables(db)) {
    const outsideLedger = db.prepare(`
      SELECT 1 FROM doc_manifests m
      WHERE m.state = 'complete'
        AND m.doc_hash NOT IN (${exclusiveSubquery})
      LIMIT 1
    `).get(collection);
    if (outsideLedger != null) return true;
    if (hasLegacyMigrationRan(db)) return false;
  }
  return withLazyContentVectorMigration(db, () => db.prepare(`
    SELECT 1 FROM content_vectors cv
    WHERE cv.hash NOT IN (${exclusiveSubquery})
    LIMIT 1
  `).get(collection) != null);
}

function getPendingEmbeddingDocs(
  db: Database,
  collection?: string,
  model: string = DEFAULT_EMBED_MODEL,
  chunkStrategy: ChunkStrategy = getEmbeddingChunkStrategy(db),
): PendingEmbeddingDoc[] {
  const collectionFilter = collection ? `AND d.collection = ?` : ``;
  const fingerprint = getEmbeddingFingerprint(model, chunkStrategy);
  const bytesExpr = contentByteLengthExpr(db, "c");
  const space = findEmbedSpace(db, model, computeEmbeddingSpaceFingerprint(model));
  if (space) {
    const stmt = db.prepare(`
      SELECT d.hash, MIN(d.path) as path, ${bytesExpr} as bytes
      FROM documents d
      JOIN content c ON d.hash = c.hash
      LEFT JOIN doc_manifests m
        ON m.doc_hash = d.hash
        AND m.space_id = ?
        AND m.chunker_fp = ?
        AND m.state IN ('complete', 'empty')
        AND m.last_error IS NULL
      WHERE d.active = 1
        AND m.id IS NULL
        ${collectionFilter}
      GROUP BY d.hash
      ORDER BY MIN(d.path)
    `);
    return (collection ? stmt.all(space.id, fingerprint, collection) : stmt.all(space.id, fingerprint)) as PendingEmbeddingDoc[];
  }
  if (hasLegacyMigrationRan(db)) {
    return withLazyContentVectorMigration(db, () => {
      db.prepare(`SELECT 1 FROM content_vectors WHERE embed_fingerprint = '' LIMIT 0`).get();
      const stmt = db.prepare(`
        SELECT d.hash, MIN(d.path) as path, ${bytesExpr} as bytes
        FROM documents d
        JOIN content c ON d.hash = c.hash
        LEFT JOIN content_embedding_empty e ON e.hash = d.hash AND e.model = ? AND e.embed_fingerprint = ?
        WHERE d.active = 1
          AND e.hash IS NULL
          ${collectionFilter}
        GROUP BY d.hash
        ORDER BY MIN(d.path)
      `);
      return (collection ? stmt.all(model, fingerprint, collection) : stmt.all(model, fingerprint)) as PendingEmbeddingDoc[];
    });
  }
  return withLazyContentVectorMigration(db, () => {
    const stmt = db.prepare(`
      SELECT d.hash, MIN(d.path) as path, ${bytesExpr} as bytes
      FROM documents d
      JOIN content c ON d.hash = c.hash
      LEFT JOIN (
        SELECT hash, model, COUNT(*) AS chunk_count, MAX(total_chunks) AS expected_chunks
        FROM content_vectors
        WHERE model = ? AND embed_fingerprint = ?
        GROUP BY hash, model, embed_fingerprint
      ) v ON d.hash = v.hash
      LEFT JOIN content_embedding_empty e ON e.hash = d.hash AND e.model = ? AND e.embed_fingerprint = ?
      WHERE d.active = 1
        AND e.hash IS NULL
        AND (v.hash IS NULL OR v.chunk_count < v.expected_chunks)
        ${collectionFilter}
      GROUP BY d.hash
      ORDER BY MIN(d.path)
    `);
    return (collection ? stmt.all(model, fingerprint, model, fingerprint, collection) : stmt.all(model, fingerprint, model, fingerprint)) as PendingEmbeddingDoc[];
  });
}

function getEmbeddingDocsForBatch(db: Database, batch: PendingEmbeddingDoc[]): EmbeddingDoc[] {
  if (batch.length === 0) return [];

  const placeholders = batch.map(() => "?").join(",");
  const rows = db.prepare(`
    SELECT hash, doc as body
    FROM content
    WHERE hash IN (${placeholders})
  `).all(...batch.map(doc => doc.hash)) as { hash: string; body: string }[];
  const bodyByHash = new Map(rows.map(row => [row.hash, row.body]));

  return batch.map((doc) => ({
    ...doc,
    body: bodyByHash.get(doc.hash) ?? "",
  }));
}

/**
 * Generate vector embeddings for documents that need them.
 * Pure function — no console output, no db lifecycle management.
 * Uses the store's LlamaCpp instance if set, otherwise the global singleton.
 */
export async function generateEmbeddings(
  store: Store,
  options?: EmbedOptions
): Promise<EmbedResult> {
  const db = store.db;
  return runEmbedJob(
    {
      db,
      getLlm: () => getLlm(store),
      defaultEmbedModel: DEFAULT_EMBED_MODEL,
      defaultMaxDocsPerBatch: DEFAULT_EMBED_MAX_DOCS_PER_BATCH,
      defaultMaxBatchBytes: DEFAULT_EMBED_MAX_BATCH_BYTES,
      chunkSizeTokens: CHUNK_SIZE_TOKENS,
      chunkOverlapTokens: CHUNK_OVERLAP_TOKENS,
      chunkWindowTokens: CHUNK_WINDOW_TOKENS,
      ensureVecTable: (dimensions) => store.ensureVecTable(dimensions),
      getEmbeddingChunkStrategy: () => getEmbeddingChunkStrategy(db),
      setEmbeddingChunkStrategy: (strategy) => setEmbeddingChunkStrategy(db, strategy),
      getEmbeddingFingerprint: (model, chunkStrategy) => getEmbeddingFingerprint(model, chunkStrategy),
      getForcedEmbeddingDocs: (collection, model, chunkStrategy) => getForcedEmbeddingDocs(db, collection, model, chunkStrategy),
      getPendingEmbeddingDocs: (collection, model, chunkStrategy) => getPendingEmbeddingDocs(db, collection, model, chunkStrategy),
      shouldProtectSharedHash: (hash, targetModel, targetFingerprint, protection) =>
        shouldProtectSharedHash(db, hash, targetModel, targetFingerprint, protection),
      hasVectorsOutsideScopedClear: (collection) => hasVectorsOutsideScopedClear(db, collection),
      clearAllEmbeddings: (collection) => clearAllEmbeddings(db, collection),
      getEmbeddingDocsForBatch: (batch) => getEmbeddingDocsForBatch(db, batch),
      extractTitle,
      chunkDocumentByTokens,
    },
    options,
  );
}

/**
 * Create a new store instance with the given database path.
 * If no path is provided, uses the default path (~/.cache/qmd/index.sqlite).
 *
 * @param dbPath - Path to the SQLite database file
 * @returns Store instance with all methods bound to the database
 */
export function createStore(dbPath?: string): Store {
  const resolvedPath = dbPath || getDefaultDbPath();
  const db = openDatabase(resolvedPath);
  try {
    initializeDatabase(db, resolvedPath);
  } catch (err) {
    db.close();
    throw err;
  }

  const store: Store = {
    db,
    dbPath: resolvedPath,
    close: () => db.close(),
    ensureVecTable: (dimensions: number) => ensureVecTableInternal(db, dimensions),

    // Index health
    getHashesNeedingEmbedding: (model?: string) => getHashesNeedingEmbedding(db, undefined, model ?? store.llm?.embedModelName ?? DEFAULT_EMBED_MODEL),
    getIndexHealth: (model?: string) => getIndexHealth(db, model ?? store.llm?.embedModelName ?? DEFAULT_EMBED_MODEL),
    getStatus: (model?: string) => getStatus(db, model ?? store.llm?.embedModelName ?? DEFAULT_EMBED_MODEL),

    // Caching
    getCacheKey,
    getCachedResult: (cacheKey: string) => getCachedResult(db, cacheKey),
    setCachedResult: (cacheKey: string, result: string) => setCachedResult(db, cacheKey, result),
    clearCache: () => clearCache(db),

    // Cleanup and maintenance
    deleteLLMCache: () => deleteLLMCache(db),
    deleteInactiveDocuments: () => deleteInactiveDocuments(db),
    cleanupOrphanedContent: () => cleanupOrphanedContent(db),
    cleanupOrphanedVectors: () => cleanupOrphanedVectors(db),
    vacuumDatabase: () => vacuumDatabase(db),

    // Context
    getContextForFile: (filepath: string) => getContextForFile(db, filepath),
    getContextForPath: (collectionName: string, path: string) => getContextForPath(db, collectionName, path),
    getCollectionByName: (name: string) => getCollectionByName(db, name),
    getCollectionsWithoutContext: () => getCollectionsWithoutContext(db),
    getTopLevelPathsWithoutContext: (collectionName: string) => getTopLevelPathsWithoutContext(db, collectionName),

    // Virtual paths
    parseVirtualPath,
    buildVirtualPath,
    isVirtualPath,
    resolveVirtualPath: (virtualPath: string) => resolveVirtualPath(db, virtualPath),
    toVirtualPath: (absolutePath: string) => toVirtualPath(db, absolutePath),

    // Search
    searchFTS: (query, limit, collectionName, allowedPaths) => searchFTS(db, query, limit, collectionName, allowedPaths),
    searchVec: (query: string, model: string, limit?: number, collectionName?: string | readonly string[], session?: ILLMSession, precomputedEmbedding?: number[], trace?: VectorSearchTrace, allowedPaths?: AllowedPathScopeInput, onEmbedError?: (error: EmbedError) => void) => searchVec(db, query, model, limit, collectionName, session, precomputedEmbedding, getLlm(store), trace, allowedPaths, onEmbedError),

    // Query expansion & reranking
    expandQuery: (query: string, model?: string) => expandQuery(query, model ?? store.llm?.generateModelName ?? DEFAULT_QUERY_MODEL, db, store.llm),
    invalidateExpansionCache: (query: string) => deleteExpansionCacheEntry(db, query, store.llm?.generateModelName ?? DEFAULT_QUERY_MODEL),
    rerank: (query: string, documents: { file: string; text: string }[], model?: string, intent?: string) => {
      // Cache keys must use the resolved rerank model (store.llm or the global
      // singleton from models.rerank). Falling back to DEFAULT_RERANK_MODEL when
      // store.llm is unset made keys stable across config swaps (#764).
      const llm = getLlm(store);
      return rerank(query, documents, model ?? llm.rerankModelName ?? DEFAULT_RERANK_MODEL, db, intent, llm);
    },

    // Document retrieval
    findDocument: (filename: string, options?: { includeBody?: boolean }) => findDocument(db, filename, options),
    getDocumentBody: (doc: DocumentResult | { filepath: string }, fromLine?: number, maxLines?: number) => getDocumentBody(db, doc, fromLine, maxLines),
    findDocuments: (pattern: string, options?: { includeBody?: boolean; maxBytes?: number }) => findDocuments(db, pattern, options),

    // Fuzzy matching and docid lookup
    findSimilarFiles: (query: string, maxDistance?: number, limit?: number) => findSimilarFiles(db, query, maxDistance, limit),
    matchFilesByGlob: (pattern: string) => matchFilesByGlob(db, pattern),
    findDocumentByDocid: (docid: string) => findDocumentByDocid(db, docid),

    // Document indexing operations
    insertContent: (hash: string, content: string, createdAt: string) => insertContent(db, hash, content, createdAt),
    insertDocument: (collectionName: string, path: string, title: string, hash: string, createdAt: string, modifiedAt: string) => insertDocument(db, collectionName, path, title, hash, createdAt, modifiedAt),
    findActiveDocument: (collectionName: string, path: string) => findActiveDocument(db, collectionName, path),
    findOrMigrateLegacyDocument: (collectionName: string, path: string) => findOrMigrateLegacyDocument(db, collectionName, path),
    updateDocumentTitle: (documentId: number, title: string, modifiedAt: string) => updateDocumentTitle(db, documentId, title, modifiedAt),
    updateDocument: (documentId: number, title: string, hash: string, modifiedAt: string) => updateDocument(db, documentId, title, hash, modifiedAt),
    deactivateDocument: (collectionName: string, path: string) => deactivateDocument(db, collectionName, path),
    getActiveDocumentPaths: (collectionName: string) => getActiveDocumentPaths(db, collectionName),

    // Vector/embedding operations
    getHashesForEmbedding: () => getHashesForEmbedding(db),
    clearAllEmbeddings: () => clearAllEmbeddings(db),
    insertEmbedding: (hash: string, seq: number, pos: number, embedding: Float32Array, model: string, embeddedAt: string, totalChunks?: number, fingerprint?: string, chunkLen?: number) => insertEmbedding(db, hash, seq, pos, embedding, model, embeddedAt, totalChunks, fingerprint, chunkLen),
  };

  return store;
}

// =============================================================================
// Core Document Type
// =============================================================================

/**
 * Unified document result type with all metadata.
 * Body is optional - use getDocumentBody() to load it separately if needed.
 */
export type DocumentResult = {
  filepath: string;           // Full filesystem path
  displayPath: string;        // Short display path (e.g., "docs/readme.md")
  title: string;              // Document title (from first heading or filename)
  context: string | null;     // Folder context description if configured
  hash: string;               // Content hash for caching/change detection
  docid: string;              // Short docid (first 6 chars of hash) for quick reference
  collectionName: string;     // Parent collection name
  modifiedAt: string;         // Last modification timestamp
  bodyLength: number;         // Body length in bytes (useful before loading)
  body?: string;              // Document body (optional, load with getDocumentBody)
};

/**
 * Extract short docid from a full hash (first 6 characters).
 */
function getDocid(hash: string): string {
  return hash.slice(0, 6);
}

/**
 * Handelize a filename to be more token-friendly.
 * - Convert triple underscore `___` to `/` (folder separator)
 * - Replace sequences of non-word chars (except /) with single dash
 * - Remove leading/trailing dashes from path segments
 * - Preserve folder structure (a/b/c/d.md stays structured)
 * - Preserve file extension
 * - Preserve original case (important for case-sensitive filesystems)
 */
/** Replace emoji/symbol codepoints with their hex representation (e.g. 🐘 → 1f418) */
function emojiToHex(str: string): string {
  return str.replace(/(?:\p{So}\p{Mn}?|\p{Sk})+/gu, (run) => {
    // Split the run into individual emoji and convert each to hex, dash-separated
    return [...run].filter(c => /\p{So}|\p{Sk}/u.test(c))
      .map(c => c.codePointAt(0)!.toString(16)).join('-');
  });
}

export function handelize(path: string): string {
  if (!path || path.trim() === '') {
    throw new Error('handelize: path cannot be empty');
  }

  // Allow route-style "$" filenames while still rejecting paths with no usable content.
  // Emoji (\p{So}) counts as valid content — they get converted to hex codepoints below.
  const segments = path.split('/').filter(Boolean);
  const lastSegment = segments[segments.length - 1] || '';
  const filenameWithoutExt = lastSegment.replace(/\.[^.]+$/, '');
  const hasValidContent = /[\p{L}\p{N}\p{So}\p{Sk}$]/u.test(filenameWithoutExt);
  if (!hasValidContent) {
    throw new Error(`handelize: path "${path}" has no valid filename content`);
  }

  const result = path
    .replace(/___/g, '/')       // Triple underscore becomes folder separator
    .split('/')
    .map((segment, idx, arr) => {
      const isLastSegment = idx === arr.length - 1;

      // Convert emoji to hex codepoints before cleaning
      segment = emojiToHex(segment);

      if (isLastSegment) {
        // For the filename (last segment), preserve the extension
        const extMatch = segment.match(/(\.[a-z0-9]+)$/i);
        const ext = extMatch ? extMatch[1] : '';
        const nameWithoutExt = ext ? segment.slice(0, -ext.length) : segment;

        const cleanedName = nameWithoutExt
          .replace(/[^\p{L}\p{N}$]+/gu, '-')  // Keep letters, numbers, "$"; dash-separate rest (including dots)
          .replace(/^-+|-+$/g, ''); // Remove leading/trailing dashes

        return cleanedName + ext;
      } else {
        // For directories, just clean normally
        return segment
          .replace(/[^\p{L}\p{N}$]+/gu, '-')
          .replace(/^-+|-+$/g, '');
      }
    })
    .filter(Boolean)
    .join('/');

  if (!result) {
    throw new Error(`handelize: path "${path}" resulted in empty string after processing`);
  }

  return result;
}

/** Identifies the exact source occurrence and UTF-16 span in the indexed body. */
export type PassageRef = {
  collection: string;
  path: string;               // Collection-relative path as stored in the index
  docHash: string;            // SHA-256 hash as stored in the index
  chunkPos: number;
  chunkLen: number;
  seq: number | null;         // null for lexical-only passages
  embedFingerprint: string | null; // null for lexical-only passages
};

/**
 * Search result extends DocumentResult with score and source info
 */
export type SearchResult = DocumentResult & {
  score: number;              // Relevance score (0-1)
  source: "fts" | "vec";      // Search source (full-text or vector)
  chunkPos?: number;          // Character position of matching chunk (for vector search)
  chunkLen?: number;          // Exact UTF-16 length of the matching embedded chunk
  ref?: PassageRef;
  /** Other active paths with the same canonical document content. */
  aliases?: Array<{
    filepath: string;
    displayPath: string;
    title: string;
    collectionName: string;
  }>;
};

/**
 * Ranked result for RRF fusion (simplified, used internally)
 */
export type RankedResult = {
  file: string;
  displayPath: string;
  title: string;
  body: string;
  score: number;
  chunkPos?: number;
  chunkLen?: number;
};

export type HybridQueryExplain = {
  ranking: "decision" | "retrieval";
  methods: Array<"vector" | "bm25">;
  score: number;
  asOf: string;
  policy?: string;
  confidence?: number;
  probabilities?: Record<"0" | "1" | "2" | "3", number>;
};

/**
 * Error result when document is not found
 */
export type DocumentNotFound = {
  error: "not_found";
  query: string;
  similarFiles: string[];
};

export type DocumentExcludedByIgnore = {
  error: "excluded_by_ignore";
  query: string;
  collection: string;
  path: string;
  rule: string;
};

export type DocumentAmbiguous = {
  error: "ambiguous";
  query: string;
  candidates: string[];
};

export type DocumentLookupError = DocumentNotFound | DocumentExcludedByIgnore | DocumentAmbiguous;

/**
 * Result from multi-get operations
 */
export type MultiGetResult = {
  doc: DocumentResult;
  skipped: false;
} | {
  doc: Pick<DocumentResult, "filepath" | "displayPath">;
  skipped: true;
  skipReason: string;
};

type CollectionInfo = {
  name: string;
  path: string | null;
  pattern: string | null;
  documents: number;
  lastUpdated: string;
};

export type IndexStatus = {
  totalDocuments: number;
  needsEmbedding: number;
  hasVectorIndex: boolean;
  collections: CollectionInfo[];
  semanticChunkingVersion?: number;
};

// =============================================================================
// Index health
// =============================================================================

export function getHashesNeedingEmbedding(
  db: Database,
  collection?: string,
  model: string = DEFAULT_EMBED_MODEL,
  chunkStrategy: ChunkStrategy = getEmbeddingChunkStrategy(db),
): number {
  const collectionFilter = collection ? `AND d.collection = ?` : ``;
  const fingerprint = getEmbeddingFingerprint(model, chunkStrategy);
  const space = findEmbedSpace(db, model, computeEmbeddingSpaceFingerprint(model));
  if (space) {
    const stmt = db.prepare(`
      SELECT COUNT(DISTINCT d.hash) as count
      FROM documents d
      LEFT JOIN doc_manifests m
        ON m.doc_hash = d.hash
        AND m.space_id = ?
        AND m.chunker_fp = ?
        AND m.state IN ('complete', 'empty')
        AND m.last_error IS NULL
      WHERE d.active = 1
        AND m.id IS NULL
        ${collectionFilter}
    `);
    const result = (collection ? stmt.get(space.id, fingerprint, collection) : stmt.get(space.id, fingerprint)) as { count: number };
    return result.count;
  }
  if (hasLegacyMigrationRan(db)) {
    return withLazyContentVectorMigration(db, () => {
      db.prepare(`SELECT 1 FROM content_vectors WHERE embed_fingerprint = '' LIMIT 0`).get();
      const stmt = db.prepare(`
        SELECT COUNT(DISTINCT d.hash) as count
        FROM documents d
        LEFT JOIN content_embedding_empty e ON e.hash = d.hash AND e.model = ? AND e.embed_fingerprint = ?
        WHERE d.active = 1
          AND e.hash IS NULL
          ${collectionFilter}
      `);
      const result = (collection ? stmt.get(model, fingerprint, collection) : stmt.get(model, fingerprint)) as { count: number };
      return result.count;
    });
  }
  return withLazyContentVectorMigration(db, () => {
    const stmt = db.prepare(`
      SELECT COUNT(DISTINCT d.hash) as count
      FROM documents d
      LEFT JOIN (
        SELECT hash, model, COUNT(*) AS chunk_count, MAX(total_chunks) AS expected_chunks
        FROM content_vectors
        WHERE model = ? AND embed_fingerprint = ?
        GROUP BY hash, model, embed_fingerprint
      ) v ON d.hash = v.hash
      LEFT JOIN content_embedding_empty e ON e.hash = d.hash AND e.model = ? AND e.embed_fingerprint = ?
      WHERE d.active = 1
        AND e.hash IS NULL
        AND (v.hash IS NULL OR v.chunk_count < v.expected_chunks)
        ${collectionFilter}
    `);
    const result = (collection ? stmt.get(model, fingerprint, model, fingerprint, collection) : stmt.get(model, fingerprint, model, fingerprint)) as { count: number };
    return result.count;
  });
}

export type IndexHealthInfo = {
  needsEmbedding: number;
  totalDocs: number;
  daysStale: number | null;
};

export function getIndexHealth(db: Database, model: string = DEFAULT_EMBED_MODEL): IndexHealthInfo {
  const needsEmbedding = getHashesNeedingEmbedding(db, undefined, model);
  const totalDocs = (db.prepare(`SELECT COUNT(*) as count FROM documents WHERE active = 1`).get() as { count: number }).count;

  const mostRecent = db.prepare(`SELECT MAX(modified_at) as latest FROM documents WHERE active = 1`).get() as { latest: string | null };
  let daysStale: number | null = null;
  if (mostRecent?.latest) {
    const lastUpdate = new Date(mostRecent.latest);
    daysStale = Math.floor((Date.now() - lastUpdate.getTime()) / (24 * 60 * 60 * 1000));
  }

  return { needsEmbedding, totalDocs, daysStale };
}

// =============================================================================
// Caching
// =============================================================================

export type CacheKeyBody = {
  query?: string;
  model?: string;
  chunk?: string;
  file?: string;
};

export function getCacheKey(url: string, body: CacheKeyBody): string {
  const hash = createHash("sha256");
  hash.update(url);
  hash.update(JSON.stringify(body));
  return hash.digest("hex");
}

export function getCachedResult(db: Database, cacheKey: string): string | null {
  const row = db.prepare(`SELECT result FROM llm_cache WHERE hash = ?`).get(cacheKey) as { result: string } | null;
  return row?.result ?? null;
}

export function setCachedResult(db: Database, cacheKey: string, result: string): void {
  const now = new Date().toISOString();
  db.prepare(`INSERT OR REPLACE INTO llm_cache (hash, result, created_at) VALUES (?, ?, ?)`).run(cacheKey, result, now);
  if (Math.random() < 0.01) {
    db.exec(`DELETE FROM llm_cache WHERE hash NOT IN (SELECT hash FROM llm_cache ORDER BY created_at DESC LIMIT 1000)`);
  }
}

function clearCache(db: Database): void {
  db.exec(`DELETE FROM llm_cache`);
}

// =============================================================================
// Cleanup and maintenance operations
// =============================================================================

/**
 * Delete cached LLM API responses.
 * Returns the number of cached responses deleted.
 */
export function deleteLLMCache(db: Database): number {
  const result = db.prepare(`DELETE FROM llm_cache`).run();
  return result.changes;
}

/**
 * Remove inactive document records (active = 0).
 * Returns the number of inactive documents deleted.
 */
export function deleteInactiveDocuments(db: Database): number {
  const result = db.prepare(`DELETE FROM documents WHERE active = 0`).run();
  return result.changes;
}

/**
 * Remove orphaned content hashes that are not referenced by any document.
 * Inactive documents are soft-deleted tombstones, so their content rows must
 * remain referenced until deleteInactiveDocuments() hard-deletes them.
 * Returns the number of orphaned content hashes deleted.
 */
function hasAnyLedgerData(db: Database): boolean {
  if (!hasLedgerTables(db)) return false;
  return db.prepare(`SELECT 1 FROM doc_manifests LIMIT 1`).get() != null
    || db.prepare(`SELECT 1 FROM chunk_vectors LIMIT 1`).get() != null;
}

function cleanupOrphanedContentInternal(
  db: Database,
  deferEmbeddingInputGc: boolean,
  skipBackupPurge = false,
): number {
  const result = db.prepare(`
    DELETE FROM content
    WHERE hash NOT IN (SELECT DISTINCT hash FROM documents)
  `).run();
  let purgedAnything = result.changes > 0;
  if (!deferEmbeddingInputGc) {
    if (cleanupInactiveEmbeddingInputs(db) > 0) {
      purgedAnything = true;
    }
    if (isSqliteVecAvailable() && hasAnyLedgerData(db)) {
      const ledgerGc = gcEmbeddingLedger(db);
      if (ledgerGc.manifestsRemoved > 0 || ledgerGc.vectorsRemoved > 0) {
        purgedAnything = true;
      }
    }
    if (!skipBackupPurge && purgedAnything) {
      removePreMigrationBackup(dbPathByConnection.get(db));
    }
  }
  return result.changes;
}

export function cleanupOrphanedContent(db: Database): number {
  return cleanupOrphanedContentInternal(db, false);
}

/**
 * Count content hashes that would be unreferenced after inactive documents
 * are hard-deleted. Shared hashes still used by an active document are kept.
 */
export function countOrphanedContent(db: Database): number {
  const row = db.prepare(`
    SELECT COUNT(*) as c FROM content
    WHERE hash NOT IN (SELECT DISTINCT hash FROM documents WHERE active = 1)
  `).get() as { c: number };
  return row.c;
}

const ORPHANED_VECTOR_COUNT_SQL = `
  SELECT COUNT(*) as c FROM content_vectors cv
  WHERE NOT EXISTS (
    SELECT 1 FROM documents d WHERE d.hash = cv.hash AND d.active = 1
  )
`;

/**
 * Count embedding chunks whose hash is not referenced by any active document.
 * Reads `content_vectors` and v2 ledger metadata (`doc_manifests`/`manifest_chunks`)
 * only (never `vec0`), so this works even when sqlite-vec is unavailable (#768).
 */
export function countOrphanedVectors(db: Database): number {
  let legacyCount = 0;
  try {
    legacyCount = withLazyContentVectorMigration(db, () => {
      const row = db.prepare(ORPHANED_VECTOR_COUNT_SQL).get() as { c: number };
      return row.c;
    });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (!/no such table/i.test(message)) throw error;
  }

  let ledgerCount = 0;
  try {
    if (hasLedgerTables(db)) {
      const row = db.prepare(`
        SELECT COUNT(*) AS c
        FROM manifest_chunks mc
        JOIN doc_manifests m ON m.id = mc.manifest_id
        WHERE NOT EXISTS (
          SELECT 1 FROM documents d WHERE d.hash = m.doc_hash AND d.active = 1
        )
      `).get() as { c: number };
      ledgerCount = row.c;
    }
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (!/no such table/i.test(message)) throw error;
  }

  return Math.max(legacyCount, ledgerCount);
}

/**
 * Remove orphaned vector embeddings that are not referenced by any active document.
 * Returns the number of orphaned embedding chunks deleted.
 */
function cleanupOrphanedVectorsInternal(
  db: Database,
  deferEmbeddingInputGc: boolean,
  skipBackupPurge = false,
): number {
  // sqlite-vec may not be loaded (e.g. Bun's bun:sqlite lacks loadExtension).
  // The vectors_vec virtual table can appear in sqlite_master from a prior
  // session, but querying it without the vec0 module loaded will crash (#380).
  if (!isSqliteVecAvailable()) {
    if (!deferEmbeddingInputGc) {
      const removedInputs = cleanupInactiveEmbeddingInputs(db);
      if (!skipBackupPurge && removedInputs > 0) {
        removePreMigrationBackup(dbPathByConnection.get(db));
      }
    }
    return 0;
  }

  // The schema entry can exist even when sqlite-vec itself is unavailable
  // (for example when reopening a DB without vec0 loaded). In that case,
  // touching the virtual table throws "no such module: vec0" and cleanup
  // should degrade gracefully like the rest of the vector features.
  let hasLegacyVecTable = false;
  try {
    db.prepare(`SELECT 1 FROM vectors_vec LIMIT 0`).get();
    hasLegacyVecTable = true;
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (/no such module/i.test(message)) {
      return 0;
    }
    if (!/no such table/i.test(message)) {
      throw error;
    }
    hasLegacyVecTable = false;
  }

  if (!hasLegacyVecTable) {
    const ledgerGc = hasAnyLedgerData(db) ? gcEmbeddingLedger(db) : { manifestsRemoved: 0, vectorsRemoved: 0 };
    let removedInputs = 0;
    if (!deferEmbeddingInputGc) {
      removedInputs = cleanupInactiveEmbeddingInputs(db);
      if (!skipBackupPurge && (ledgerGc.manifestsRemoved > 0 || ledgerGc.vectorsRemoved > 0 || removedInputs > 0)) {
        removePreMigrationBackup(dbPathByConnection.get(db));
      }
    }
    return ledgerGc.vectorsRemoved;
  }

  return withLazyContentVectorMigration(db, () => {
    // Count and both DELETEs share one transaction. An interruption between the
    // two DELETEs (crash, SQLITE_BUSY) desyncs the tables: vectors_vec loses
    // the rows while content_vectors still records the chunks as embedded.
    // These rows are orphaned (no active document), so live vector search —
    // which post-filters on documents.active = 1 — is unaffected right away.
    // The failure is latent: if that content hash is later reactivated (qmd is
    // content-addressable, so the same content returning revives the hash), the
    // stale content_vectors rows make getHashesNeedingEmbedding treat it as
    // already embedded, so qmd embed skips it and the document is silently
    // unsearchable by vector with no orphan left to clean up. Keeping the count
    // inside the same transaction also makes the returned number match the rows
    // the DELETEs actually remove if another connection mutates documents
    // concurrently. Run it BEGIN IMMEDIATE: the count reads before the DELETEs
    // write, and upgrading a deferred read snapshot under a concurrent WAL
    // writer fails with SQLITE_BUSY_SNAPSHOT instead of honoring the busy
    // timeout. Nested callers still get a savepoint.
    const cleanup = db.transaction(() => {
      const orphaned = (db.prepare(ORPHANED_VECTOR_COUNT_SQL).get() as { c: number }).c;
      if (orphaned > 0) {
        // Delete from vectors_vec first
        db.exec(`
          DELETE FROM vectors_vec WHERE hash_seq IN (
            SELECT cv.hash || '_' || cv.seq FROM content_vectors cv
            WHERE NOT EXISTS (
              SELECT 1 FROM documents d WHERE d.hash = cv.hash AND d.active = 1
            )
          )
        `);

        // Delete from content_vectors
        db.exec(`
          DELETE FROM content_vectors WHERE hash NOT IN (
            SELECT hash FROM documents WHERE active = 1
          )
        `);
      }

      const ledgerGc = hasLedgerTables(db) ? gcEmbeddingLedger(db) : { manifestsRemoved: 0, vectorsRemoved: 0 };

      let removedInputs = 0;
      if (!deferEmbeddingInputGc) {
        removedInputs = cleanupInactiveEmbeddingInputs(db);
      }

      return {
        removed: orphaned > 0 ? orphaned : ledgerGc.vectorsRemoved,
        purgedAnything: orphaned > 0 || ledgerGc.manifestsRemoved > 0 || ledgerGc.vectorsRemoved > 0 || removedInputs > 0,
      };
    });

    const outcome = cleanup.immediate();
    if (!deferEmbeddingInputGc && !skipBackupPurge && outcome.purgedAnything) {
      removePreMigrationBackup(dbPathByConnection.get(db));
    }
    return outcome.removed;
  });
}

export function cleanupOrphanedVectors(db: Database): number {
  return cleanupOrphanedVectorsInternal(db, false);
}

/**
 * Run VACUUM to reclaim unused space in the database.
 * This operation rebuilds the database file to eliminate fragmentation.
 */
export function vacuumDatabase(db: Database): void {
  db.exec(`VACUUM`);
}

/**
 * Merge FTS5 b-trees so deleted rows (deactivated / hard-deleted documents)
 * leave `documents_fts_data`. VACUUM alone does not compact FTS5 (#550).
 */
export function optimizeDocumentsFts(db: Database): void {
  try {
    db.exec(`INSERT INTO documents_fts(documents_fts) VALUES('optimize')`);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if (/no such table/i.test(message)) return;
    throw error;
  }
}

export type CleanupStats = {
  cacheCount: number;
  orphanedVectors: number;
  inactiveDocs: number;
  orphanedContent: number;
};

/** Counts what `runCleanup` would remove, including content only held by inactive docs. */
export function previewCleanup(db: Database): CleanupStats {
  const cacheCount = (db.prepare(`SELECT COUNT(*) as c FROM llm_cache`).get() as { c: number }).c;
  const orphanedVectors = countOrphanedVectors(db);
  const inactiveDocs = (db.prepare(`SELECT COUNT(*) as c FROM documents WHERE active = 0`).get() as { c: number }).c;
  const orphanedContent = countOrphanedContent(db);
  return { cacheCount, orphanedVectors, inactiveDocs, orphanedContent };
}

/**
 * Full `qmd cleanup` sequence: drop cache, orphaned vectors, inactive document
 * rows, then the content those rows were pinning, compact FTS5, vacuum.
 */
export function runCleanup(db: Database): CleanupStats {
  const cacheCount = deleteLLMCache(db);
  const orphanedVectors = cleanupOrphanedVectors(db);
  const inactiveDocs = deleteInactiveDocuments(db);
  const orphanedContent = cleanupOrphanedContent(db);
  optimizeDocumentsFts(db);
  vacuumDatabase(db);
  return { cacheCount, orphanedVectors, inactiveDocs, orphanedContent };
}

// =============================================================================
// Document helpers
// =============================================================================

export async function hashContent(content: string): Promise<string> {
  return documentHash(content);
}

function documentHash(content: string): string {
  return createHash("sha256").update(content).digest("hex");
}

export type ProjectedDocumentMetadata = { title?: string; createdAt?: string; modifiedAt?: string };
export type ProjectedDocument = ProjectedDocumentMetadata & { path: string; content: string };
export type ProjectedSyncOptions = {
  embed?: boolean;
  chunkStrategy?: ChunkStrategy;
  cleanup?: boolean;
  signal?: AbortSignal;
  /** Max wall-clock duration for the embed step in ms (0 = unlimited). */
  maxDurationMs?: number;
  /**
   * How to handle document-local embedding failures when `embed: true`.
   * - `"throw"` (default): throw on embedding failures (backward compatible).
   * - `"report"`: return the committed sync together with `embedResult` without throwing.
   */
  onEmbedFailure?: "throw" | "report";
};
export type ProjectedSyncResult = {
  upserted: number;
  unchanged: number;
  retracted: number;
  embedded: number;
  generation: number;
  embedResult?: EmbedResult;
};

export function getCollectionGeneration(db: Database, collection: string): number {
  return db.prepare("SELECT generation FROM collection_generations WHERE collection = ?")
    .get<{ generation: number }>(collection)?.generation ?? 0;
}

function bumpCollectionGeneration(db: Database, collection: string, now: string): number {
  return db.prepare(`
    INSERT INTO collection_generations (collection, generation, updated_at) VALUES (?, 1, ?)
    ON CONFLICT(collection) DO UPDATE SET generation = generation + 1, updated_at = excluded.updated_at
    RETURNING generation
  `).get<{ generation: number }>(collection, now)!.generation;
}

function requireProjectedCollection(db: Database, collection: string): void {
  if (!db.prepare("SELECT 1 FROM store_collections WHERE name = ? AND projected = 1").get(collection)) {
    throw new Error(`Collection '${collection}' is not a configured projected collection`);
  }
}

function validateProjectedPath(path: string): void {
  if (path.includes("\0") || path.includes("\\") || /^[a-z]:/i.test(path)
    || path.split("/").some(part => !part || part === "." || part === "..")) {
    throw new Error("Projected document paths must be nonempty, collection-relative slash-separated paths");
  }
}

const fileObservationsTableCache = new WeakMap<Database, boolean>();

function hasFileObservationsTable(db: Database): boolean {
  const cached = fileObservationsTableCache.get(db);
  if (cached !== undefined) return cached;
  const exists = !!db.prepare(
    `SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'file_observations'`
  ).get();
  fileObservationsTableCache.set(db, exists);
  return exists;
}

function deleteFileObservation(db: Database, documentId: number): void {
  if (!hasFileObservationsTable(db)) return;
  db.prepare(`DELETE FROM file_observations WHERE document_id = ?`).run(documentId);
}

function writeProjectedDocument(db: Database, collection: string, doc: ProjectedDocument, now: string) {
  validateProjectedPath(doc.path);
  const hash = documentHash(doc.content);
  const title = doc.title ?? extractTitle(doc.content, doc.path);
  const previous = db.prepare(`
    SELECT id, hash, title, active, created_at, modified_at FROM documents WHERE collection = ? AND path = ?
  `).get<{ id: number; hash: string; title: string; active: number; created_at: string; modified_at: string }>(collection, doc.path);
  const createdAt = doc.createdAt ?? previous?.created_at ?? now;
  const changed = !previous?.active || previous.hash !== hash || previous.title !== title
    || previous.created_at !== createdAt || (doc.modifiedAt !== undefined && previous.modified_at !== doc.modifiedAt);
  if (changed) {
    if (previous?.hash !== hash) insertContent(db, hash, doc.content, now);
    const modifiedAt = doc.modifiedAt ?? now;
    if (previous) {
      db.prepare("UPDATE documents SET hash = ?, title = ?, created_at = ?, modified_at = ?, active = 1 WHERE id = ?")
        .run(hash, title, createdAt, modifiedAt, previous.id);
      // Invalidate any prior filesystem stat observation so switching filesystem -> projected -> filesystem never hides edits.
      deleteFileObservation(db, previous.id);
      if (previous.active && previous.hash !== hash) {
        transferDocumentEmbeddingInputs(db, previous.hash, hash);
      }
      writeDocumentFts(db, previous.id, `${collection}/${doc.path}`, title, doc.content);
    } else {
      insertDocumentReturningId(db, collection, doc.path, title, hash, createdAt, modifiedAt, doc.content);
    }
  }
  return { changed, hash, docid: getDocid(hash) };
}

export function upsertProjectedDocument(db: Database, collection: string, doc: ProjectedDocument) {
  return db.transaction(() => {
    requireProjectedCollection(db, collection);
    const now = new Date().toISOString();
    const result = writeProjectedDocument(db, collection, doc, now);
    const generation = result.changed ? bumpCollectionGeneration(db, collection, now) : getCollectionGeneration(db, collection);
    return { ...result, generation };
  }).immediate();
}

export function retractProjectedDocument(db: Database, collection: string, path: string) {
  validateProjectedPath(path);
  return db.transaction(() => {
    requireProjectedCollection(db, collection);
    const deactivated = db.prepare("UPDATE documents SET active = 0 WHERE collection = ? AND path = ? AND active = 1")
      .run(collection, path).changes > 0;
    const generation = deactivated ? bumpCollectionGeneration(db, collection, new Date().toISOString()) : getCollectionGeneration(db, collection);
    return { deactivated, generation };
  }).immediate();
}

export async function syncProjectedCollection(
  store: Store,
  collection: string,
  docs: Iterable<ProjectedDocument>,
  options?: ProjectedSyncOptions,
): Promise<ProjectedSyncResult> {
  const db = store.db;
  const signal = options?.signal;
  signal?.throwIfAborted();
  const willEmbed = Boolean(options?.embed);
  const runCleanupAfter = options?.cleanup ?? true;
  const { cleaned: purgedInSync, ...result } = db.transaction(() => {
    requireProjectedCollection(db, collection);
    if (options?.embed && options.chunkStrategy && options.chunkStrategy !== getEmbeddingChunkStrategy(db)) {
      // Hash-addressed vectors share a single strategy. Allow the initial choice,
      // but do not silently invalidate another collection's vectors.
      if (db.prepare(`
        SELECT 1 FROM store_config WHERE key = ?
        UNION ALL SELECT 1 FROM content_vectors
        UNION ALL SELECT 1 FROM content_embedding_empty LIMIT 1
      `).get(EMBEDDING_CHUNK_STRATEGY_KEY)) {
        throw new Error("Changing chunk strategy requires embedding the full index; omit --collection");
      }
      setEmbeddingChunkStrategy(db, options.chunkStrategy);
    }

    const now = new Date().toISOString();
    const seen = new Set<string>();
    let upserted = 0, retracted = 0;
    for (const doc of docs) {
      signal?.throwIfAborted();
      if (seen.has(doc.path)) throw new Error(`Duplicate projected document path: ${doc.path}`);
      seen.add(doc.path);
      if (writeProjectedDocument(db, collection, doc, now).changed) upserted++;
    }
    signal?.throwIfAborted();
    for (const path of getActiveDocumentPaths(db, collection)) {
      if (seen.has(path)) continue;
      deactivateDocument(db, collection, path);
      retracted++;
    }

    let cleaned = 0;
    if (runCleanupAfter) {
      // Edited documents already transferred input-cache ownership from oldHash -> newHash
      // in writeProjectedDocument (Fable #1), so cleanup preserves active edited prefixes
      // while immediately purging 100% of retracted documents' cached vectors.
      const vectors = cleanupOrphanedVectorsInternal(db, false, true);
      if (!vectors && countOrphanedVectors(db) > 0) {
        throw new Error("Cannot clean projected embeddings without sqlite-vec");
      }
      cleaned += vectors;
      cleaned += db.prepare(`
        DELETE FROM content_embedding_empty
        WHERE NOT EXISTS (SELECT 1 FROM documents d WHERE d.hash = content_embedding_empty.hash AND d.active = 1)
      `).run().changes;
      cleaned += db.prepare("DELETE FROM documents WHERE collection = ? AND active = 0").run(collection).changes;
      cleaned += cleanupOrphanedContentInternal(db, false, true);
    }
    const generation = upserted || retracted || cleaned
      ? bumpCollectionGeneration(db, collection, now) : getCollectionGeneration(db, collection);
    return { upserted, unchanged: seen.size - upserted, retracted, generation, cleaned };
  }).immediate();

  if (purgedInSync > 0) {
    removePreMigrationBackup(dbPathByConnection.get(db));
  }

  // The corpus and its acknowledgement commit before running model inference.
  let embeddings: EmbedResult | undefined;
  if (willEmbed) {
    try {
      embeddings = await generateEmbeddings(store, {
        collection,
        chunkStrategy: options?.chunkStrategy,
        signal,
        maxDurationMs: options?.maxDurationMs,
      });
    } finally {
      if (runCleanupAfter) {
        cleanupInactiveEmbeddingInputs(db);
      }
    }
  }

  const onEmbedFailure = options?.onEmbedFailure ?? "throw";
  if (onEmbedFailure === "report") {
    return {
      ...result,
      embedded: embeddings?.chunksEmbedded ?? 0,
      ...(embeddings ? { embedResult: embeddings } : {}),
    };
  }
  if (embeddings && !embeddings.complete) {
    if (embeddings.errors > 0) {
      throw new Error(`Projected collection '${collection}' has ${embeddings.errors} failed embedding chunks`);
    }
    throw new Error(
      `Projected collection '${collection}' embedding did not complete (${embeddings.stopReason}, ${embeddings.docsRemaining} remaining)`,
    );
  }
  return { ...result, embedded: embeddings?.chunksEmbedded ?? 0 };
}

const titleExtractors: Record<string, (content: string) => string | null> = {
  '.md': (content) => {
    const match = content.match(/^##?\s+(.+)$/m);
    if (match) {
      const title = (match[1] ?? "").trim();
      if (title === "📝 Notes" || title === "Notes") {
        const nextMatch = content.match(/^##\s+(.+)$/m);
        if (nextMatch?.[1]) return nextMatch[1].trim();
      }
      return title;
    }
    return null;
  },
  '.org': (content) => {
    const titleProp = content.match(/^#\+TITLE:\s*(.+)$/im);
    if (titleProp?.[1]) return titleProp[1].trim();
    const heading = content.match(/^\*+\s+(.+)$/m);
    if (heading?.[1]) return heading[1].trim();
    return null;
  },
};

export function extractTitle(content: string, filename: string): string {
  const ext = filename.slice(filename.lastIndexOf('.')).toLowerCase();
  const extractor = titleExtractors[ext];
  if (extractor) {
    const title = extractor(content);
    if (title) return title;
  }
  return filename.replace(/\.[^.]+$/, "").split("/").pop() || filename;
}

// =============================================================================
// Document indexing operations
// =============================================================================

/**
 * Insert content into the content table (content-addressable storage).
 * Uses INSERT OR IGNORE so duplicate hashes are skipped.
 */
export function insertContent(db: Database, hash: string, content: string, createdAt: string): void {
  if (hasContentByteLengthColumn(db)) {
    const byteLength = Buffer.byteLength(content, "utf8");
    db.prepare(`INSERT OR IGNORE INTO content (hash, doc, created_at, byte_length) VALUES (?, ?, ?, ?)`)
      .run(hash, content, createdAt, byteLength);
  } else {
    db.prepare(`INSERT OR IGNORE INTO content (hash, doc, created_at) VALUES (?, ?, ?)`)
      .run(hash, content, createdAt);
  }
}

function writeDocumentFts(
  db: Database,
  documentId: number,
  filepath: string,
  title: string,
  body: string,
): void {
  db.prepare(`DELETE FROM documents_fts WHERE rowid = ?`).run(documentId);
  db.prepare(`
    INSERT INTO documents_fts(rowid, filepath, title, body)
    VALUES (?, ?, ?, ?)
  `).run(
    documentId,
    normalizeCjkForFTS(filepath),
    normalizeCjkForFTS(title),
    normalizeCjkForFTS(body),
  );
}

function rebuildDocumentFTS(db: Database, documentId: number): void {
  const row = db.prepare(`
    SELECT d.id, d.collection, d.path, d.title, content.doc as body
    FROM documents d
    JOIN content ON content.hash = d.hash
    WHERE d.id = ? AND d.active = 1
  `).get(documentId) as { id: number; collection: string; path: string; title: string; body: string } | undefined;

  if (!row) {
    db.prepare(`DELETE FROM documents_fts WHERE rowid = ?`).run(documentId);
    return;
  }

  writeDocumentFts(db, row.id, `${row.collection}/${row.path}`, row.title, row.body);
}

function insertDocumentReturningId(
  db: Database,
  collectionName: string,
  path: string,
  title: string,
  hash: string,
  createdAt: string,
  modifiedAt: string,
  body?: string,
): number {
  const row = db.prepare(`
    INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active)
    VALUES (?, ?, ?, ?, ?, ?, 1)
    ON CONFLICT(collection, path) DO UPDATE SET
      title = excluded.title,
      hash = excluded.hash,
      modified_at = excluded.modified_at,
      active = 1
    RETURNING id
  `).get(collectionName, path, title, hash, createdAt, modifiedAt) as { id: number } | undefined;

  if (!row) return 0;
  if (body !== undefined) {
    writeDocumentFts(db, row.id, `${collectionName}/${path}`, title, body);
  } else {
    rebuildDocumentFTS(db, row.id);
  }
  return row.id;
}

/**
 * Insert a new document into the documents table.
 */
export function insertDocument(
  db: Database,
  collectionName: string,
  path: string,
  title: string,
  hash: string,
  createdAt: string,
  modifiedAt: string
): void {
  insertDocumentReturningId(db, collectionName, path, title, hash, createdAt, modifiedAt);
}

/**
 * Find an active document by collection name and path.
 */
export function findActiveDocument(
  db: Database,
  collectionName: string,
  path: string
): { id: number; hash: string; title: string } | null {
  const row = db.prepare(`
    SELECT id, hash, title FROM documents
    WHERE collection = ? AND path = ? AND active = 1
  `).get(collectionName, path) as { id: number; hash: string; title: string } | undefined;
  return row ?? null;
}

/**
 * Find an active document, falling back to a legacy handalized-path match.
 * If found under the pre-2.6 slug, renames it in-place and rebuilds the
 * FTS entry. Embeddings are keyed by content hash, so the rename is
 * safe — no re-embedding required.
 *
 * `livePaths`, when given, is the set of literal paths of every file in the
 * current scan of this collection. A legacy row whose path is in that set
 * belongs to a *different* file that still exists on disk, so it must never be
 * adopted — renaming it would evict that file from the index (#717).
 *
 * @internal Used by reindexCollection and indexFiles during qmd update.
 * Returns null if the document does not exist under either path.
 */
export function findOrMigrateLegacyDocument(
  db: Database,
  collectionName: string,
  path: string,
  livePaths?: ReadonlySet<string>
): { id: number; hash: string; title: string } | null {
  const existing = findActiveDocument(db, collectionName, path);
  if (existing) return existing;

  // Do not use a case-insensitive fallback here. Case-sensitive filesystems can
  // contain distinct paths such as `README.md` and `readme.md`; collapsing them
  // makes one document disappear on every update. Legacy case-only migrations
  // require an explicit, operator-reviewed migration instead of implicit lookup.

  // Handalized-path match: existing DBs indexed with handelize() stored slugged paths
  // like "Budget-Revenue-Q4-2024.md" for a raw path like "Budget & Revenue (Q4) [2024].md".
  // Try matching the handalized form of the incoming raw path against the DB so that
  // qmd update on an old index can rename the row to the literal path.
  //
  // Many literal paths map onto the same slug ("a b.md", "a_b.md", "a-b.md"), so
  // a match is only evidence of a stale row when no live file already owns that
  // path. Without this guard, indexing "2026_06_16.md" next to an existing
  // "2026-06-16.md" renames the latter's row and the hyphenated file silently
  // disappears from the index (#717).
  type LegacyRow = { id: number; hash: string; title: string; path: string };
  let legacyHandalized: LegacyRow | undefined;
  try {
    const handleized = handelize(path);
    if (handleized !== path) {
      const row = db.prepare(`
        SELECT id, hash, title, path FROM documents
        WHERE collection = ? AND path = ? AND active = 1
        ORDER BY id
        LIMIT 1
      `).get(collectionName, handleized) as LegacyRow | undefined;
      if (row && !livePaths?.has(row.path)) legacyHandalized = row;
    }
  } catch {
    // handelize throws on invalid paths; just skip
  }

  const legacy = legacyHandalized;
  if (!legacy) return null;

  // Wrap rename + FTS rebuild in a transaction for atomicity.
  const migrate = db.transaction(() => {
    // Use OR IGNORE so a UNIQUE conflict (e.g. both "readme.md" and
    // "README.md" already exist) is a no-op rather than crashing.
    const result = db.prepare(
      `UPDATE OR IGNORE documents SET path = ? WHERE id = ? AND active = 1`
    ).run(path, legacy.id);

    if (result.changes === 0) return false;

    rebuildDocumentFTS(db, legacy.id);

    return true;
  });

  if (!migrate()) return null;

  return findActiveDocument(db, collectionName, path);
}

/**
 * Update the title and modified_at timestamp for a document.
 */
function updateDocumentTitle(
  db: Database,
  documentId: number,
  title: string,
  modifiedAt: string
): void {
  db.prepare(`UPDATE documents SET title = ?, modified_at = ? WHERE id = ?`)
    .run(title, modifiedAt, documentId);
  rebuildDocumentFTS(db, documentId);
}

/**
 * Update an existing document's hash, title, and modified_at timestamp.
 * Used when content changes but the file path stays the same.
 */
function updateDocument(
  db: Database,
  documentId: number,
  title: string,
  hash: string,
  modifiedAt: string,
  body?: string,
): void {
  const previous = db.prepare(`SELECT collection, path, hash, active FROM documents WHERE id = ?`).get(documentId) as
    | { collection: string; path: string; hash: string; active: number }
    | undefined;
  db.prepare(`UPDATE documents SET title = ?, hash = ?, modified_at = ? WHERE id = ?`)
    .run(title, hash, modifiedAt, documentId);
  // Invalidate any stale stat observation on non-filesystem writes (reconcileCollection upserts a fresh one right after).
  deleteFileObservation(db, documentId);
  if (previous && previous.active === 1 && previous.hash !== hash) {
    transferDocumentEmbeddingInputs(db, previous.hash, hash);
  }
  if (previous && previous.active === 1 && body !== undefined) {
    writeDocumentFts(db, documentId, `${previous.collection}/${previous.path}`, title, body);
  } else {
    rebuildDocumentFTS(db, documentId);
  }
}

/**
 * Deactivate a document (mark as inactive but don't delete).
 */
export function deactivateDocument(db: Database, collectionName: string, path: string): void {
  db.prepare(`UPDATE documents SET active = 0 WHERE collection = ? AND path = ? AND active = 1`)
    .run(collectionName, path);
}

/**
 * Get all active document paths for a collection.
 */
function getActiveDocumentPaths(db: Database, collectionName: string): string[] {
  const rows = db.prepare(`
    SELECT path FROM documents WHERE collection = ? AND active = 1
  `).all(collectionName) as { path: string }[];
  return rows.map(r => r.path);
}

export { formatQueryForEmbedding, formatDocForEmbedding };

/**
 * Chunk a document using regex-only break point detection.
 * This is the sync, backward-compatible API used by tests and legacy callers.
 */
export function chunkDocument(
  content: string,
  maxChars: number = CHUNK_SIZE_CHARS,
  overlapChars: number = CHUNK_OVERLAP_CHARS,
  windowChars: number = CHUNK_WINDOW_CHARS
): { text: string; pos: number }[] {
  const breakPoints = scanBreakPoints(content);
  const codeFences = findCodeFences(content);
  return chunkDocumentWithBreakPoints(content, breakPoints, codeFences, maxChars, overlapChars, windowChars);
}

/**
 * Async AST-aware chunking. Detects language from filepath, computes AST
 * break points for supported code files, merges with regex break points,
 * and delegates to the shared chunk algorithm.
 *
 * Falls back to regex-only when strategy is "regex", filepath is absent,
 * or language is unsupported.
 */
export async function chunkDocumentAsync(
  content: string,
  maxChars: number = CHUNK_SIZE_CHARS,
  overlapChars: number = CHUNK_OVERLAP_CHARS,
  windowChars: number = CHUNK_WINDOW_CHARS,
  filepath?: string,
  chunkStrategy: ChunkStrategy = "regex",
): Promise<{ text: string; pos: number }[]> {
  const regexPoints = scanBreakPoints(content);
  const codeFences = findCodeFences(content);

  let breakPoints = regexPoints;
  if (chunkStrategy === "auto" && filepath) {
    const { getASTBreakPoints } = await import("./ast.js");
    const astPoints = await getASTBreakPoints(content, filepath);
    if (astPoints.length > 0) {
      breakPoints = mergeBreakPoints(regexPoints, astPoints);
    }
  }

  return chunkDocumentWithBreakPoints(content, breakPoints, codeFences, maxChars, overlapChars, windowChars);
}

/**
 * Strips any unpaired surrogate at the start or end of `text`, so the
 * result is always well-formed UTF-16. Handles all four ways a lone
 * surrogate can sit at a boundary:
 *   - leading lone low surrogate (never valid as the first unit of a pair)
 *   - leading lone high surrogate NOT followed by a matching low surrogate
 *     (a leading high surrogate that IS followed by its low surrogate is a
 *     complete, valid pair and must be left alone)
 *   - trailing lone high surrogate (never valid as the last unit of a pair)
 *   - trailing lone low surrogate NOT preceded by a matching high surrogate
 *     (mirrors the leading-high case)
 *
 * Defense-in-depth for chunkDocumentByTokens: chunkDocumentWithBreakPoints
 * (via chunkDocument) never itself produces a split surrogate pair (see
 * adjustSurrogateBoundary), but a lone surrogate can already be present in
 * the source document (unrelated upstream encoding bug) and land at an
 * ordinary chunk boundary by coincidence, and the tokenizer's detokenize()
 * truncation fallback below reconstructs text from raw token IDs — a
 * different code path chunk-boundary adjustment doesn't cover, since a
 * tokenizer is free to encode a single astral-plane character as multiple
 * tokens and truncate between them.
 */
function stripUnpairedSurrogates(text: string): string {
  let start = 0;
  let end = text.length;
  if (end > 0) {
    const first = text.charCodeAt(0);
    const firstIsLow = first >= 0xdc00 && first <= 0xdfff;
    const firstIsHigh = first >= 0xd800 && first <= 0xdbff;
    if (firstIsLow) {
      start = 1;
    } else if (firstIsHigh) {
      const second = end > 1 ? text.charCodeAt(1) : NaN;
      const secondIsLow = second >= 0xdc00 && second <= 0xdfff;
      if (!secondIsLow) start = 1;
    }
  }
  if (end > start) {
    const last = text.charCodeAt(end - 1);
    const lastIsHigh = last >= 0xd800 && last <= 0xdbff;
    const lastIsLow = last >= 0xdc00 && last <= 0xdfff;
    if (lastIsHigh) {
      end -= 1;
    } else if (lastIsLow) {
      const prev = end - 1 > start ? text.charCodeAt(end - 2) : NaN;
      const prevIsHigh = prev >= 0xd800 && prev <= 0xdbff;
      if (!prevIsHigh) end -= 1;
    }
  }
  return start === 0 && end === text.length ? text : text.slice(start, end);
}

/**
 * Chunk a document by actual token count using the LLM tokenizer.
 * More accurate than character-based chunking but requires async.
 *
 * When filepath and chunkStrategy are provided, uses AST-aware break points
 * for supported code files.
 */
export async function chunkDocumentByTokens(
  content: string,
  maxTokens: number = CHUNK_SIZE_TOKENS,
  overlapTokens: number = CHUNK_OVERLAP_TOKENS,
  windowTokens: number = CHUNK_WINDOW_TOKENS,
  filepath?: string,
  chunkStrategy: ChunkStrategy = "regex",
  signal?: AbortSignal,
  tokenizer?: Pick<LlamaCpp, "tokenize" | "detokenize">,
): Promise<{ text: string; pos: number; tokens: number }[]> {
  const llm = tokenizer ?? getDefaultLlamaCpp();

  // Use moderate chars/token estimate (prose ~4, code ~2, mixed ~3)
  // If chunks exceed limit, they'll be re-split with actual ratio
  const avgCharsPerToken = 3;
  const maxChars = maxTokens * avgCharsPerToken;
  const overlapChars = overlapTokens * avgCharsPerToken;
  const windowChars = windowTokens * avgCharsPerToken;

  // Chunk in character space with conservative estimate
  // Use AST-aware chunking for the first pass when filepath/strategy provided
  let charChunks = await chunkDocumentAsync(content, maxChars, overlapChars, windowChars, filepath, chunkStrategy);

  // Tokenize and split any chunks that still exceed limit
  const results: { text: string; pos: number; tokens: number }[] = [];
  const clampOverlapChars = (value: number, maxChars: number): number => {
    if (maxChars <= 1) return 0;
    return Math.max(0, Math.min(maxChars - 1, Math.floor(value)));
  };

  const pushChunkWithinTokenLimit = async (text: string, pos: number): Promise<void> => {
    if (signal?.aborted) return;

    const tokens = await llm.tokenize(text);
    if (tokens.length <= maxTokens || text.length <= 1) {
      // Safety net: text.length <= 1 can only legitimately be a single
      // BMP character (a well-formed astral character needs 2 code units),
      // so this only ever strips something for already-malformed input.
      const safeText = stripUnpairedSurrogates(text);
      if (safeText.length === 0) return;
      results.push({ text: safeText, pos, tokens: tokens.length });
      return;
    }

    const actualCharsPerToken = text.length / tokens.length;
    let safeMaxChars = Math.floor(maxTokens * actualCharsPerToken * 0.95);
    if (!Number.isFinite(safeMaxChars) || safeMaxChars < 1) {
      safeMaxChars = Math.floor(text.length / 2);
    }
    safeMaxChars = Math.max(1, Math.min(text.length - 1, safeMaxChars));

    let nextOverlapChars = clampOverlapChars(
      overlapChars * actualCharsPerToken / 2,
      safeMaxChars,
    );
    let nextWindowChars = Math.max(0, Math.floor(windowChars * actualCharsPerToken / 2));
    let subChunks = chunkDocument(text, safeMaxChars, nextOverlapChars, nextWindowChars);

    // Pathological single-line blobs can produce no meaningful breakpoint progress.
    // Fall back to a simple half split so every recursion step strictly shrinks.
    if (
      subChunks.length <= 1
      || subChunks[0]?.text.length === text.length
    ) {
      safeMaxChars = Math.max(1, Math.floor(text.length / 2));
      nextOverlapChars = 0;
      nextWindowChars = 0;
      subChunks = chunkDocument(text, safeMaxChars, nextOverlapChars, nextWindowChars);
    }

    if (
      subChunks.length <= 1
      || subChunks[0]?.text.length === text.length
    ) {
      const fallbackTokens = tokens.slice(0, Math.max(1, maxTokens));
      // Safety net: detokenize() reconstructs text from raw token IDs, and
      // a tokenizer can encode a single astral-plane character across
      // multiple tokens — truncating the token list can land mid-character.
      const truncatedText = stripUnpairedSurrogates(await llm.detokenize(fallbackTokens));
      if (truncatedText.length === 0) return;
      results.push({
        text: truncatedText,
        pos,
        tokens: fallbackTokens.length,
      });
      return;
    }

    for (const subChunk of subChunks) {
      await pushChunkWithinTokenLimit(text.slice(subChunk.pos, subChunk.pos + subChunk.text.length), pos + subChunk.pos);
    }
  };

  for (const chunk of charChunks) {
    await pushChunkWithinTokenLimit(chunk.text, chunk.pos);
  }

  return results;
}

// =============================================================================
// Fuzzy matching
// =============================================================================

/**
 * Threshold-banded 2-row rolling Levenshtein distance (A6).
 * Returns `maxDistance + 1` as soon as the edit distance is guaranteed to exceed
 * `maxDistance`, avoiding O(m * n) matrix allocations across large file lists.
 */
function boundedLevenshtein(a: string, b: string, maxDistance: number): number {
  const m = a.length;
  const n = b.length;
  if (Math.abs(m - n) > maxDistance) return maxDistance + 1;
  if (m === 0) return n;
  if (n === 0) return m;

  // Ensure the inner dimension is the shorter string for minimal row width.
  if (m < n) return boundedLevenshtein(b, a, maxDistance);

  const inf = maxDistance + 1;
  let prev = new Int32Array(n + 1);
  let curr = new Int32Array(n + 1);
  for (let j = 0; j <= n; j++) {
    prev[j] = j <= maxDistance ? j : inf;
  }

  for (let i = 1; i <= m; i++) {
    const jStart = Math.max(1, i - maxDistance);
    const jEnd = Math.min(n, i + maxDistance);
    curr[0] = i <= maxDistance ? i : inf;
    if (jStart > 1) curr[jStart - 1] = inf;

    let rowMin = curr[0]!;
    const aCode = a.charCodeAt(i - 1);
    for (let j = jStart; j <= jEnd; j++) {
      const cost = aCode === b.charCodeAt(j - 1) ? 0 : 1;
      const del = prev[j]! + 1;
      const ins = curr[j - 1]! + 1;
      const sub = prev[j - 1]! + cost;
      const val = del < ins ? (del < sub ? del : sub) : (ins < sub ? ins : sub);
      curr[j] = val;
      if (val < rowMin) rowMin = val;
    }
    if (jEnd < n) curr[jEnd + 1] = inf;

    if (rowMin > maxDistance) return inf;

    const tmp = prev;
    prev = curr;
    curr = tmp;
  }

  return prev[n]!;
}

type DocidLookupResult =
  | { status: "found"; filepath: string; hash: string }
  | { status: "ambiguous"; candidates: string[] }
  | { status: "not_found" };

/**
 * Look up a document by its short docid (prefix of content hash).
 * Checks up to 2 distinct active hashes so hash prefix collisions are reported
 * as ambiguous rather than returning an arbitrary first match (#4).
 * Multiple active paths sharing the exact same full hash are valid aliases.
 */
function lookupDocid(db: Database, docid: string): DocidLookupResult {
  const shortHash = normalizeDocid(docid);
  if (shortHash.length < 1) return { status: "not_found" };

  const pattern = `${escapeLikePattern(shortHash)}%`;
  const distinctHashes = db.prepare(`
    SELECT DISTINCT d.hash
    FROM documents d
    WHERE d.hash LIKE ? ESCAPE '#' AND d.active = 1
    ORDER BY d.hash
    LIMIT 2
  `).all<{ hash: string }>(pattern);

  if (distinctHashes.length === 0) return { status: "not_found" };

  if (distinctHashes.length > 1) {
    const candidates = db.prepare(`
      SELECT 'qmd://' || d.collection || '/' || d.path as filepath
      FROM documents d
      WHERE d.hash LIKE ? ESCAPE '#' AND d.active = 1
      ORDER BY d.collection, d.path
      LIMIT 10
    `).all<{ filepath: string }>(pattern).map(r => r.filepath);
    return { status: "ambiguous", candidates };
  }

  const hash = distinctHashes[0]!.hash;
  const doc = db.prepare(`
    SELECT 'qmd://' || d.collection || '/' || d.path as filepath, d.hash
    FROM documents d
    WHERE d.hash = ? AND d.active = 1
    ORDER BY d.collection, d.path
    LIMIT 1
  `).get<{ filepath: string; hash: string }>(hash);

  return doc ? { status: "found", filepath: doc.filepath, hash: doc.hash } : { status: "not_found" };
}

/**
 * Find a document by its short docid (first 6 characters of hash).
 * Returns the document's virtual path if unambiguously found, null otherwise.
 *
 * Accepts lenient input: #abc123, abc123, "#abc123", "abc123"
 */
function findDocumentByDocid(db: Database, docid: string): { filepath: string; hash: string } | null {
  const res = lookupDocid(db, docid);
  return res.status === "found" ? { filepath: res.filepath, hash: res.hash } : null;
}

export function findSimilarFiles(db: Database, query: string, maxDistance: number = 3, limit: number = 5): string[] {
  const budget = resolveSuggestionBudget();
  const allFiles = budget > 0
    ? db.prepare(`SELECT d.path FROM documents d WHERE d.active = 1 LIMIT ?`).all(budget) as { path: string }[]
    : db.prepare(`SELECT d.path FROM documents d WHERE d.active = 1`).all() as { path: string }[];
  const queryLower = query.toLowerCase();
  const queryLen = queryLower.length;
  const scored: { path: string; dist: number }[] = [];
  for (const f of allFiles) {
    const candidateLower = f.path.toLowerCase();
    if (Math.abs(candidateLower.length - queryLen) > maxDistance) continue;
    const dist = boundedLevenshtein(candidateLower, queryLower, maxDistance);
    if (dist <= maxDistance) {
      scored.push({ path: f.path, dist });
    }
  }
  scored.sort((a, b) => a.dist - b.dist);
  return scored.slice(0, limit).map(f => f.path);
}

const MULTI_GET_ID_BATCH_SIZE = 500;

function matchDocumentIdsByGlob(db: Database, pattern: string): { id: number; filepath: string; displayPath: string }[] {
  const allFiles = db.prepare(`
    SELECT d.id, d.path, d.collection
    FROM documents d
    WHERE d.active = 1
  `).all() as { id: number; path: string; collection: string }[];

  const isMatch = picomatch(pattern);
  const matched: { id: number; filepath: string; displayPath: string }[] = [];
  for (const f of allFiles) {
    const virtualPath = `qmd://${f.collection}/${f.path}`;
    if (isMatch(virtualPath) || isMatch(f.path) || isMatch(`${f.collection}/${f.path}`)) {
      matched.push({
        id: f.id,
        filepath: virtualPath,
        displayPath: f.path,
      });
    }
  }
  return matched;
}

export function matchFilesByGlob(db: Database, pattern: string): { filepath: string; displayPath: string; bodyLength: number }[] {
  return db.transaction(() => {
    const matched = matchDocumentIdsByGlob(db, pattern);
    if (matched.length === 0) return [];

    const byteLenSql = contentByteLengthExpr(db, "c");
    const lengthsById = new Map<number, number>();
    for (let i = 0; i < matched.length; i += MULTI_GET_ID_BATCH_SIZE) {
      const batch = matched.slice(i, i + MULTI_GET_ID_BATCH_SIZE);
      const placeholders = batch.map(() => "?").join(",");
      const rows = db.prepare(`
        SELECT d.id, ${byteLenSql} AS body_length
        FROM documents d
        JOIN content c ON c.hash = d.hash
        WHERE d.id IN (${placeholders}) AND d.active = 1
      `).all(...batch.map(m => m.id)) as { id: number; body_length: number }[];
      for (const row of rows) {
        lengthsById.set(row.id, row.body_length);
      }
    }

    return matched.flatMap(m => {
      const bodyLength = lengthsById.get(m.id);
      if (bodyLength === undefined) return [];
      return [{
        filepath: m.filepath,
        displayPath: m.displayPath,
        bodyLength,
      }];
    });
  })();
}

// =============================================================================
// Context
// =============================================================================

/**
 * Get context for a file path using hierarchical inheritance.
 * Contexts are collection-scoped and inherit from parent directories.
 * For example, context at "/talks" applies to "/talks/2024/keynote.md".
 *
 * @param db Database instance (unused - kept for compatibility)
 * @param collectionName Collection name
 * @param path Relative path within the collection
 * @returns Context string or null if no context is defined
 */
export function getContextForPath(db: Database, collectionName: string, path: string): string | null {
  const coll = getStoreCollection(db, collectionName);

  if (!coll) return null;

  // Collect ALL matching contexts (global + all path prefixes)
  const contexts: string[] = [];

  // Add global context if present
  const globalCtx = getStoreGlobalContext(db);
  if (globalCtx) {
    contexts.push(globalCtx);
  }

  // Add all matching path contexts (from most general to most specific)
  if (coll.context) {
    // Collect all matching prefixes on directory boundaries (#25)
    const matchingContexts: { prefix: string; context: string }[] = [];
    for (const [prefix, context] of Object.entries(coll.context)) {
      if (matchesContextPathPrefix(path, prefix)) {
        matchingContexts.push({ prefix: normalizeContextPrefix(prefix), context });
      }
    }

    // Sort by prefix length (shortest/most general first)
    matchingContexts.sort((a, b) => a.prefix.length - b.prefix.length);

    // Add all matching contexts
    for (const match of matchingContexts) {
      contexts.push(match.context);
    }
  }

  // Join all contexts with double newline
  return contexts.length > 0 ? contexts.join('\n\n') : null;
}

/**
 * Get context for a file path (virtual or filesystem).
 * Resolves the collection and relative path from the DB store_collections table.
 */
export function getContextForFile(db: Database, filepath: string): string | null {
  // Handle undefined or null filepath
  if (!filepath) return null;

  // Get all collections from DB
  const collections = getStoreCollections(db);

  // Parse virtual path format: qmd://collection/path
  let collectionName: string | null = null;
  let relativePath: string | null = null;

  const parsedVirtual = filepath.startsWith('qmd://') ? parseVirtualPath(filepath) : null;
  if (parsedVirtual) {
    collectionName = parsedVirtual.collectionName;
    relativePath = parsedVirtual.path;
  } else {
    // Filesystem path: find which collection this absolute path belongs to
    for (const coll of collections) {
      // Skip collections with missing paths
      if (!coll || !coll.path) continue;

      if (filepath.startsWith(coll.path + '/') || filepath === coll.path) {
        collectionName = coll.name;
        // Extract relative path
        relativePath = filepath.startsWith(coll.path + '/')
          ? filepath.slice(coll.path.length + 1)
          : '';
        break;
      }
    }

    if (!collectionName || relativePath === null) return null;
  }

  // Get the collection from DB
  const coll = getStoreCollection(db, collectionName);
  if (!coll) return null;

  // Verify this document exists in the database
  const doc = db.prepare(`
    SELECT d.path
    FROM documents d
    WHERE d.collection = ? AND d.path = ? AND d.active = 1
    LIMIT 1
  `).get(collectionName, relativePath) as { path: string } | null;

  if (!doc) return null;

  // Collect ALL matching contexts (global + all path prefixes)
  const contexts: string[] = [];

  // Add global context if present
  const globalCtx = getStoreGlobalContext(db);
  if (globalCtx) {
    contexts.push(globalCtx);
  }

  // Add all matching path contexts (from most general to most specific)
  if (coll.context) {
    // Collect all matching prefixes on directory boundaries (#25)
    const matchingContexts: { prefix: string; context: string }[] = [];
    for (const [prefix, context] of Object.entries(coll.context)) {
      if (matchesContextPathPrefix(relativePath, prefix)) {
        matchingContexts.push({ prefix: normalizeContextPrefix(prefix), context });
      }
    }

    // Sort by prefix length (shortest/most general first)
    matchingContexts.sort((a, b) => a.prefix.length - b.prefix.length);

    // Add all matching contexts
    for (const match of matchingContexts) {
      contexts.push(match.context);
    }
  }

  // Join all contexts with double newline
  return contexts.length > 0 ? contexts.join('\n\n') : null;
}

/**
 * Get collection by name from DB store_collections table.
 */
function getCollectionByName(db: Database, name: string): { name: string; pwd: string; glob_pattern: string } | null {
  const collection = getStoreCollection(db, name);
  if (!collection) return null;

  return {
    name: collection.name,
    pwd: collection.path,
    glob_pattern: collection.pattern,
  };
}

/**
 * List all collections with document counts from database.
 * Merges store_collections config with database statistics.
 */
export function listCollections(db: Database): { name: string; pwd: string; glob_pattern: string; doc_count: number; active_count: number; last_modified: string | null; includeByDefault: boolean; projected?: boolean }[] {
  const collections = getStoreCollections(db);

  // Get document counts from database for each collection
  const result = collections.map(coll => {
    const stats = db.prepare(`
      SELECT
        COUNT(d.id) as doc_count,
        SUM(CASE WHEN d.active = 1 THEN 1 ELSE 0 END) as active_count,
        MAX(d.modified_at) as last_modified
      FROM documents d
      WHERE d.collection = ?
    `).get(coll.name) as { doc_count: number; active_count: number; last_modified: string | null } | null;

    return {
      name: coll.name,
      pwd: coll.path,
      glob_pattern: coll.pattern,
      doc_count: stats?.doc_count || 0,
      active_count: stats?.active_count || 0,
      last_modified: stats?.last_modified || null,
      includeByDefault: coll.includeByDefault !== false,
      ...(coll.projected ? { projected: true } : {}),
    };
  });

  return result;
}

/**
 * Remove a collection and clean up its documents.
 * Uses collections.ts to remove from YAML config and cleans up database.
 */
export function removeCollection(db: Database, collectionName: string): { deletedDocs: number; cleanedHashes: number; removed: boolean } {
  const result = db.transaction(() => {
    const docResult = db.prepare(`DELETE FROM documents WHERE collection = ?`).run(collectionName);
    const cleanedHashes = cleanupOrphanedContentInternal(db, false, true);
    cleanupOrphanedVectorsInternal(db, false, true);
    const removed = deleteStoreCollection(db, collectionName);
    if (docResult.changes > 0) {
      bumpCollectionGeneration(db, collectionName, new Date().toISOString());
    }
    return { deletedDocs: docResult.changes, cleanedHashes, removed };
  }).immediate();
  if (result.deletedDocs > 0 || result.cleanedHashes > 0) {
    removePreMigrationBackup(dbPathByConnection.get(db));
  }
  return result;
}

/**
 * Rename a collection.
 * Updates both store_collections and database documents table atomically.
 */
export function renameCollection(db: Database, oldName: string, newName: string): boolean {
  return db.transaction(() => {
    const renamed = renameStoreCollection(db, oldName, newName);
    if (renamed) {
      const orphan = db.prepare(`SELECT 1 FROM documents WHERE collection = ? LIMIT 1`).get(newName);
      if (orphan != null) {
        throw new Error(`Collection '${newName}' already has indexed documents`);
      }
      const updated = db.prepare(`UPDATE documents SET collection = ? WHERE collection = ?`).run(newName, oldName);
      if (updated.changes > 0) {
        // Rewrite active CJK-normalized FTS rows with the new collection prefix.
        const activeIds = db.prepare(`SELECT id FROM documents WHERE collection = ? AND active = 1`)
          .all<{ id: number }>(newName);
        for (const { id } of activeIds) {
          rebuildDocumentFTS(db, id);
        }
        const now = new Date().toISOString();
        bumpCollectionGeneration(db, oldName, now);
        bumpCollectionGeneration(db, newName, now);
      }
    }
    return renamed;
  }).immediate();
}

// =============================================================================
// Context Management Operations
// =============================================================================

/**
 * Insert or update a context for a specific collection and path prefix.
 *
 * `store_collections` is keyed by name (`TEXT PRIMARY KEY`), not an integer id.
 * #754 retargeted this query from the dropped `collections` table but left
 * `WHERE id = ?`, which throws `no such column: id`.
 */
export function insertContext(db: Database, collectionName: string, pathPrefix: string, context: string): void {
  const coll = db.prepare(`SELECT name FROM store_collections WHERE name = ?`).get(collectionName) as { name: string } | null;
  if (!coll) {
    throw new Error(`Collection '${collectionName}' not found`);
  }

  updateStoreContext(db, coll.name, pathPrefix, context);
}

/**
 * Check which collections don't have any context defined.
 * Returns collections that have no context entries at all (not even root context).
 */
export function getCollectionsWithoutContext(db: Database): { name: string; pwd: string; doc_count: number }[] {
  // Get all collections from DB
  const allCollections = getStoreCollections(db);

  // Filter to those without context
  const collectionsWithoutContext: { name: string; pwd: string; doc_count: number }[] = [];

  for (const coll of allCollections) {
    // Check if collection has any context
    if (!coll.context || Object.keys(coll.context).length === 0) {
      // Get doc count from database
      const stats = db.prepare(`
        SELECT COUNT(d.id) as doc_count
        FROM documents d
        WHERE d.collection = ? AND d.active = 1
      `).get(coll.name) as { doc_count: number } | null;

      collectionsWithoutContext.push({
        name: coll.name,
        pwd: coll.path,
        doc_count: stats?.doc_count || 0,
      });
    }
  }

  return collectionsWithoutContext.sort((a, b) => a.name.localeCompare(b.name));
}

/**
 * Get top-level directories in a collection that don't have context.
 * Useful for suggesting where context might be needed.
 */
export function getTopLevelPathsWithoutContext(db: Database, collectionName: string): string[] {
  // Get all paths in the collection from database
  const paths = db.prepare(`
    SELECT DISTINCT path FROM documents
    WHERE collection = ? AND active = 1
  `).all(collectionName) as { path: string }[];

  // Get existing contexts for this collection from DB
  const dbColl = getStoreCollection(db, collectionName);
  if (!dbColl) return [];

  const contextPrefixes = new Set<string>();
  if (dbColl.context) {
    for (const prefix of Object.keys(dbColl.context)) {
      contextPrefixes.add(prefix);
    }
  }

  // Extract top-level directories (first path component)
  const topLevelDirs = new Set<string>();
  for (const { path } of paths) {
    const parts = path.split('/').filter(Boolean);
    if (parts.length > 1) {
      const dir = parts[0];
      if (dir) topLevelDirs.add(dir);
    }
  }

  // Filter out directories that already have context (exact or parent)
  const missing: string[] = [];
  for (const dir of topLevelDirs) {
    let hasContext = false;

    // Check if this dir or any parent has context
    for (const prefix of contextPrefixes) {
      if (prefix === '' || prefix === dir || dir.startsWith(prefix + '/')) {
        hasContext = true;
        break;
      }
    }

    if (!hasContext) {
      missing.push(dir);
    }
  }

  return missing.sort();
}

// =============================================================================
// FTS Search
// =============================================================================

export function sanitizeFTS5Term(term: string): string {
  return term.replace(/[^\p{L}\p{M}\p{N}'_]/gu, '').toLowerCase();
}

/**
 * Check if a token is a hyphenated compound word (e.g., multi-agent, DEC-0054, gpt-4).
 * Returns true if the token contains internal hyphens between word/digit characters.
 */
function isHyphenatedToken(token: string): boolean {
  return /^[\p{L}\p{N}][\p{L}\p{N}'-]*-[\p{L}\p{N}][\p{L}\p{N}'-]*$/u.test(token);
}

/**
 * Sanitize a hyphenated term into an FTS5 phrase by splitting on hyphens
 * and sanitizing each part. Returns the parts joined by spaces for use
 * inside FTS5 quotes: "multi agent" matches "multi-agent" in porter tokenizer.
 */
function sanitizeHyphenatedTerm(term: string): string {
  return term.split('-').map(t => sanitizeFTS5Term(t)).filter(t => t).join(' ');
}

/**
 * Check if a token is a dotted version/version-like string (e.g., 2026.4.10, 3.14.0).
 * Returns true if splitting on dots yields at least 2 non-empty parts consisting of
 * word/digit characters only. This avoids incorrectly splitting tokens with leading/
 * trailing dots. Version strings like "2026.4.10" split into ["2026","4","10"] (3 parts).
 */
function isDottedToken(token: string): boolean {
  const parts = token.split('.');
  return parts.length >= 2 && parts.every(p => p.length > 0 && /^[\p{L}\p{N}_]+$/u.test(p));
}

/**
 * Sanitize a dotted term into individual FTS5 tokens joined with AND.
 * e.g. "2026.4.10" → '"2026"* AND "4"* AND "10"*'
 * The AND ensures all parts must appear, matching how the porter tokenizer
 * indexes dotted strings.
 */
function sanitizeDottedTerm(term: string): string {
  return term.split('.').map(t => sanitizeFTS5Term(t)).filter(t => t).map(t => `"${t}"*`).join(' AND ');
}

/**
 * Parse lex query syntax into FTS5 query.
 *
 * Supports:
 * - Quoted phrases: "exact phrase" → "exact phrase" (exact match)
 * - Negation: -term or -"phrase" → uses FTS5 NOT operator
 * - Hyphenated tokens: multi-agent, DEC-0054, gpt-4 → treated as phrases
 * - Plain terms: term → "term"* (prefix match)
 *
 * FTS5 NOT is a binary operator: `term1 NOT term2` means "match term1 but not term2".
 * So `-term` only works when there are also positive terms.
 *
 * Hyphen disambiguation: `-sports` at a word boundary is negation, but `multi-agent`
 * (where `-` is between word characters) is treated as a hyphenated phrase.
 * When a leading `-` is followed by what looks like a hyphenated compound word
 * (e.g., `-multi-agent`), the entire token is treated as a negated phrase.
 *
 * Examples:
 *   performance -sports     → "performance"* NOT "sports"*
 *   "machine learning"      → "machine learning"
 *   multi-agent memory      → "multi agent" AND "memory"*
 *   DEC-0054               → "dec 0054"
 *   -multi-agent            → NOT "multi agent"
 */
function buildFTS5Query(query: string): string | null {
  const positive: string[] = [];
  const negative: string[] = [];

  let i = 0;
  const s = query.trim();

  while (i < s.length) {
    // Skip whitespace
    while (i < s.length && /\s/.test(s[i]!)) i++;
    if (i >= s.length) break;

    // Check for negation prefix
    const negated = s[i] === '-';
    if (negated) i++;

    // Check for quoted phrase
    if (s[i] === '"') {
      const start = i + 1;
      i++;
      while (i < s.length && s[i] !== '"') i++;
      const phrase = s.slice(start, i).trim();
      i++; // skip closing quote
      if (phrase.length > 0) {
        const sanitized = sanitizeFTS5Phrase(phrase);
        if (sanitized) {
          const ftsPhrase = `"${sanitized}"`;  // Exact phrase, no prefix match
          if (negated) {
            negative.push(ftsPhrase);
          } else {
            positive.push(ftsPhrase);
          }
        }
      }
    } else {
      // Plain term (until whitespace or quote)
      const start = i;
      while (i < s.length && !/[\s"]/.test(s[i]!)) i++;
      const term = s.slice(start, i);

      // Handle hyphenated tokens: multi-agent, DEC-0054, gpt-4
      // These get split into phrase queries so FTS5 porter tokenizer matches them.
      if (isHyphenatedToken(term)) {
        const sanitized = sanitizeHyphenatedTerm(term);
        if (sanitized) {
          const ftsPhrase = `"${sanitized}"`;  // Phrase match (no prefix)
          if (negated) {
            negative.push(ftsPhrase);
          } else {
            positive.push(ftsPhrase);
          }
        }
      } else if (isDottedToken(term)) {
        // Handle dotted version strings: 2026.4.10, 3.14.0, v1.2.3
        // The porter tokenizer splits on dots, so the index has individual tokens.
        // We AND all parts together so the query matches documents containing all parts.
        const sanitized = sanitizeDottedTerm(term);
        if (sanitized) {
          // sanitizeDottedTerm already wraps each part in quotes with prefix match
          if (negated) {
            // Wrap multi-token AND expression in parens for NOT negation
            negative.push(`(${sanitized})`);
          } else {
            // Flatten individual AND'd terms into the positive list so they combine
            // correctly with other terms (avoids double-wrapping in outer AND).
            for (const part of sanitized.split(' AND ')) {
              positive.push(part.trim());
            }
          }
        }
      } else if (containsCjk(term)) {
        const sanitized = sanitizeFTS5Phrase(term);
        if (sanitized) {
          const ftsPhrase = `"${sanitized}"`;  // CJK phrase over character tokens
          if (negated) {
            negative.push(ftsPhrase);
          } else {
            positive.push(ftsPhrase);
          }
        }
      } else {
        const parts = splitPunctuatedTerm(term);
        if (parts.length >= 2) {
          // Internal punctuation separators (/, :, @, etc.) split into an FTS5 phrase
          // matching how porter unicode61 tokenizes paths, URIs, and email addresses (#9).
          const ftsPhrase = `"${parts.join(' ')}"`;
          if (negated) {
            negative.push(ftsPhrase);
          } else {
            positive.push(ftsPhrase);
          }
        } else if (parts.length === 1) {
          const ftsTerm = `"${parts[0]}"*`;  // Prefix match
          if (negated) {
            negative.push(ftsTerm);
          } else {
            positive.push(ftsTerm);
          }
        }
      }
    }
  }

  if (positive.length === 0 && negative.length === 0) return null;

  // If only negative terms, we can't search (FTS5 NOT is binary)
  if (positive.length === 0) return null;

  // Join positive terms with AND
  let result = positive.join(' AND ');

  // Add NOT clause for negative terms
  for (const neg of negative) {
    result = `${result} NOT ${neg}`;
  }

  return result;
}

/**
 * Validate that a vec/hyde query doesn't use lex-only syntax.
 * Returns error message if invalid, null if valid.
 */
export function validateSemanticQuery(query: string): string | null {
  // Check for negation syntax — only at token boundaries (start of string or after whitespace).
  // Hyphenated words like "real-time" or "write-ahead" must not trigger this.
  if (/(^|\s)-[\w"]/.test(query)) {
    return 'Negation (-term) is not supported in vec/hyde queries. Use lex for exclusions.';
  }
  return null;
}

export function validateLexQuery(query: string): string | null {
  if (/[\r\n]/.test(query)) {
    return 'Lex queries must be a single line. Remove newline characters or split into separate lex: lines.';
  }
  const quoteCount = (query.match(/"/g) ?? []).length;
  if (quoteCount % 2 === 1) {
    return 'Lex query has an unmatched double quote ("). Add the closing quote or remove it.';
  }
  return null;
}

/** One collection, several (OR), or all (undefined). */
type CollectionScope = string | readonly string[] | undefined;

function scopedCollectionNames(scope: CollectionScope): string[] | undefined {
  if (scope == null) return undefined;
  const names = (typeof scope === "string" ? [scope] : Array.from(scope))
    .map(n => n.trim())
    .filter(n => n.length > 0);
  return Array.from(new Set(names));
}

/**
 * Resolve effective collection scope for default retrieval (#15):
 * - Explicit scope (including `[]`) is preserved verbatim.
 * - Unscoped (`undefined`) restricts to registered collections in
 *   `store_collections` whenever config has been synced (`store_config.config_hash`)
 *   or collections are registered, so documents belonging to collections dropped
 *   from config (`syncConfigToDb`) do not leak into default queries.
 *   Unconfigured legacy DBs with neither `store_collections` nor `config_hash`
 *   remain unrestricted.
 */
function resolveRetrievalCollections(db: Database, scope: CollectionScope): string[] | undefined {
  const explicit = scopedCollectionNames(scope);
  if (explicit !== undefined) return explicit;
  const registered = db.prepare(`SELECT name FROM store_collections ORDER BY name`).all<{ name: string }>();
  if (registered.length > 0) {
    return registered.map(r => r.name);
  }
  const hasConfigHash = db.prepare(`SELECT 1 FROM store_config WHERE key = 'config_hash'`).get();
  if (hasConfigHash) {
    return [];
  }
  return undefined;
}

const COLLECTION_FILTER = "AND d.collection IN (SELECT value FROM json_each(?))";

/** Rank an FTS5 expression in scope, then hydrate only the winning rowids. */
export function searchRankedFTS(db: Database, expression: string, limit: number,
  collections: readonly string[] | undefined, allowedPaths?: AllowedPathScopeInput, marker?: string,
  orderByCollectionScope = false) {
  const explicitScope = collections !== undefined;
  const effectiveCollections = resolveRetrievalCollections(db, collections);
  if (effectiveCollections?.length === 0 || limit === 0) return [];
  const acquiredScope = acquireAllowedPathScope(db, allowedPaths, effectiveCollections);
  const scope = acquiredScope.scope;
  const ordered = orderByCollectionScope && explicitScope && effectiveCollections !== undefined && effectiveCollections.length > 1;
  const highlight = marker !== undefined;
  try {
    // Read ranks and hydrated rows from one snapshot, even if another writer updates the index.
    return db.transaction(() => {
      const collectionJson = effectiveCollections ? JSON.stringify(effectiveCollections) : undefined;
      const rankParams = collectionJson === undefined ? [expression]
        : ordered ? [collectionJson, expression] : [expression, collectionJson];
      // CROSS JOIN keeps FTS MATCH ahead of relational filters, without a global candidate cap.
      const ranked = db.prepare(`
        ${ordered ? "WITH requested AS MATERIALIZED (SELECT key, value FROM json_each(?))" : ""}
        SELECT d.id, bm25(documents_fts, 1.5, 4.0, 1.0) AS rank
        FROM documents_fts
        CROSS JOIN documents d ON d.id = documents_fts.rowid
        ${ordered ? "CROSS JOIN requested ON requested.value = d.collection" : ""}
        WHERE documents_fts MATCH ? AND d.active = 1
          ${effectiveCollections && !ordered ? COLLECTION_FILTER : ""}
          ${scope?.filterSql ?? ""}
        ORDER BY rank, ${ordered ? "requested.key" : "d.collection"}, d.path LIMIT ?
      `).all<{ id: number; rank: number }>(...rankParams, ...(scope ? [scope.id] : []), limit);
      if (ranked.length === 0) return [];

      const ids = JSON.stringify(ranked.map(row => row.id));
      const rows = db.prepare(`
        SELECT d.id, d.collection, d.path, d.hash, d.title, d.modified_at, c.doc,
          ${highlight ? "highlight(documents_fts, 2, ?, ?)" : "''"} AS highlighted
        FROM json_each(?) AS winner
        CROSS JOIN documents d ON d.id = winner.value
        ${highlight ? "CROSS JOIN documents_fts ON documents_fts.rowid = d.id" : ""}
        CROSS JOIN content c ON c.hash = d.hash
        ${highlight ? "WHERE documents_fts MATCH ?" : ""}
      `).all<{
        id: number; collection: string; path: string; hash: string; title: string;
        modified_at: string; doc: string; highlighted: string;
      }>(...(highlight ? [marker, marker, ids, expression] : [ids]));
      const byId = new Map(rows.map(row => [row.id, row]));
      return ranked.flatMap(({ id, rank }) => {
        const row = byId.get(id);
        return row ? [{ ...row, rank }] : [];
      });
    })();
  } finally {
    acquiredScope.release();
  }
}

export function searchFTS(db: Database, query: string, limit: number = 20,
  collectionName?: string | readonly string[], allowedPaths?: AllowedPathScopeInput): SearchResult[] {
  const ftsQuery = buildFTS5Query(query);
  if (!ftsQuery) return [];
  const rows = searchRankedFTS(db, ftsQuery, limit, scopedCollectionNames(collectionName), allowedPaths, undefined, true);
  return rows.map(row => {
    // Convert bm25 (negative, lower is better) into a stable [0..1) score where higher is better.
    // FTS5 BM25 scores are negative (e.g., -10 is strong, -2 is weak).
    // |x| / (1 + |x|) maps: strong(-10)→0.91, medium(-2)→0.67, weak(-0.5)→0.33, none(0)→0.
    // Monotonic and query-independent — no per-query normalization needed.
    const score = Math.abs(row.rank) / (1 + Math.abs(row.rank));
    const displayPath = `${row.collection}/${row.path}`;
    const filepath = `qmd://${displayPath}`;
    return {
      filepath,
      displayPath,
      title: row.title,
      hash: row.hash,
      docid: getDocid(row.hash),
      collectionName: row.collection,
      modifiedAt: row.modified_at,
      bodyLength: row.doc.length,
      body: row.doc,
      context: getContextForFile(db, filepath),
      score,
      source: "fts" as const,
      ref: {
        collection: row.collection, path: row.path, docHash: row.hash,
        chunkPos: 0, chunkLen: row.doc.length, seq: null, embedFingerprint: null,
      },
    };
  });
}

// =============================================================================
// Vector Search
// =============================================================================

/** sqlite-vec rejects k above this in MATCH queries (v0.1.9). */
const SQLITE_VEC_MAX_K = 4096;

type VecMatch = { hash_seq: string; distance: number };

/**
 * Exact sqlite-vec KNN constrained to active, current-model document chunks.
 *
 * sqlite-vec v0.1.9 recognizes an IN constraint on a vec0 primary key during
 * MATCH. Keeping the relational filters inside the IN subquery avoids the old
 * direct vec0 JOIN hang while making the collection allowlist part of native
 * KNN rather than an incomplete post-filter. EXISTS instead of JOIN + DISTINCT
 * keeps one row per chunk without a temporary B-tree.
 */
function knnVecScan(
  db: Database,
  embedding: readonly number[],
  k: number,
  model: string,
  fingerprint: string,
  collectionJson: string | undefined,
  scope: CompiledAllowedPathScope | undefined,
): VecMatch[] {
  const vecK = Math.max(1, Math.min(SQLITE_VEC_MAX_K, k));
  return db.prepare(`
    SELECT hash_seq, distance
    FROM vectors_vec
    WHERE embedding MATCH ?
      AND k = ?
      AND hash_seq IN (
        SELECT cv.hash || '_' || cv.seq
        FROM content_vectors cv
        WHERE cv.model = ?
          AND cv.embed_fingerprint = ?
          AND EXISTS (
            SELECT 1 FROM documents d
            WHERE d.hash = cv.hash
              AND d.active = 1
              ${collectionJson ? COLLECTION_FILTER : ""}
              ${scope?.filterSql ?? ""}
          )
      )
  `).all(
    new Float32Array(embedding),
    vecK,
    model,
    fingerprint,
    ...(collectionJson ? [collectionJson] : []),
    ...(scope ? [scope.id] : []),
  ) as VecMatch[];
}

/** Global KNN without relational filters; hydration re-applies all of them. */
function knnVecScanUnfiltered(db: Database, embedding: readonly number[], k: number): VecMatch[] {
  return db.prepare(`SELECT hash_seq, distance FROM vectors_vec WHERE embedding MATCH ? AND k = ?`)
    .all(new Float32Array(embedding), Math.max(1, Math.min(SQLITE_VEC_MAX_K, k))) as VecMatch[];
}

/**
 * Exact cosine fallback when sqlite-vec's 4,096 KNN ceiling is saturated by
 * heavily chunked documents before `limit` distinct documents are reached (A6).
 */
function exactCosineFallbackScan(
  db: Database,
  embedding: readonly number[],
  model: string,
  fingerprint: string,
  collectionJson: string | undefined,
  scope: CompiledAllowedPathScope | undefined,
  limit: number,
): VecMatch[] {
  const rows = db.prepare(`
    SELECT
      cv.hash,
      cv.seq,
      MIN(vec_distance_cosine(v.embedding, ?)) AS distance
    FROM content_vectors cv
    JOIN vectors_vec v ON v.hash_seq = cv.hash || '_' || cv.seq
    WHERE cv.model = ?
      AND cv.embed_fingerprint = ?
      AND EXISTS (
        SELECT 1 FROM documents d
        WHERE d.hash = cv.hash
          AND d.active = 1
          ${collectionJson ? COLLECTION_FILTER : ""}
          ${scope?.filterSql ?? ""}
      )
    GROUP BY cv.hash
    ORDER BY distance ASC, cv.hash ASC
    LIMIT ?
  `).all(
    new Float32Array(embedding),
    model,
    fingerprint,
    ...(collectionJson ? [collectionJson] : []),
    ...(scope ? [scope.id] : []),
    limit,
  ) as Array<{ hash: string; seq: number; distance: number }>;
  return rows.map(row => ({ hash_seq: `${row.hash}_${row.seq}`, distance: row.distance }));
}

function buildRawAllowedPathIndex(
  db: Database,
  allowedPaths: AllowedDocumentPaths,
  names: readonly string[] | undefined,
): { sets: Map<string, Set<string>>; stats: AllowedPathScopeStats } | undefined {
  const entries = Object.entries(allowedPaths);
  if (entries.length === 0) return undefined;
  const sets = new Map<string, Set<string>>();
  for (const [collection, paths] of entries) {
    if (!Array.isArray(paths)) {
      throw new TypeError(`allowedPaths[${JSON.stringify(collection)}] must be an array`);
    }
    sets.set(collection, new Set(paths));
  }
  const candidateCollections = names !== undefined
    ? Array.from(new Set(names))
    : (db.prepare("SELECT DISTINCT collection FROM documents WHERE active = 1 ORDER BY collection")
        .all<{ collection: string }>()
        .map(row => row.collection));
  const candidateSet = names !== undefined ? new Set(candidateCollections) : undefined;
  const unrestrictedCollections = candidateCollections.filter(c => !sets.has(c));
  let totalPaths = 0;
  for (const [collection, pathSet] of sets) {
    if (candidateSet === undefined || candidateSet.has(collection)) {
      totalPaths += pathSet.size;
    }
  }
  return {
    sets,
    stats: {
      tableName: "",
      totalPaths,
      unrestrictedCollections,
      restrictedCollections: Array.from(sets.keys()),
    },
  };
}

export interface VectorScanOptions {
  embedding: readonly number[];
  model: string;
  limit?: number;
  collections?: string | readonly string[];
  allowedPaths?: AllowedPathScopeInput;
  trace?: VectorSearchTrace;
}

export interface ReadOnlyVectorScanner {
  scanVector(options: VectorScanOptions): SearchResult[];
  close(): void;
}

/** Open an existing index without initializing or repairing its schema. */
export function openReadOnlyVectorScanner(dbPath: string): ReadOnlyVectorScanner {
  const db = openReadOnlyDatabase(dbPath);
  try {
    loadSqliteVec(db);
  } catch (error) {
    db.close();
    throw error;
  }
  return {
    scanVector({ embedding, model, limit = 20, collections, allowedPaths, trace }) {
      // TEMP allowlists must stay writable. Release the WAL snapshot even on a trace or SQL error.
      db.exec("BEGIN");
      try {
        const scope = vectorScanScope(db, limit, collections, trace);
        if (!scope) return [];
        trace?.({ stage: "embedding", durationMs: 0 }); // Already computed by the caller.
        return scanVectorMatches(db, embedding, model, scope, trace, allowedPaths);
      } finally {
        try {
          db.exec("COMMIT");
        } catch {
          // SQLite may have already rolled back on an internal error; preserve the original error.
        }
      }
    },
    close: () => db.close(),
  };
}

/**
 * Check whether legacy `vectors_vec` fallback scanning is permitted on this DB.
 *
 * - On v1 DBs (or DBs without ledger tables), fallback is allowed whenever `vectors_vec` exists.
 * - On v2 DBs (`user_version >= 2` with ledger tables), never fall back to raw `vectors_vec`
 *   once `doc_manifests` has any rows OR if `content_vectors` contains incomplete/partial chunk
 *   groups (e.g. a 1-of-2 partial doc rejected by v1 -> v2 migration, Astra #5). Complete
 *   raw-seeded v2 fixtures with empty `doc_manifests` continue to work cleanly.
 */
function hasLegacyMigrationRan(db: Database): boolean {
  if (getLedgerSchemaVersion(db) < LEDGER_SCHEMA_VERSION || !hasLedgerTables(db)) {
    return false;
  }
  try {
    const migrated = db.prepare(
      `SELECT value FROM store_config WHERE key = 'ledger_legacy_migration_ran'`,
    ).get() as { value: string } | undefined;
    return migrated?.value === "1";
  } catch {
    return false;
  }
}

function canUseLegacyVectorFallback(db: Database): boolean {
  const hasLegacyVecTable = db.prepare(
    `SELECT 1 FROM sqlite_master WHERE type='table' AND name='vectors_vec'`,
  ).get() != null;
  if (!hasLegacyVecTable) return false;
  if (getLedgerSchemaVersion(db) < LEDGER_SCHEMA_VERSION || !hasLedgerTables(db)) {
    return true;
  }
  if (db.prepare(`SELECT 1 FROM doc_manifests LIMIT 1`).get() != null) {
    return false;
  }
  if (hasLegacyMigrationRan(db)) {
    return false;
  }
  try {
    const incomplete = db.prepare(`
      SELECT 1
      FROM content_vectors
      GROUP BY hash, model, embed_fingerprint
      HAVING COUNT(*) < MAX(total_chunks)
         OR (MAX(total_chunks) > 1 AND (MIN(seq) != 0 OR MAX(seq) != COUNT(*) - 1))
      LIMIT 1
    `).get();
    if (incomplete != null) {
      return false;
    }
  } catch {
    return false;
  }
  return true;
}

/**
 * Check whether the database has any searchable vector index (either at least one
 * serving complete v2 ledger manifest or a valid legacy `vectors_vec` table).
 */
export function hasVectorIndex(db: Database): boolean {
  if (hasLedgerTables(db)) {
    const hasServing = db.prepare(`
      SELECT 1 FROM doc_manifests
      WHERE serving = 1 AND state = 'complete'
      LIMIT 1
    `).get();
    if (hasServing != null) return true;
  }
  return canUseLegacyVectorFallback(db);
}

function findActiveLedgerSpaceForScan(
  db: Database,
  model: string,
  dimensions?: number,
): EmbedSpaceRow | null {
  if (!hasLedgerTables(db)) return null;
  const spaceFp = computeEmbeddingSpaceFingerprint(model);
  const space = dimensions !== undefined
    ? findEmbedSpace(db, model, spaceFp, dimensions)
    : findEmbedSpace(db, model, spaceFp);
  if (!space) return null;
  const vecTable = spaceVecTableName(space.id);
  const vecTableExists = db.prepare(
    `SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?`,
  ).get(vecTable);
  if (!vecTableExists) return null;
  const hasServing = db.prepare(`
    SELECT 1 FROM doc_manifests
    WHERE space_id = ? AND serving = 1 AND state = 'complete'
    LIMIT 1
  `).get(space.id);
  return hasServing ? space : null;
}

function knnLedgerVecScanScoped(
  db: Database,
  spaceId: number,
  queryVec: Float32Array,
  k: number,
  collectionJson: string | undefined,
  scope: CompiledAllowedPathScope | undefined,
): LedgerVectorMatch[] {
  const vecTable = spaceVecTableName(spaceId);
  const vecK = Math.max(1, Math.min(SQLITE_VEC_MAX_K, k));
  const rows = db.prepare(`
    SELECT rowid AS vectorId, distance
    FROM ${vecTable}
    WHERE embedding MATCH ?
      AND k = ?
      AND rowid IN (
        SELECT mc.vector_id
        FROM doc_manifests m
        JOIN manifest_chunks mc ON mc.manifest_id = m.id
        WHERE m.space_id = ?
          AND m.serving = 1
          AND m.state = 'complete'
          AND EXISTS (
            SELECT 1 FROM documents d
            WHERE d.hash = m.doc_hash
              AND d.active = 1
              ${collectionJson ? COLLECTION_FILTER : ""}
              ${scope?.filterSql ?? ""}
          )
      )
  `).all<{ vectorId: number | bigint; distance: number }>(
    queryVec,
    vecK,
    spaceId,
    ...(collectionJson ? [collectionJson] : []),
    ...(scope ? [scope.id] : []),
  );
  return rows.map(row => ({
    vectorId: Number(row.vectorId),
    distance: Number(row.distance),
  }));
}

function exactLedgerCosineFallbackScan(
  db: Database,
  spaceId: number,
  queryVec: Float32Array,
  collectionJson: string | undefined,
  scope: CompiledAllowedPathScope | undefined,
  limit: number,
): LedgerVectorMatch[] {
  const rows = db.prepare(`
    SELECT
      mc.vector_id AS vectorId,
      MIN(vec_distance_cosine(cv.embedding, ?)) AS distance
    FROM doc_manifests m
    JOIN manifest_chunks mc ON mc.manifest_id = m.id
    JOIN chunk_vectors cv ON cv.id = mc.vector_id
    WHERE m.space_id = ?
      AND m.serving = 1
      AND m.state = 'complete'
      AND EXISTS (
        SELECT 1 FROM documents d
        WHERE d.hash = m.doc_hash
          AND d.active = 1
          ${collectionJson ? COLLECTION_FILTER : ""}
          ${scope?.filterSql ?? ""}
      )
    GROUP BY m.doc_hash
    ORDER BY distance ASC, m.doc_hash ASC
    LIMIT ?
  `).all<{ vectorId: number | bigint; distance: number }>(
    queryVec,
    spaceId,
    ...(collectionJson ? [collectionJson] : []),
    ...(scope ? [scope.id] : []),
    limit,
  );
  return rows.map(row => ({
    vectorId: Number(row.vectorId),
    distance: Number(row.distance),
  }));
}

function vectorScanScope(db: Database, limit: number, collectionName: CollectionScope, trace?: VectorSearchTrace) {
  const indexCheckStart = performance.now();
  const tableExists = hasVectorIndex(db);
  trace?.({ stage: "index_check", durationMs: performance.now() - indexCheckStart });
  if (!tableExists) return;

  const requestedLimit = Math.max(0, Math.floor(limit));
  if (requestedLimit === 0) return;

  const scopeStart = performance.now();
  const names = resolveRetrievalCollections(db, collectionName);
  trace?.({ stage: "scope_resolution", durationMs: performance.now() - scopeStart });
  // An explicit empty allowlist (or config with zero registered collections) must never broaden into a global search.
  if (names?.length === 0) return;
  return { names, requestedLimit };
}

export async function searchVec(
  db: Database,
  query: string,
  model: string,
  limit: number = 20,
  collectionName?: string | readonly string[],
  session?: ILLMSession,
  precomputedEmbedding?: number[],
  llm?: LlamaCpp,
  trace?: VectorSearchTrace,
  allowedPaths?: AllowedPathScopeInput,
  onEmbedError?: (error: EmbedError) => void,
): Promise<SearchResult[]> {
  const scope = vectorScanScope(db, limit, collectionName, trace);
  if (!scope) return [];
  const embeddingStart = performance.now();
  let embedding: number[] | null = precomputedEmbedding ?? null;
  if (!embedding) {
    let embedFailure: EmbedError | null = null;
    try {
      embedding = await getEmbedding(query, model, true, session, llm);
      if (!embedding) {
        embedFailure = llm?.lastEmbedError
          ?? new EmbedError("backend_unavailable", "Query embedding returned no vector");
      }
    } catch (error) {
      if (error instanceof Error && error.name === "AbortError") throw error;
      if (error instanceof SessionReleasedError) throw error;
      if (isEmbedError(error) && (error.code === "model_mismatch" || error.code === "aborted")) throw error;
      embedFailure = isEmbedError(error)
        ? error
        : new EmbedError(
            "backend_unavailable",
            error instanceof Error ? error.message : String(error),
            { cause: error },
          );
      embedding = null;
    }
    if (embedFailure) {
      if (onEmbedError) {
        onEmbedError(embedFailure);
      } else {
        console.error(`Embedding error: ${embedFailure.message}`);
      }
    }
  }
  trace?.({ stage: "embedding", durationMs: performance.now() - embeddingStart });
  if (!embedding) return [];
  // Ranks, hydrated rows and winning bodies come from one snapshot.
  return withLazyContentVectorMigration(db,
    () => db.transaction(() => scanVectorMatches(db, embedding, model, scope, trace, allowedPaths))());
}

type HydratedVectorDocRow = {
  hash_seq: string;
  hash: string;
  seq: number;
  pos: number;
  chunk_len: number;
  embed_fingerprint: string;
  collection: string;
  path: string;
  filepath: string;
  display_path: string;
  title: string;
  modified_at: string;
};

type HydratedLedgerVectorDocRow = {
  vector_id: number;
  hash: string;
  seq: number;
  pos: number;
  chunk_len: number;
  embed_fingerprint: string;
  collection: string;
  path: string;
  filepath: string;
  display_path: string;
  title: string;
  modified_at: string;
};

function scanLedgerVectorMatches(
  db: Database,
  space: EmbedSpaceRow,
  embedding: readonly number[],
  { names, requestedLimit }: { names?: string[]; requestedLimit: number },
  trace?: VectorSearchTrace,
  allowedPaths?: AllowedPathScopeInput,
): SearchResult[] {
  const collectionJson = names ? JSON.stringify(names) : undefined;
  const queryVec = new Float32Array(embedding);

  let acquiredScope = allowedPaths instanceof CompiledAllowedPathScope
    ? acquireAllowedPathScope(db, allowedPaths, names)
    : undefined;
  const rawAllowedIndex = allowedPaths !== undefined && !(allowedPaths instanceof CompiledAllowedPathScope)
    ? buildRawAllowedPathIndex(db, allowedPaths, names)
    : undefined;

  const ensureCompiledScope = (): CompiledAllowedPathScope | undefined => {
    if (acquiredScope) return acquiredScope.scope;
    if (!rawAllowedIndex) return undefined;
    acquiredScope = acquireAllowedPathScope(db, allowedPaths, names);
    return acquiredScope.scope;
  };

  let candidateK = Math.min(SQLITE_VEC_MAX_K, Math.max(20, requestedLimit * 4));
  let attempt = 1;

  // Estimate effective scope density over the space's serving manifests (no chunker_fp
  // filter: every serving=1 manifest in `space.id` is compatible -> zero dark window).
  const vecCounts = db.prepare(`
    SELECT
      (SELECT COUNT(*) FROM chunk_vectors WHERE space_id = ?) AS total,
      (SELECT COUNT(*)
       FROM doc_manifests m
       JOIN manifest_chunks mc ON mc.manifest_id = m.id
       WHERE m.space_id = ? AND m.serving = 1 AND m.state = 'complete') AS current
  `).get<{ total: number; current: number }>(space.id, space.id)!;
  const freshRatio = vecCounts.total > 0 ? Math.min(1, vecCounts.current / vecCounts.total) : 0;
  const scopeStats: AllowedPathScopeStats | undefined = acquiredScope?.scope ?? rawAllowedIndex?.stats;
  const scopeDensity = estimateScopeDensity(db, {
    totalActiveVectors: vecCounts.current,
    collectionNames: names,
    allowedPathScope: scopeStats,
  });
  let scopedKnn = !shouldUseUnfilteredKnn(freshRatio * scopeDensity);

  const collectionPriority = new Map(names?.map((name, index) => [name, index]));
  const pathOrder = (a: HydratedLedgerVectorDocRow, b: HydratedLedgerVectorDocRow): number => {
    const priorityA = collectionPriority.get(a.collection) ?? Number.MAX_SAFE_INTEGER;
    const priorityB = collectionPriority.get(b.collection) ?? Number.MAX_SAFE_INTEGER;
    return priorityA - priorityB || a.filepath.localeCompare(b.filepath);
  };

  const hydrateMatches = (
    matches: readonly LedgerVectorMatch[],
    sqlScope: CompiledAllowedPathScope | undefined,
  ): HydratedLedgerVectorDocRow[] => {
    const vectorIds = JSON.stringify(matches.map(m => m.vectorId));
    const rawRows = db.prepare(`
      SELECT
        mc.vector_id AS vector_id,
        m.doc_hash AS hash,
        mc.seq,
        mc.pos,
        mc.len AS chunk_len,
        m.chunker_fp AS embed_fingerprint,
        d.collection,
        d.path,
        'qmd://' || d.collection || '/' || d.path AS filepath,
        d.collection || '/' || d.path AS display_path,
        d.title,
        d.modified_at
      FROM json_each(?) AS k
      CROSS JOIN manifest_chunks mc ON mc.vector_id = CAST(k.value AS INTEGER)
      CROSS JOIN doc_manifests m ON m.id = mc.manifest_id
      CROSS JOIN documents d ON d.hash = m.doc_hash
      WHERE m.space_id = ?
        AND m.serving = 1
        AND m.state = 'complete'
        AND d.active = 1
        ${collectionJson ? COLLECTION_FILTER : ""}
        ${sqlScope?.filterSql ?? ""}
    `).all(
      vectorIds,
      space.id,
      ...(collectionJson ? [collectionJson] : []),
      ...(sqlScope ? [sqlScope.id] : []),
    ) as HydratedLedgerVectorDocRow[];
    if (sqlScope || !rawAllowedIndex) return rawRows;
    return rawRows.filter(row => {
      const allowedSet = rawAllowedIndex.sets.get(row.collection);
      return allowedSet === undefined || allowedSet.has(row.path);
    });
  };

  const buildByHash = (matches: readonly LedgerVectorMatch[], docRows: readonly HydratedLedgerVectorDocRow[]) => {
    const distanceMap = new Map<number, number>();
    for (const match of matches) {
      const prev = distanceMap.get(match.vectorId);
      if (prev === undefined || match.distance < prev) {
        distanceMap.set(match.vectorId, match.distance);
      }
    }
    const byHash = new Map<string, {
      bestChunk: HydratedLedgerVectorDocRow;
      bestDist: number;
      paths: Map<string, HydratedLedgerVectorDocRow>;
    }>();
    for (const row of docRows) {
      const distance = distanceMap.get(Number(row.vector_id));
      if (distance === undefined) continue;
      const existing = byHash.get(row.hash);
      if (!existing) {
        byHash.set(row.hash, {
          bestChunk: row,
          bestDist: distance,
          paths: new Map([[row.filepath, row]]),
        });
        continue;
      }
      existing.paths.set(row.filepath, row);
      if (
        distance < existing.bestDist
        || (distance === existing.bestDist && (pathOrder(row, existing.bestChunk) || row.seq - existing.bestChunk.seq) < 0)
      ) {
        existing.bestChunk = row;
        existing.bestDist = distance;
      }
    }
    return byHash;
  };

  const finalizeWinners = (
    byHash: Map<string, { bestChunk: HydratedLedgerVectorDocRow; bestDist: number; paths: Map<string, HydratedLedgerVectorDocRow> }>,
  ): SearchResult[] => {
    const winners = Array.from(byHash.values())
      .sort((a, b) => a.bestDist - b.bestDist || a.bestChunk.hash.localeCompare(b.bestChunk.hash))
      .slice(0, requestedLimit);
    if (winners.length === 0) return [];
    const bodies = new Map(db.prepare(`SELECT hash, doc FROM content WHERE hash IN (SELECT value FROM json_each(?))`)
      .all<{ hash: string; doc: string }>(JSON.stringify(winners.map(winner => winner.bestChunk.hash)))
      .map(row => [row.hash, row.doc]));
    return winners.flatMap(({ bestChunk, bestDist, paths }) => {
      const body = bodies.get(bestChunk.hash);
      if (body === undefined) return [];
      const orderedPaths = Array.from(paths.values()).sort(pathOrder);
      const primary = orderedPaths[0] ?? bestChunk;
      const aliases = orderedPaths.slice(1).map(row => ({
        filepath: row.filepath,
        displayPath: row.display_path,
        title: row.title,
        collectionName: row.collection,
      }));
      return [{
        filepath: primary.filepath,
        displayPath: primary.display_path,
        title: primary.title,
        hash: bestChunk.hash,
        docid: getDocid(bestChunk.hash),
        collectionName: primary.collection,
        modifiedAt: primary.modified_at,
        bodyLength: body.length,
        body,
        context: getContextForFile(db, primary.filepath),
        score: 1 - bestDist,
        source: "vec" as const,
        chunkPos: bestChunk.pos,
        chunkLen: bestChunk.chunk_len,
        ref: {
          collection: primary.collection, path: primary.path, docHash: bestChunk.hash,
          chunkPos: bestChunk.pos, chunkLen: bestChunk.chunk_len,
          seq: bestChunk.seq, embedFingerprint: bestChunk.embed_fingerprint,
        },
        ...(aliases.length > 0 ? { aliases } : {}),
      } satisfies SearchResult];
    });
  };

  try {
    while (true) {
      const activeScope = scopedKnn ? ensureCompiledScope() : acquiredScope?.scope;
      const vectorScanStart = performance.now();
      const vecResults = scopedKnn
        ? knnLedgerVecScanScoped(db, space.id, queryVec, candidateK, collectionJson, activeScope)
        : scanLedgerSpaceVectors(db, { spaceId: space.id, queryEmbedding: queryVec, k: candidateK });
      trace?.({
        stage: "vector_scan_knn",
        durationMs: performance.now() - vectorScanStart,
        attempt,
        candidateK,
      });
      if (vecResults.length === 0) return [];

      const hydrationStart = performance.now();
      const docRows = hydrateMatches(vecResults, activeScope);
      trace?.({
        stage: "hydration",
        durationMs: performance.now() - hydrationStart,
        attempt,
        candidateK,
      });

      const resultMappingStart = performance.now();
      const byHash = buildByHash(vecResults, docRows);

      if (
        candidateK === SQLITE_VEC_MAX_K
        && scopedKnn
        && vecResults.length >= candidateK
        && byHash.size < requestedLimit
      ) {
        const fallbackScope = ensureCompiledScope();
        const fallbackMatches = exactLedgerCosineFallbackScan(
          db,
          space.id,
          queryVec,
          collectionJson,
          fallbackScope,
          requestedLimit,
        );
        const fallbackRows = fallbackMatches.length > 0
          ? hydrateMatches(fallbackMatches, fallbackScope)
          : [];
        const fallbackResults = finalizeWinners(buildByHash(fallbackMatches, fallbackRows));
        trace?.({
          stage: "result_mapping",
          durationMs: performance.now() - resultMappingStart,
          attempt,
          candidateK,
        });
        return fallbackResults;
      }

      const done = byHash.size >= requestedLimit || vecResults.length < candidateK
        || (candidateK === SQLITE_VEC_MAX_K && scopedKnn);
      const results = done ? finalizeWinners(byHash) : undefined;
      trace?.({
        stage: "result_mapping",
        durationMs: performance.now() - resultMappingStart,
        attempt,
        candidateK,
      });
      if (results) return results;

      const hydratedVectors = new Set(docRows.map(row => Number(row.vector_id))).size;
      if (!scopedKnn && (hydratedVectors * 4 < vecResults.length || candidateK === SQLITE_VEC_MAX_K)) {
        scopedKnn = true;
      } else {
        candidateK = Math.min(SQLITE_VEC_MAX_K, candidateK * 2);
      }
      attempt++;
    }
  } finally {
    acquiredScope?.release();
  }
}

function scanVectorMatches(db: Database, embedding: readonly number[], model: string,
  { names, requestedLimit }: { names?: string[]; requestedLimit: number },
  trace?: VectorSearchTrace, allowedPaths?: AllowedPathScopeInput): SearchResult[] {
  const ledgerSpace = findActiveLedgerSpaceForScan(db, model, embedding.length);
  if (ledgerSpace) {
    return scanLedgerVectorMatches(db, ledgerSpace, embedding, { names, requestedLimit }, trace, allowedPaths);
  }
  if (!canUseLegacyVectorFallback(db)) return [];

  const collectionJson = names ? JSON.stringify(names) : undefined;
  const fingerprint = getEmbeddingFingerprint(model, getEmbeddingChunkStrategy(db));

  // If caller already compiled a shared CompiledAllowedPathScope (e.g. hybrid query),
  // borrow it directly. For raw AllowedDocumentPaths, build a lightweight in-memory
  // Set index first and only materialize temp.qmd_allowed_paths when scoped KNN or
  // exact fallback actually needs SQL-side filtering (B4 / U4).
  let acquiredScope = allowedPaths instanceof CompiledAllowedPathScope
    ? acquireAllowedPathScope(db, allowedPaths, names)
    : undefined;
  const rawAllowedIndex = allowedPaths !== undefined && !(allowedPaths instanceof CompiledAllowedPathScope)
    ? buildRawAllowedPathIndex(db, allowedPaths, names)
    : undefined;

  const ensureCompiledScope = (): CompiledAllowedPathScope | undefined => {
    if (acquiredScope) return acquiredScope.scope;
    if (!rawAllowedIndex) return undefined;
    acquiredScope = acquireAllowedPathScope(db, allowedPaths, names);
    return acquiredScope.scope;
  };

  let candidateK = Math.min(SQLITE_VEC_MAX_K, Math.max(20, requestedLimit * 4));
  let attempt = 1;

  // Estimate effective scope density (model/fingerprint freshness * collection & allowlist density).
  // Dense allowlists (>= retrieval.denseScopeThreshold, default 0.35) take the fast unfiltered KNN
  // + scoped hydration post-filter path instead of scanning a giant IN subquery.
  const vectors = db.prepare(`
    SELECT
      (SELECT count(*) FROM content_vectors) AS total,
      (SELECT count(*) FROM content_vectors WHERE model = ? AND embed_fingerprint = ?) AS current
  `).get<{ total: number; current: number }>(model, fingerprint)!;
  const freshRatio = vectors.total > 0 ? vectors.current / vectors.total : 0;
  const scopeStats: AllowedPathScopeStats | undefined = acquiredScope?.scope ?? rawAllowedIndex?.stats;
  const scopeDensity = estimateScopeDensity(db, {
    totalActiveVectors: vectors.current,
    collectionNames: names,
    allowedPathScope: scopeStats,
  });
  let scopedKnn = !shouldUseUnfilteredKnn(freshRatio * scopeDensity);

  const collectionPriority = new Map(names?.map((name, index) => [name, index]));
  const pathOrder = (a: HydratedVectorDocRow, b: HydratedVectorDocRow): number => {
    const priorityA = collectionPriority.get(a.collection) ?? Number.MAX_SAFE_INTEGER;
    const priorityB = collectionPriority.get(b.collection) ?? Number.MAX_SAFE_INTEGER;
    return priorityA - priorityB || a.filepath.localeCompare(b.filepath);
  };

  const hydrateMatches = (
    matches: readonly VecMatch[],
    sqlScope: CompiledAllowedPathScope | undefined,
  ): HydratedVectorDocRow[] => {
    const keys = JSON.stringify(matches.map(({ hash_seq }) => {
      const separator = hash_seq.lastIndexOf("_");
      return [hash_seq.slice(0, separator), Number(hash_seq.slice(separator + 1))];
    }));
    const rawRows = db.prepare(`
      SELECT
        cv.hash || '_' || cv.seq AS hash_seq,
        cv.hash,
        cv.seq,
        cv.pos,
        cv.chunk_len,
        cv.embed_fingerprint,
        d.collection,
        d.path,
        'qmd://' || d.collection || '/' || d.path AS filepath,
        d.collection || '/' || d.path AS display_path,
        d.title,
        d.modified_at
      FROM json_each(?) AS k
      CROSS JOIN content_vectors cv ON cv.hash = json_extract(k.value, '$[0]')
        AND cv.seq = json_extract(k.value, '$[1]')
      CROSS JOIN documents d ON d.hash = cv.hash
      WHERE d.active = 1
        AND cv.model = ?
        AND cv.embed_fingerprint = ?
        ${collectionJson ? COLLECTION_FILTER : ""}
        ${sqlScope?.filterSql ?? ""}
    `).all(
      keys,
      model,
      fingerprint,
      ...(collectionJson ? [collectionJson] : []),
      ...(sqlScope ? [sqlScope.id] : []),
    ) as HydratedVectorDocRow[];
    if (sqlScope || !rawAllowedIndex) return rawRows;
    return rawRows.filter(row => {
      const allowedSet = rawAllowedIndex.sets.get(row.collection);
      return allowedSet === undefined || allowedSet.has(row.path);
    });
  };

  const buildByHash = (matches: readonly VecMatch[], docRows: readonly HydratedVectorDocRow[]) => {
    const distanceMap = new Map(matches.map(result => [result.hash_seq, result.distance]));
    const byHash = new Map<string, {
      bestChunk: HydratedVectorDocRow;
      bestDist: number;
      paths: Map<string, HydratedVectorDocRow>;
    }>();
    for (const row of docRows) {
      const distance = distanceMap.get(row.hash_seq);
      if (distance === undefined) continue;
      const existing = byHash.get(row.hash);
      if (!existing) {
        byHash.set(row.hash, {
          bestChunk: row,
          bestDist: distance,
          paths: new Map([[row.filepath, row]]),
        });
        continue;
      }
      existing.paths.set(row.filepath, row);
      if (
        distance < existing.bestDist
        || (distance === existing.bestDist && (pathOrder(row, existing.bestChunk) || row.seq - existing.bestChunk.seq) < 0)
      ) {
        existing.bestChunk = row;
        existing.bestDist = distance;
      }
    }
    return byHash;
  };

  const finalizeWinners = (
    byHash: Map<string, { bestChunk: HydratedVectorDocRow; bestDist: number; paths: Map<string, HydratedVectorDocRow> }>,
  ): SearchResult[] => {
    const winners = Array.from(byHash.values())
      .sort((a, b) => a.bestDist - b.bestDist || a.bestChunk.hash.localeCompare(b.bestChunk.hash))
      .slice(0, requestedLimit);
    if (winners.length === 0) return [];
    const bodies = new Map(db.prepare(`SELECT hash, doc FROM content WHERE hash IN (SELECT value FROM json_each(?))`)
      .all<{ hash: string; doc: string }>(JSON.stringify(winners.map(winner => winner.bestChunk.hash)))
      .map(row => [row.hash, row.doc]));
    return winners.flatMap(({ bestChunk, bestDist, paths }) => {
      const body = bodies.get(bestChunk.hash);
      if (body === undefined) return [];
      const orderedPaths = Array.from(paths.values()).sort(pathOrder);
      const primary = orderedPaths[0] ?? bestChunk;
      const aliases = orderedPaths.slice(1).map(row => ({
        filepath: row.filepath,
        displayPath: row.display_path,
        title: row.title,
        collectionName: row.collection,
      }));
      return [{
        filepath: primary.filepath,
        displayPath: primary.display_path,
        title: primary.title,
        hash: bestChunk.hash,
        docid: getDocid(bestChunk.hash),
        collectionName: primary.collection,
        modifiedAt: primary.modified_at,
        bodyLength: body.length,
        body,
        context: getContextForFile(db, primary.filepath),
        score: 1 - bestDist,
        source: "vec" as const,
        chunkPos: bestChunk.pos,
        chunkLen: bestChunk.chunk_len,
        ref: {
          collection: primary.collection, path: primary.path, docHash: bestChunk.hash,
          chunkPos: bestChunk.pos, chunkLen: bestChunk.chunk_len,
          seq: bestChunk.seq, embedFingerprint: bestChunk.embed_fingerprint,
        },
        ...(aliases.length > 0 ? { aliases } : {}),
      } satisfies SearchResult];
    });
  };

  try {
    while (true) {
      const activeScope = scopedKnn ? ensureCompiledScope() : acquiredScope?.scope;
      const vectorScanStart = performance.now();
      const vecResults = scopedKnn
        ? knnVecScan(db, embedding, candidateK, model, fingerprint, collectionJson, activeScope)
        : knnVecScanUnfiltered(db, embedding, candidateK);
      trace?.({
        stage: "vector_scan_knn",
        durationMs: performance.now() - vectorScanStart,
        attempt,
        candidateK,
      });
      if (vecResults.length === 0) return [];

      const hydrationStart = performance.now();
      const docRows = hydrateMatches(vecResults, activeScope);
      trace?.({
        stage: "hydration",
        durationMs: performance.now() - hydrationStart,
        attempt,
        candidateK,
      });

      const resultMappingStart = performance.now();
      const byHash = buildByHash(vecResults, docRows);

      // Exact cosine fallback (A6): if scoped KNN saturated sqlite-vec's 4,096 ceiling
      // before finding `requestedLimit` distinct documents (e.g. one huge document dominates
      // nearest chunks), run exact cosine distance over eligible vectors deduplicated per hash.
      if (
        candidateK === SQLITE_VEC_MAX_K
        && scopedKnn
        && vecResults.length >= candidateK
        && byHash.size < requestedLimit
      ) {
        const fallbackScope = ensureCompiledScope();
        const fallbackMatches = exactCosineFallbackScan(
          db,
          embedding,
          model,
          fingerprint,
          collectionJson,
          fallbackScope,
          requestedLimit,
        );
        const fallbackRows = fallbackMatches.length > 0
          ? hydrateMatches(fallbackMatches, fallbackScope)
          : [];
        const fallbackResults = finalizeWinners(buildByHash(fallbackMatches, fallbackRows));
        trace?.({
          stage: "result_mapping",
          durationMs: performance.now() - resultMappingStart,
          attempt,
          candidateK,
        });
        return fallbackResults;
      }

      const done = byHash.size >= requestedLimit || vecResults.length < candidateK
        || (candidateK === SQLITE_VEC_MAX_K && scopedKnn);
      const results = done ? finalizeWinners(byHash) : undefined;
      trace?.({
        stage: "result_mapping",
        durationMs: performance.now() - resultMappingStart,
        attempt,
        candidateK,
      });
      if (results) return results;

      // A full unfiltered page that hydrated sparsely is mostly stale or out-of-scope
      // vectors; doubling k would just rescan them. Scoped KNN only returns usable
      // chunks, so switch at the current k instead of climbing to the maximum (#791/#803).
      const hydratedChunks = new Set(docRows.map(row => row.hash_seq)).size;
      if (!scopedKnn && (hydratedChunks * 4 < vecResults.length || candidateK === SQLITE_VEC_MAX_K)) {
        scopedKnn = true;
      } else {
        candidateK = Math.min(SQLITE_VEC_MAX_K, candidateK * 2);
      }
      attempt++;
    }
  } finally {
    acquiredScope?.release();
  }
}

// =============================================================================
// Embeddings
// =============================================================================

export type QueryEmbeddingResult =
  | { kind: "ready"; embedding: number[]; model: string }
  | { kind: "index_empty" }
  | { kind: "failed"; error: EmbedError };

function shouldUseStrictEmbed(llm: LlamaCpp): boolean {
  return typeof llm.embedStrict === "function"
    && (Object.prototype.hasOwnProperty.call(llm, "embedStrict") || llm.embed === LlamaCpp.prototype.embed);
}

/**
 * Embed a query string with a discriminated outcome distinguishing a cold/empty vector
 * index from an actual model load/inference failure (#5 / U5).
 */
export async function embedQueryForStore(
  store: Store,
  text: string,
  options?: { model?: string; signal?: AbortSignal },
): Promise<QueryEmbeddingResult> {
  if (options?.signal?.aborted) {
    const reason = options.signal.reason;
    return {
      kind: "failed",
      error: isEmbedError(reason)
        ? reason
        : new EmbedError("aborted", reason instanceof Error ? reason.message : "Query embedding aborted", { cause: reason }),
    };
  }

  const hasLedgerServing = hasLedgerTables(store.db) && Boolean(
    store.db.prepare(`
      SELECT 1 FROM doc_manifests
      WHERE serving = 1 AND state = 'complete'
      LIMIT 1
    `).get(),
  );
  if (!hasLedgerServing) {
    if (!canUseLegacyVectorFallback(store.db)) {
      return { kind: "index_empty" };
    }
    const hasAnyVectors = withLazyContentVectorMigration(
      store.db,
      () => Boolean(store.db.prepare(`SELECT 1 FROM content_vectors LIMIT 1`).get()),
    );
    if (!hasAnyVectors) {
      return { kind: "index_empty" };
    }
  }

  const llm = getLlm(store);
  const model = options?.model ?? llm.embedModelName;
  const formattedText = formatQueryForEmbedding(text, model);
  try {
    let result: { embedding: number[]; model: string } | null;
    if (shouldUseStrictEmbed(llm)) {
      result = await llm.embedStrict(formattedText, { model, isQuery: true });
    } else {
      result = await llm.embed(formattedText, { model, isQuery: true });
    }
    if (options?.signal?.aborted) {
      const reason = options.signal.reason;
      return {
        kind: "failed",
        error: new EmbedError("aborted", reason instanceof Error ? reason.message : "Query embedding aborted", { cause: reason }),
      };
    }
    if (!result) {
      return {
        kind: "failed",
        error: llm.lastEmbedError ?? new EmbedError("backend_unavailable", "Query embedding returned no vector"),
      };
    }
    return { kind: "ready", embedding: result.embedding, model: result.model };
  } catch (error) {
    const embedError = isEmbedError(error)
      ? error
      : new EmbedError(
          error instanceof Error && error.name === "AbortError" ? "aborted" : "backend_unavailable",
          error instanceof Error ? error.message : String(error),
          { cause: error },
        );
    return { kind: "failed", error: embedError };
  }
}

async function getEmbedding(text: string, model: string, isQuery: boolean, session?: ILLMSession, llmOverride?: LlamaCpp): Promise<number[] | null> {
  // Format text using the appropriate prompt template
  const formattedText = isQuery ? formatQueryForEmbedding(text, model) : formatDocForEmbedding(text, undefined, model);
  if (session) {
    const result = typeof session.embedStrict === "function"
      ? await session.embedStrict(formattedText, { model, isQuery })
      : await session.embed(formattedText, { model, isQuery });
    return result?.embedding || null;
  }
  const llm = llmOverride ?? getDefaultLlamaCpp();
  const result = shouldUseStrictEmbed(llm)
    ? await llm.embedStrict(formattedText, { model, isQuery })
    : await llm.embed(formattedText, { model, isQuery });
  return result?.embedding || null;
}

/**
 * Get all unique content hashes that need embeddings (from active documents).
 * Returns hash, document body, and a sample path for display purposes.
 */
function getHashesForEmbedding(db: Database, model: string = DEFAULT_EMBED_MODEL): { hash: string; body: string; path: string }[] {
  const fingerprint = getEmbeddingFingerprint(model, getEmbeddingChunkStrategy(db));
  const space = findEmbedSpace(db, model, computeEmbeddingSpaceFingerprint(model));
  if (space) {
    return db.prepare(`
      SELECT d.hash, c.doc as body, MIN(d.path) as path
      FROM documents d
      JOIN content c ON d.hash = c.hash
      LEFT JOIN doc_manifests m
        ON m.doc_hash = d.hash
        AND m.space_id = ?
        AND m.chunker_fp = ?
        AND m.state IN ('complete', 'empty')
        AND m.last_error IS NULL
      WHERE d.active = 1
        AND m.id IS NULL
      GROUP BY d.hash
    `).all(space.id, fingerprint) as { hash: string; body: string; path: string }[];
  }
  if (hasLegacyMigrationRan(db)) {
    return withLazyContentVectorMigration(db, () => {
      db.prepare(`SELECT 1 FROM content_vectors WHERE embed_fingerprint = '' LIMIT 0`).get();
      return db.prepare(`
        SELECT d.hash, c.doc as body, MIN(d.path) as path
        FROM documents d
        JOIN content c ON d.hash = c.hash
        LEFT JOIN content_embedding_empty e ON e.hash = d.hash AND e.model = ? AND e.embed_fingerprint = ?
        WHERE d.active = 1
          AND e.hash IS NULL
        GROUP BY d.hash
      `).all(model, fingerprint) as { hash: string; body: string; path: string }[];
    });
  }
  return withLazyContentVectorMigration(db, () => db.prepare(`
    SELECT d.hash, c.doc as body, MIN(d.path) as path
    FROM documents d
    JOIN content c ON d.hash = c.hash
    LEFT JOIN (
      SELECT hash, model, COUNT(*) AS chunk_count, MAX(total_chunks) AS expected_chunks
      FROM content_vectors
      WHERE model = ? AND embed_fingerprint = ?
      GROUP BY hash, model, embed_fingerprint
    ) v ON d.hash = v.hash
    LEFT JOIN content_embedding_empty e ON e.hash = d.hash AND e.model = ? AND e.embed_fingerprint = ?
    WHERE d.active = 1
      AND e.hash IS NULL
      AND (v.hash IS NULL OR v.chunk_count < v.expected_chunks)
    GROUP BY d.hash
  `).all(model, fingerprint, model, fingerprint) as { hash: string; body: string; path: string }[]);
}

/**
 * Clear embeddings for the whole index, or just for one collection.
 *
 * When `collection` is omitted the entire content_vectors table is emptied and
 * the vectors_vec virtual table is dropped (it is recreated with the right
 * dimensions on the next embed run).
 *
 * When `collection` is provided, only vectors whose hash is referenced
 * exclusively by active documents in that collection are removed. Hashes
 * shared with active documents in other collections are left in place so
 * vector search keeps working there (content_vectors is keyed globally by
 * content hash; identical document bodies across collections share a row).
 * vectors_vec is preserved so other collections keep working unless the scoped
 * clear empties content_vectors entirely, in which case it is dropped so the
 * next embed can recreate the table with the current dimensions.
 */
export function clearAllEmbeddings(db: Database, collection?: string): void {
  ensureEmptyEmbeddingTable(db);
  if (!collection) {
    db.transaction(() => {
      db.exec(`DELETE FROM content_vectors`);
      db.exec(`DELETE FROM content_embedding_empty`);
      db.exec(`DROP TABLE IF EXISTS vectors_vec`);
      clearAllEmbeddingInputs(db);
      if (hasLedgerTables(db)) {
        const spaces = db.prepare(`SELECT id FROM embed_spaces`).all<{ id: number }>();
        db.exec(`DELETE FROM manifest_chunks`);
        db.exec(`DELETE FROM doc_manifests`);
        db.exec(`DELETE FROM chunk_vectors`);
        for (const space of spaces) {
          db.exec(`DROP TABLE IF EXISTS ${spaceVecTableName(Number(space.id))}`);
        }
        db.exec(`DELETE FROM embed_spaces`);
      }
    }).immediate();
    removePreMigrationBackup(dbPathByConnection.get(db));
    return;
  }

  const exclusiveHashesQuery = `
    SELECT DISTINCT d.hash
    FROM documents d
    WHERE d.collection = ? AND d.active = 1
      AND NOT EXISTS (
        SELECT 1 FROM documents d2
        WHERE d2.hash = d.hash
          AND d2.active = 1
          AND d2.collection != d.collection
      )
  `;

  // Astra #10: Also release input-cache ownership for inactive/retracted hashes in this
  // collection that are not referenced by any active document in another collection.
  const collectionCacheReleaseQuery = `
    SELECT DISTINCT d.hash
    FROM documents d
    WHERE d.collection = ?
      AND NOT EXISTS (
        SELECT 1 FROM documents d2
        WHERE d2.hash = d.hash
          AND d2.active = 1
          AND d2.collection != d.collection
      )
  `;

  withLazyContentVectorMigration(db, () => db.transaction(() => {
    const cacheReleaseHashes = (db.prepare(collectionCacheReleaseQuery).all(collection) as Array<{ hash: string }>)
      .map(row => row.hash);

    const vecTableExists = db
      .prepare(`SELECT 1 FROM sqlite_master WHERE type='table' AND name='vectors_vec'`)
      .get();

    if (vecTableExists) {
      const hashSeqRows = db.prepare(`
        SELECT cv.hash, cv.seq
        FROM content_vectors cv
        WHERE cv.hash IN (${exclusiveHashesQuery})
      `).all(collection) as { hash: string; seq: number }[];

      const delVec = db.prepare(`DELETE FROM vectors_vec WHERE hash_seq = ?`);
      for (const row of hashSeqRows) {
        delVec.run(`${row.hash}_${row.seq}`);
      }
    }

    db.prepare(`
      DELETE FROM content_vectors
      WHERE hash IN (${exclusiveHashesQuery})
    `).run(collection);
    db.prepare(`DELETE FROM content_embedding_empty WHERE hash IN (${exclusiveHashesQuery})`).run(collection);

    if (hasLedgerTables(db)) {
      gcEmbeddingLedger(db, { collection });
      const remainingManifests = (db.prepare(`SELECT COUNT(*) AS n FROM doc_manifests`).get() as { n: number }).n;
      const remainingVectors = (db.prepare(`SELECT COUNT(*) AS n FROM chunk_vectors`).get() as { n: number }).n;
      if (remainingManifests === 0 && remainingVectors === 0) {
        const spaces = db.prepare(`SELECT id FROM embed_spaces`).all<{ id: number }>();
        for (const space of spaces) {
          db.exec(`DROP TABLE IF EXISTS ${spaceVecTableName(Number(space.id))}`);
        }
        db.exec(`DELETE FROM embed_spaces`);
      }
    }

    if (cacheReleaseHashes.length > 0) {
      releaseDocumentEmbeddingInputs(db, cacheReleaseHashes);
    }
    gcUnreferencedEmbeddingInputs(db);

    const remaining = db
      .prepare(`SELECT COUNT(*) AS n FROM content_vectors`)
      .get() as { n: number };
    if (remaining.n === 0) {
      db.exec(`DROP TABLE IF EXISTS vectors_vec`);
    }
  }).immediate());
  removePreMigrationBackup(dbPathByConnection.get(db));
}

type EmbeddingRow = {
  hash: string;
  seq: number;
  pos: number;
  embedding: Float32Array;
  totalChunks: number;
  chunkLen: number;
};

/**
 * Insert embeddings into both content_vectors and vectors_vec in one IMMEDIATE
 * transaction. The hash_seq key is formatted as "hash_seq" for vectors_vec.
 * Returns the number of rows written.
 *
 * content_vectors is inserted first so that getHashesForEmbedding (which checks
 * only content_vectors) won't re-select the hash on a crash between the two inserts.
 *
 * vectors_vec uses DELETE + INSERT instead of INSERT OR REPLACE because sqlite-vec's
 * vec0 virtual tables silently ignore the OR REPLACE conflict clause (#598).
 */
function insertEmbeddings(
  db: Database,
  rows: readonly EmbeddingRow[],
  model: string,
  embeddedAt: string,
  fingerprint: string,
  requireActiveDocument: boolean,
): number {
  if (rows.length === 0) return 0;
  return withLazyContentVectorMigration(db, () => db.transaction(() => {
    const activeStmt = db.prepare("SELECT 1 FROM documents WHERE hash = ? AND active = 1 LIMIT 1");
    const insertContentVectorStmt = db.prepare(`INSERT OR REPLACE INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)`);
    const deleteVecStmt = db.prepare(`DELETE FROM vectors_vec WHERE hash_seq = ?`);
    const insertVecStmt = db.prepare(`INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)`);
    const activeByHash = new Map<string, boolean>();
    let inserted = 0;
    for (const row of rows) {
      // Model inference runs outside SQLite. A sync may retract the last owner
      // of this hash in the meantime; never recreate its orphaned vector.
      if (requireActiveDocument) {
        let active = activeByHash.get(row.hash);
        if (active === undefined) {
          active = activeStmt.get(row.hash) != null;
          activeByHash.set(row.hash, active);
        }
        if (!active) continue;
      }
      // Completion metadata and vector data must commit (or roll back) together.
      const hashSeq = `${row.hash}_${row.seq}`;
      insertContentVectorStmt.run(row.hash, row.seq, row.pos, row.chunkLen, model, fingerprint, row.totalChunks, embeddedAt);
      deleteVecStmt.run(hashSeq);
      insertVecStmt.run(hashSeq, row.embedding);
      inserted++;
    }
    return inserted;
  }).immediate());
}

/** Insert a single embedding; see insertEmbeddings. */
export function insertEmbedding(
  db: Database,
  hash: string,
  seq: number,
  pos: number,
  embedding: Float32Array,
  model: string,
  embeddedAt: string,
  totalChunks: number = 1,
  fingerprint: string = getEmbeddingFingerprint(model, getEmbeddingChunkStrategy(db)),
  chunkLen: number = 0,
  requireActiveDocument = false,
): boolean {
  return insertEmbeddings(db, [{ hash, seq, pos, embedding, totalChunks, chunkLen }],
    model, embeddedAt, fingerprint, requireActiveDocument) === 1;
}

// =============================================================================
// Query expansion
// =============================================================================

export async function expandQuery(query: string, model: string = DEFAULT_QUERY_MODEL, db: Database, llmOverride?: LlamaCpp): Promise<ExpandedQuery[]> {
  // Check cache first — stored as JSON preserving types. Intent is
  // deliberately absent from both the cache key and the generation call:
  // feeding caller intent to the expansion model contaminates sub-queries
  // with intent meta-language (see LlamaCpp.expandQuery), and keying the
  // cache by intent multiplied the poisoned entries per (query, intent) pair.
  const cacheKey = getCacheKey("expandQuery", { query, model });
  const cached = getCachedResult(db, cacheKey);
  if (cached) {
    try {
      const parsed = JSON.parse(cached) as unknown;
      if (!Array.isArray(parsed)) return [];
      const rows = parsed as Array<Record<string, unknown>>;
      // Migrate old cache format: { type, text } → { type, query }
      if (rows.length > 0 && typeof rows[0]?.query === "string") {
        return rows.map((r) => ({ type: r.type as ExpandedQuery["type"], query: String(r.query) }));
      } else if (rows.length > 0 && typeof rows[0]?.text === "string") {
        return rows.map((r) => ({ type: r.type as ExpandedQuery["type"], query: String(r.text) }));
      }
    } catch {
      // Old cache format (pre-typed, newline-separated text) — re-expand
    }
  }

  const llm = llmOverride ?? getDefaultLlamaCpp();
  // Note: LlamaCpp uses hardcoded model, model parameter is ignored
  const results = await llm.expandQuery(query);

  // Map Queryable[] → ExpandedQuery[] (same shape, decoupled from llm.ts internals).
  // Filter out entries that duplicate the original query text.
  const expanded: ExpandedQuery[] = results
    .filter(r => r.text !== query)
    .map(r => ({ type: r.type, query: r.text }));

  if (expanded.length > 0) {
    setCachedResult(db, cacheKey, JSON.stringify(expanded));
  }

  return expanded;
}

/**
 * Delete the cached expansion for a query. hybridQuery() calls this when an
 * expansion's sub-queries all came back empty — left in place, the dud entry
 * would replay the same misses on every warm repeat of the query.
 */
function deleteExpansionCacheEntry(db: Database, query: string, model: string = DEFAULT_QUERY_MODEL): void {
  const cacheKey = getCacheKey("expandQuery", { query, model });
  db.prepare(`DELETE FROM llm_cache WHERE hash = ?`).run(cacheKey);
}

// =============================================================================
// Reranking
// =============================================================================

export async function rerank(query: string, documents: { file: string; text: string }[], model: string = DEFAULT_RERANK_MODEL, db: Database, intent?: string, llmOverride?: LlamaCpp): Promise<{ file: string; score: number }[]> {
  // Prepend intent to rerank query so the reranker scores with domain context
  const rerankQuery = intent ? `${intent}\n\n${query}` : query;
  const llm = llmOverride ?? getDefaultLlamaCpp();
  // Prefer the LLM instance's resolved URI so a models.rerank swap cannot
  // reuse another model's cache entries (#764).
  const cacheModel = llm.rerankModelName ?? model;

  const cachedResults: Map<string, number> = new Map();
  const uncachedDocsByChunk: Map<string, RerankDocument> = new Map();

  // Check cache for each document
  // Cache key includes chunk text — different queries can select different chunks
  // from the same file, and the reranker score depends on which chunk was sent.
  // File path is excluded from the new cache key because the reranker score
  // depends on the chunk content, not where it came from.
  for (const doc of documents) {
    const cacheKey = getCacheKey("rerank", { query: rerankQuery, model: cacheModel, chunk: doc.text });
    const legacyCacheKey = getCacheKey("rerank", { query, file: doc.file, model: cacheModel, chunk: doc.text });
    const cached = getCachedResult(db, cacheKey) ?? getCachedResult(db, legacyCacheKey);
    if (cached !== null) {
      cachedResults.set(doc.text, parseFloat(cached));
    } else {
      uncachedDocsByChunk.set(doc.text, { file: doc.file, text: doc.text });
    }
  }

  // Rerank uncached documents using LlamaCpp
  if (uncachedDocsByChunk.size > 0) {
    const uncachedDocs = [...uncachedDocsByChunk.values()];
    const rerankResult = await llm.rerank(rerankQuery, uncachedDocs, { model: cacheModel });

    // Cache results by chunk text so identical chunks across files are scored once.
    const textByFile = new Map(uncachedDocs.map(d => [d.file, d.text]));
    for (const result of rerankResult.results) {
      const chunk = textByFile.get(result.file) || "";
      const cacheKey = getCacheKey("rerank", { query: rerankQuery, model: cacheModel, chunk });
      setCachedResult(db, cacheKey, result.score.toString());
      cachedResults.set(chunk, result.score);
    }
  }

  // Return all results sorted by score
  return documents
    .map(doc => ({ file: doc.file, score: cachedResults.get(doc.text) || 0 }))
    .sort((a, b) => b.score - a.score);
}

// =============================================================================
// Reciprocal Rank Fusion
// =============================================================================

export function reciprocalRankFusion(
  resultLists: RankedResult[][],
  weights: number[] = [],
  k: number = 60
): RankedResult[] {
  const scores = new Map<string, { result: RankedResult; rrfScore: number; topRank: number; bestVectorScore: number }>();

  for (let listIdx = 0; listIdx < resultLists.length; listIdx++) {
    const list = resultLists[listIdx];
    if (!list) continue;
    const weight = weights[listIdx] ?? 1.0;

    for (let rank = 0; rank < list.length; rank++) {
      const result = list[rank];
      if (!result) continue;
      const rrfContribution = weight / (k + rank + 1);
      const existing = scores.get(result.file);

      if (existing) {
        existing.rrfScore += rrfContribution;
        existing.topRank = Math.min(existing.topRank, rank);
        if (result.chunkPos !== undefined && result.chunkPos >= 0 && result.chunkLen !== undefined && result.chunkLen > 0 && result.score > existing.bestVectorScore) {
          existing.result.chunkPos = result.chunkPos;
          existing.result.chunkLen = result.chunkLen;
          existing.bestVectorScore = result.score;
        }
      } else {
        scores.set(result.file, {
          result,
          rrfScore: rrfContribution,
          topRank: rank,
          bestVectorScore: result.chunkPos !== undefined && result.chunkPos >= 0 && result.chunkLen !== undefined && result.chunkLen > 0
            ? result.score
            : -Infinity,
        });
      }
    }
  }

  // Top-rank bonus
  for (const entry of scores.values()) {
    if (entry.topRank === 0) {
      entry.rrfScore += 0.05;
    } else if (entry.topRank <= 2) {
      entry.rrfScore += 0.02;
    }
  }

  return Array.from(scores.values())
    .sort((a, b) => b.rrfScore - a.rrfScore)
    .map(e => ({ ...e.result, score: e.rrfScore }));
}

// =============================================================================
// Document retrieval
// =============================================================================

type DbDocRow = {
  virtual_path: string;
  display_path: string;
  title: string;
  hash: string;
  collection: string;
  path: string;
  modified_at: string;
  body_length: number;
  body?: string;
};

function normalizeLookupPathForIgnore(path: string): string {
  let normalized = path.replace(/\\/g, '/').trim();
  if (normalized.startsWith('~/')) {
    normalized = homedir() + normalized.slice(1);
  }
  return normalized;
}

function matchesIgnoreRule(relativePath: string, rule: string): boolean {
  const normalizedPath = relativePath.replace(/\\/g, '/').replace(/^\/+/, '');
  const normalizedRule = rule.replace(/\\/g, '/').replace(/^\/+/, '');
  const isMatch = picomatch(normalizedRule, { dot: true });
  return isMatch(normalizedPath);
}

function getIgnoredLookupMatch(db: Database, query: string): DocumentExcludedByIgnore | null {
  const normalizedQuery = normalizeLookupPathForIgnore(query);
  const parsedVirtual = isVirtualPath(normalizedQuery) ? parseVirtualPath(normalizedQuery) : null;
  const collections = getStoreCollections(db);

  for (const coll of collections) {
    if (!coll.ignore || coll.ignore.length === 0) continue;

    const candidates: string[] = [];

    if (parsedVirtual) {
      if (parsedVirtual.collectionName !== coll.name) continue;
      candidates.push(parsedVirtual.path);
    } else if (!coll.projected && normalizedQuery.startsWith(coll.path + '/')) {
      candidates.push(normalizedQuery.slice(coll.path.length + 1));
    } else if (!normalizedQuery.startsWith('/')) {
      const collectionPrefix = `${coll.name}/`;
      if (normalizedQuery.startsWith(collectionPrefix)) {
        candidates.push(normalizedQuery.slice(collectionPrefix.length));
      } else {
        candidates.push(normalizedQuery);
      }
    }

    for (const candidate of candidates) {
      for (const rule of coll.ignore) {
        if (matchesIgnoreRule(candidate, rule)) {
          return {
            error: "excluded_by_ignore",
            query,
            collection: coll.name,
            path: candidate,
            rule,
          };
        }
      }
    }
  }

  return null;
}

/**
 * Find a document by filename/path, docid (#hash), or unique path-boundary suffix (#4).
 * Returns document metadata without body by default.
 *
 * Strict resolution ladder:
 * 1. Exact docid (#abc123) — checks for hash-prefix collisions across distinct hashes.
 * 2. Exact canonical URI (qmd://collection/path), exact absolute path, exact
 *    collection/path, or exact relative path.
 * 3. Unique `/`-anchored path-component-boundary suffix (e.g. `notes.md` matches
 *    `docs/notes.md` when unique, never `meeting-notes.md`). Multiple matches
 *    return `{ error: "ambiguous", query, candidates }`.
 */
export function findDocument(db: Database, filename: string, options: { includeBody?: boolean } = {}): DocumentResult | DocumentLookupError {
  const ref = parseDocRef(filename, homedir());
  const bodyCol = options.includeBody ? `, content.doc as body` : ``;
  const selectCols = `
    'qmd://' || d.collection || '/' || d.path as virtual_path,
    d.collection || '/' || d.path as display_path,
    d.title,
    d.hash,
    d.collection,
    d.modified_at,
    LENGTH(content.doc) as body_length
    ${bodyCol}
  `;

  const toResult = (doc: DbDocRow): DocumentResult => {
    const virtualPath = doc.virtual_path || `qmd://${doc.collection}/${doc.display_path}`;
    const context = getContextForFile(db, virtualPath);
    return {
      filepath: virtualPath,
      displayPath: doc.display_path,
      title: doc.title,
      context,
      hash: doc.hash,
      docid: getDocid(doc.hash),
      collectionName: doc.collection,
      modifiedAt: doc.modified_at,
      bodyLength: doc.body_length,
      ...(options.includeBody && doc.body !== undefined && { body: doc.body }),
    };
  };

  const resolveRows = (rows: DbDocRow[]): DocumentResult | DocumentLookupError | null => {
    if (rows.length === 1) return toResult(rows[0]!);
    if (rows.length > 1) {
      return {
        error: "ambiguous",
        query: filename,
        candidates: rows.map(r => r.virtual_path),
      };
    }
    return null;
  };

  // Tier 1: Exact docid lookup with collision detection across distinct hashes.
  if (ref.kind === "docid") {
    const docidResult = lookupDocid(db, ref.docid);
    if (docidResult.status === "not_found") {
      return { error: "not_found", query: filename, similarFiles: [] };
    }
    if (docidResult.status === "ambiguous") {
      return { error: "ambiguous", query: filename, candidates: docidResult.candidates };
    }
    const row = db.prepare(`
      SELECT ${selectCols}
      FROM documents d
      JOIN content ON content.hash = d.hash
      WHERE 'qmd://' || d.collection || '/' || d.path = ? AND d.active = 1
      LIMIT 1
    `).get<DbDocRow>(docidResult.filepath);
    return row ? toResult(row) : { error: "not_found", query: filename, similarFiles: [] };
  }

  // Tier 2a: Exact canonical qmd:// URI (never falls back to fuzzy/suffix matching).
  if (ref.kind === "invalid_virtual") {
    return { error: "not_found", query: filename, similarFiles: findSimilarFiles(db, ref.raw, 5, 5) };
  }
  if (ref.kind === "virtual") {
    const row = db.prepare(`
      SELECT ${selectCols}
      FROM documents d
      JOIN content ON content.hash = d.hash
      WHERE d.collection = ? AND (d.path = ? OR d.path = ?) AND d.active = 1
      ORDER BY CASE WHEN d.path = ? THEN 0 ELSE 1 END
      LIMIT 1
    `).get<DbDocRow>(ref.collection, ref.path, ref.raw, ref.path);
    if (row) return toResult(row);
    const ignored = getIgnoredLookupMatch(db, ref.raw);
    if (ignored) return ignored;
    return { error: "not_found", query: filename, similarFiles: findSimilarFiles(db, ref.raw, 5, 5) };
  }

  // Tier 2b: Exact absolute filesystem path (mapped via registered collections).
  if (ref.kind === "absolute") {
    const collections = getStoreCollections(db);
    const normalizedRefPath = ref.path.replace(/\\/g, "/");
    const matches: DbDocRow[] = [];
    for (const coll of collections) {
      if (coll.projected || !coll.path) continue;
      const normalizedCollPath = coll.path.replace(/\\/g, "/");
      const prefix = normalizedCollPath.endsWith("/") ? normalizedCollPath : `${normalizedCollPath}/`;
      if (!normalizedRefPath.startsWith(prefix)) continue;
      const relativePath = normalizedRefPath.slice(prefix.length);
      if (!relativePath) continue;
      const row = db.prepare(`
        SELECT ${selectCols}
        FROM documents d
        JOIN content ON content.hash = d.hash
        WHERE d.collection = ? AND d.path = ? AND d.active = 1
        LIMIT 1
      `).get<DbDocRow>(coll.name, relativePath);
      if (row) matches.push(row);
    }
    const resolvedAbsolute = resolveRows(matches);
    if (resolvedAbsolute) return resolvedAbsolute;

    // Fallback for legacy rows that stored a literal leading-slash path.
    const exactRows = db.prepare(`
      SELECT ${selectCols}
      FROM documents d
      JOIN content ON content.hash = d.hash
      WHERE d.path = ? AND d.active = 1
      ORDER BY d.collection, d.path
      LIMIT 10
    `).all<DbDocRow>(ref.path);
    const resolvedExact = resolveRows(exactRows);
    if (resolvedExact) return resolvedExact;

    const ignored = getIgnoredLookupMatch(db, ref.raw);
    if (ignored) return ignored;
    return { error: "not_found", query: filename, similarFiles: findSimilarFiles(db, ref.raw, 5, 5) };
  }

  // Tier 2c: Relative / collection-prefixed / path-boundary suffix ladder.
  const relPath = ref.path;

  // 2c-i. Exact collection-prefixed path (`collection/path`)
  const collPrefixedRows = db.prepare(`
    SELECT ${selectCols}
    FROM documents d
    JOIN content ON content.hash = d.hash
    WHERE d.collection || '/' || d.path = ? AND d.active = 1
    ORDER BY d.collection, d.path
    LIMIT 10
  `).all<DbDocRow>(relPath);
  const resolvedCollPrefixed = resolveRows(collPrefixedRows);
  if (resolvedCollPrefixed) return resolvedCollPrefixed;

  // 2c-ii. Exact relative document path (`d.path = ?`)
  const exactPathRows = db.prepare(`
    SELECT ${selectCols}
    FROM documents d
    JOIN content ON content.hash = d.hash
    WHERE d.path = ? AND d.active = 1
    ORDER BY d.collection, d.path
    LIMIT 10
  `).all<DbDocRow>(relPath);
  const resolvedExactPath = resolveRows(exactPathRows);
  if (resolvedExactPath) return resolvedExactPath;

  // Tier 3: Unique `/`-anchored path-component-boundary suffix (`d.path LIKE '%/' || ?`).
  // Never matches mid-filename fragments like `meeting-notes.md` for `notes.md`.
  const suffixRows = db.prepare(`
    SELECT ${selectCols}
    FROM documents d
    JOIN content ON content.hash = d.hash
    WHERE d.path LIKE ? ESCAPE '#' AND d.active = 1
    ORDER BY d.collection, d.path
    LIMIT 10
  `).all<DbDocRow>(`%/${escapeLikePattern(relPath)}`);
  const resolvedSuffix = resolveRows(suffixRows);
  if (resolvedSuffix) return resolvedSuffix;

  const ignored = getIgnoredLookupMatch(db, ref.raw);
  if (ignored) return ignored;

  const similar = findSimilarFiles(db, ref.raw, 5, 5);
  return { error: "not_found", query: filename, similarFiles: similar };
}

/**
 * Get the body content for a document
 * Optionally slice by line range
 */
export function getDocumentBody(db: Database, doc: DocumentResult | { filepath: string }, fromLine?: number, maxLines?: number): string | null {
  const filepath = doc.filepath;

  // Try to resolve document by filepath (absolute or virtual)
  let row: { body: string } | null = null;

  // Try virtual path first
  if (filepath.startsWith('qmd://')) {
    const virtual = parseVirtualPath(filepath);
    const exactVirtual = virtual && `qmd://${virtual.collectionName}/${virtual.path}` === filepath ? virtual : null;
    row = exactVirtual ? db.prepare(`
      SELECT content.doc as body
      FROM documents d
      JOIN content ON content.hash = d.hash
      WHERE d.collection = ? AND d.path = ? AND d.active = 1
    `).get(exactVirtual.collectionName, exactVirtual.path) as { body: string } | null : db.prepare(`
      SELECT content.doc as body
      FROM documents d
      JOIN content ON content.hash = d.hash
      WHERE 'qmd://' || d.collection || '/' || d.path = ? AND d.active = 1
    `).get(filepath) as { body: string } | null;
  }

  // Try absolute path by looking up in DB store_collections
  if (!row) {
    const collections = getStoreCollections(db);
    for (const coll of collections) {
      if (!coll.projected && filepath.startsWith(coll.path + '/')) {
        const relativePath = filepath.slice(coll.path.length + 1);
        row = db.prepare(`
          SELECT content.doc as body
          FROM documents d
          JOIN content ON content.hash = d.hash
          WHERE d.collection = ? AND d.path = ? AND d.active = 1
        `).get(coll.name, relativePath) as { body: string } | null;
        if (row) break;
      }
    }
  }

  if (!row) return null;

  let body = row.body;
  if (fromLine !== undefined || maxLines !== undefined) {
    const lines = body.split('\n');
    const start = Math.max(0, (fromLine || 1) - 1);
    const end = maxLines !== undefined ? start + maxLines : lines.length;
    body = lines.slice(start, end).join('\n');
  }

  return body;
}


type CommaListMatch = {
  collection: string;
  path: string;
  virtualPath: string;
  bodyLength: number;
};

export type CommaListResolve =
  | { ok: true; match: CommaListMatch }
  | { ok: false; error: string };

type CommaListRow = {
  collection: string;
  path: string;
  virtual_path: string;
  body_length: number;
};

function commaListSelect(db: Database, whereSql: string, params: string[]): CommaListRow[] {
  const byteLenSql = contentByteLengthExpr(db, "content");
  return db.prepare(`
    SELECT
      d.collection,
      d.path,
      'qmd://' || d.collection || '/' || d.path as virtual_path,
      ${byteLenSql} as body_length
    FROM documents d
    JOIN content ON content.hash = d.hash
    WHERE d.active = 1 AND (${whereSql})
    ORDER BY d.collection, d.path
  `).all(...params) as CommaListRow[];
}

function finishCommaListResolve(db: Database, name: string, rows: CommaListRow[]): CommaListResolve {
  if (rows.length === 1) {
    const row = rows[0]!;
    return {
      ok: true,
      match: {
        collection: row.collection,
        path: row.path,
        virtualPath: row.virtual_path,
        bodyLength: row.body_length,
      },
    };
  }
  if (rows.length > 1) {
    return {
      ok: false,
      error: `Ambiguous path ${name}: ${rows.map(r => r.virtual_path).join(", ")}`,
    };
  }
  const similar = findSimilarFiles(db, name, 5, 3);
  let msg = `File not found: ${name}`;
  if (similar.length > 0) {
    msg += ` (did you mean: ${similar.join(", ")}?)`;
  }
  return { ok: false, error: msg };
}

/**
 * Resolve one comma-list name for multi-get (shared by CLI and SDK/MCP).
 *
 * Match order: docid / qmd:// URI (exact only), then exact collection-prefixed
 * path, then exact document path, then a path-boundary suffix (`.../name`).
 * Unanchored LIKE is never used, so a fragment like `NTAX.md` cannot silently
 * fetch `SYNTAX.md`. Multiple hits at the same tier error with the candidate
 * list instead of `LIMIT 1` (#759).
 */
export function resolveCommaListName(db: Database, name: string): CommaListResolve {
  const trimmed = name.trim();
  if (!trimmed) {
    return { ok: false, error: `File not found: ${name}` };
  }

  if (isDocid(trimmed)) {
    const docidResult = lookupDocid(db, trimmed);
    if (docidResult.status === "not_found") return finishCommaListResolve(db, trimmed, []);
    if (docidResult.status === "ambiguous") {
      return {
        ok: false,
        error: `Ambiguous docid ${trimmed}: ${docidResult.candidates.join(", ")}`,
      };
    }
    const rows = commaListSelect(
      db,
      `'qmd://' || d.collection || '/' || d.path = ?`,
      [docidResult.filepath],
    );
    return finishCommaListResolve(db, trimmed, rows);
  }

  if (isVirtualPath(trimmed)) {
    const parsed = parseVirtualPath(trimmed);
    if (!parsed) return finishCommaListResolve(db, trimmed, []);
    const rows = commaListSelect(
      db,
      `d.collection = ? AND d.path = ?`,
      [parsed.collectionName, parsed.path],
    );
    return finishCommaListResolve(db, trimmed, rows);
  }

  // 1. Exact collection-prefixed path (collection/relpath)
  let rows = commaListSelect(db, `d.collection || '/' || d.path = ?`, [trimmed]);
  if (rows.length > 0) return finishCommaListResolve(db, trimmed, rows);

  // 2. Exact document path
  rows = commaListSelect(db, `d.path = ?`, [trimmed]);
  if (rows.length > 0) return finishCommaListResolve(db, trimmed, rows);

  // 3. Path-boundary suffix: matches `dir/name`, not mid-filename fragments
  rows = commaListSelect(
    db,
    `d.path LIKE ? ESCAPE '#'`,
    [`%/${escapeLikePattern(trimmed)}`],
  );
  return finishCommaListResolve(db, trimmed, rows);
}

/**
 * Find multiple documents by glob pattern or comma-separated list
 * Returns documents without body by default (use getDocumentBody to load)
 */
export function findDocuments(
  db: Database,
  pattern: string,
  options: { includeBody?: boolean; maxBytes?: number } = {}
): { docs: MultiGetResult[]; errors: string[] } {
  // Run path matching, byte_length pre-hydration filtering, and approved body fetches
  // inside a single read snapshot so concurrent edits or renames stay consistent (Astra #4).
  return db.transaction(() => {
    const isCommaSeparated = pattern.includes(',') && !pattern.includes('*') && !pattern.includes('?') && !pattern.includes('{');
    const isSingleDocid = isDocid(pattern);
    const errors: string[] = [];
    const maxBytes = options.maxBytes ?? DEFAULT_MULTI_GET_MAX_BYTES;

    // Phase 1 (P6 / A4 / B11): fetch metadata + exact UTF-8 byte_length WITHOUT hydrating content.doc.
    const byteLenSql = contentByteLengthExpr(db, "content");
    const selectMetaCols = `
      d.id,
      'qmd://' || d.collection || '/' || d.path as virtual_path,
      d.collection || '/' || d.path as display_path,
      d.title,
      d.hash,
      d.collection,
      d.modified_at,
      ${byteLenSql} as body_length
    `;

    type MetaDocRow = Omit<DbDocRow, "body"> & { id: number };
    let fileRows: MetaDocRow[];

    if (isCommaSeparated || isSingleDocid) {
      const names = isCommaSeparated
        ? pattern.split(',').map(s => s.trim()).filter(Boolean)
        : [pattern.trim()].filter(Boolean);
      fileRows = [];
      for (const name of names) {
        const resolved = resolveCommaListName(db, name);
        if (!resolved.ok) {
          errors.push(resolved.error);
          continue;
        }
        const doc = db.prepare(`
          SELECT ${selectMetaCols}
          FROM documents d
          JOIN content ON content.hash = d.hash
          WHERE d.collection = ? AND d.path = ? AND d.active = 1
        `).get(resolved.match.collection, resolved.match.path) as MetaDocRow | null;
        if (doc) {
          fileRows.push(doc);
        } else {
          errors.push(`File not found: ${name}`);
        }
      }
    } else {
      // Glob pattern match against paths first, then batch-fetch metadata by document ID.
      const matched = matchDocumentIdsByGlob(db, pattern);
      if (matched.length === 0) {
        errors.push(`No files matched pattern: ${pattern}`);
        return { docs: [], errors };
      }
      const byId = new Map<number, MetaDocRow>();
      for (let i = 0; i < matched.length; i += MULTI_GET_ID_BATCH_SIZE) {
        const batch = matched.slice(i, i + MULTI_GET_ID_BATCH_SIZE);
        const placeholders = batch.map(() => '?').join(',');
        const rows = db.prepare(`
          SELECT ${selectMetaCols}
          FROM documents d
          JOIN content ON content.hash = d.hash
          WHERE d.id IN (${placeholders}) AND d.active = 1
        `).all(...batch.map(m => m.id)) as MetaDocRow[];
        for (const row of rows) {
          byId.set(row.id, row);
        }
      }
      fileRows = matched.flatMap(m => {
        const row = byId.get(m.id);
        return row ? [row] : [];
      });
    }

    // Phase 2: Hydrate content.doc ONLY for approved (non-skipped) rows in bounded batches.
    const bodiesByHash = new Map<string, string>();
    if (options.includeBody) {
      const approvedHashes = Array.from(new Set(
        fileRows.filter(row => row.body_length <= maxBytes).map(row => row.hash),
      ));
      for (let i = 0; i < approvedHashes.length; i += MULTI_GET_ID_BATCH_SIZE) {
        const batch = approvedHashes.slice(i, i + MULTI_GET_ID_BATCH_SIZE);
        const placeholders = batch.map(() => '?').join(',');
        const rows = db.prepare(`
          SELECT hash, doc FROM content WHERE hash IN (${placeholders})
        `).all(...batch) as { hash: string; doc: string }[];
        for (const row of rows) {
          bodiesByHash.set(row.hash, row.doc);
        }
      }
    }

    const results: MultiGetResult[] = [];

    for (const row of fileRows) {
      // Get context using virtual path
      const virtualPath = row.virtual_path || `qmd://${row.collection}/${row.display_path}`;
      const context = getContextForFile(db, virtualPath);

      if (row.body_length > maxBytes) {
        results.push({
          doc: { filepath: virtualPath, displayPath: row.display_path },
          skipped: true,
          skipReason: `File too large (${Math.round(row.body_length / 1024)}KB > ${Math.round(maxBytes / 1024)}KB)`,
        });
        continue;
      }

      const body = options.includeBody ? bodiesByHash.get(row.hash) : undefined;
      results.push({
        doc: {
          filepath: virtualPath,
          displayPath: row.display_path,
          title: row.title || row.display_path.split('/').pop() || row.display_path,
          context,
          hash: row.hash,
          docid: getDocid(row.hash),
          collectionName: row.collection,
          modifiedAt: row.modified_at,
          bodyLength: row.body_length,
          ...(options.includeBody && body !== undefined && { body }),
        },
        skipped: false,
      });
    }

    return { docs: results, errors };
  })();
}

// =============================================================================
// Status
// =============================================================================

export function getStatus(db: Database, model: string = DEFAULT_EMBED_MODEL): IndexStatus {
  // DB is source of truth for collections — config provides supplementary metadata
  const dbCollections = db.prepare(`
    SELECT
      collection as name,
      COUNT(*) as active_count,
      MAX(modified_at) as last_doc_update
    FROM documents
    WHERE active = 1
    GROUP BY collection
  `).all() as { name: string; active_count: number; last_doc_update: string | null }[];

  // Build a lookup from store_collections for path/pattern metadata
  const storeCollections = getStoreCollections(db);
  const configLookup = new Map(storeCollections.map(c => [c.name, { path: c.path, pattern: c.pattern }]));

  const collections: CollectionInfo[] = dbCollections.map(row => {
    const config = configLookup.get(row.name);
    return {
      name: row.name,
      path: config?.path ?? null,
      pattern: config?.pattern ?? null,
      documents: row.active_count,
      lastUpdated: row.last_doc_update || new Date().toISOString(),
    };
  });

  // Sort by last update time (most recent first)
  collections.sort((a, b) => {
    if (!a.lastUpdated) return 1;
    if (!b.lastUpdated) return -1;
    return new Date(b.lastUpdated).getTime() - new Date(a.lastUpdated).getTime();
  });

  const totalDocs = (db.prepare(`SELECT COUNT(*) as c FROM documents WHERE active = 1`).get() as { c: number }).c;
  const needsEmbedding = getHashesNeedingEmbedding(db, undefined, model);
  const hasVectors = hasVectorIndex(db);

  return {
    totalDocuments: totalDocs,
    semanticChunkingVersion: SEMANTIC_CHUNKING_VERSION,
    needsEmbedding,
    hasVectorIndex: hasVectors,
    collections,
  };
}

// =============================================================================
// Snippet extraction
// =============================================================================

export type SnippetResult = {
  line: number;           // 1-indexed line number of best match
  snippet: string;        // The snippet text with diff-style header
  linesBefore: number;    // Lines in document before snippet
  linesAfter: number;     // Lines in document after snippet
  snippetLines: number;   // Number of lines in snippet
};

/** Weight for intent terms relative to query terms (1.0) in snippet scoring */
export const INTENT_WEIGHT_SNIPPET = 0.3;

// Common stop words filtered from intent strings before tokenization.
// Seeded from finetune/reward.py KEY_TERM_STOPWORDS, extended with common
// 2-3 char function words so the length threshold can drop to >1 and let
// short domain terms (API, SQL, LLM, CPU, CDN, …) survive.
const INTENT_STOP_WORDS = new Set([
  // 2-char function words
  "am", "an", "as", "at", "be", "by", "do", "he", "if",
  "in", "is", "it", "me", "my", "no", "of", "on", "or", "so",
  "to", "up", "us", "we",
  // 3-char function words
  "all", "and", "any", "are", "but", "can", "did", "for", "get",
  "has", "her", "him", "his", "how", "its", "let", "may", "not",
  "our", "out", "the", "too", "was", "who", "why", "you",
  // 4+ char common words
  "also", "does", "find", "from", "have", "into", "more", "need",
  "show", "some", "tell", "that", "them", "this", "want", "what",
  "when", "will", "with", "your",
  // Search-context noise
  "about", "looking", "notes", "search", "where", "which",
]);

/**
 * Extract meaningful terms from an intent string, filtering stop words and punctuation.
 * Uses Unicode-aware punctuation stripping so domain terms like "API" survive.
 * Returns lowercase terms suitable for text matching.
 */
export function extractIntentTerms(intent: string): string[] {
  return intent.toLowerCase().split(/\s+/)
    .map(t => t.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, ""))
    .filter(t => t.length > 1 && !INTENT_STOP_WORDS.has(t));
}

export function extractSnippet(body: string, query: string, maxLen = 500, chunkPos?: number, chunkLen?: number, intent?: string): SnippetResult {
  const totalLines = body.split('\n').length;
  let searchBody = body;
  let lineOffset = 0;

  if (chunkPos !== undefined && chunkPos >= 0) {
    // Search within the chunk region, with some padding for context
    // Use provided chunkLen or fall back to max chunk size (covers variable-length chunks)
    const searchLen = chunkLen || CHUNK_SIZE_CHARS;
    const contextStart = Math.max(0, chunkPos - 100);
    const contextEnd = Math.min(body.length, chunkPos + searchLen + 100);
    searchBody = body.slice(contextStart, contextEnd);
    if (contextStart > 0) {
      lineOffset = body.slice(0, contextStart).split('\n').length - 1;
    }
  }

  const lines = searchBody.split('\n');
  const queryTerms = query.toLowerCase().split(/\s+/).filter(t => t.length > 0);
  const intentTerms = intent ? extractIntentTerms(intent) : [];
  let bestLine = 0, bestScore = -1;

  for (let i = 0; i < lines.length; i++) {
    const lineLower = (lines[i] ?? "").toLowerCase();
    let score = 0;
    for (const term of queryTerms) {
      if (lineLower.includes(term)) score += 1.0;
    }
    for (const term of intentTerms) {
      if (lineLower.includes(term)) score += INTENT_WEIGHT_SNIPPET;
    }
    if (score > bestScore) {
      bestScore = score;
      bestLine = i;
    }
  }

  if (chunkPos !== undefined && chunkPos >= 0 && bestScore <= 0) {
    if (chunkPos === 0) {
      // chunkPos=0 may be the chunk selector's initialization default for queries
      // where lexical chunk scoring found no winner (e.g. tokens filtered to empty
      // by the length>2 guard). Retry with full body so the real match isn't missed.
      return extractSnippet(body, query, maxLen, undefined, undefined, intent);
    }
    // For chunkPos > 0 the reranker actively picked this chunk. Tokens failing to
    // match literally is most likely a tokenizer limitation (quoted phrases, FTS5
    // syntax, HYDE passages, semantic hits), so anchor on the chunk start rather
    // than disregarding the reranker's pick.
    const contextStart = Math.max(0, chunkPos - 100);
    bestLine = chunkPos > contextStart
      ? searchBody.slice(0, chunkPos - contextStart).split('\n').length - 1
      : 0;
  }

  const start = Math.max(0, bestLine - 1);
  const end = Math.min(lines.length, bestLine + 3);
  const snippetLines = lines.slice(start, end);
  let snippetText = snippetLines.join('\n');

  // If we focused on a chunk window and it produced an empty/whitespace-only snippet,
  // fall back to a full-document snippet so we always show something useful.
  if (chunkPos && chunkPos > 0 && snippetText.trim().length === 0) {
    return extractSnippet(body, query, maxLen, undefined, undefined, intent);
  }

  if (snippetText.length > maxLen) snippetText = snippetText.substring(0, maxLen - 3) + "...";

  const absoluteStart = lineOffset + start + 1; // 1-indexed
  const snippetLineCount = snippetLines.length;
  const linesBefore = absoluteStart - 1;
  const linesAfter = totalLines - (absoluteStart + snippetLineCount - 1);

  // Format with diff-style header: @@ -start,count @@ (linesBefore before, linesAfter after)
  const header = `@@ -${absoluteStart},${snippetLineCount} @@ (${linesBefore} before, ${linesAfter} after)`;
  const snippet = `${header}\n${snippetText}`;

  return {
    line: lineOffset + bestLine + 1,
    snippet,
    linesBefore,
    linesAfter,
    snippetLines: snippetLineCount,
  };
}

// =============================================================================
// Shared helpers (used by both CLI and MCP)
// =============================================================================

/**
 * Add line numbers to text content.
 * Each line becomes: "{lineNum}: {content}"
 */
export function addLineNumbers(text: string, startLine: number = 1): string {
  const lines = text.split('\n');
  return lines.map((line, i) => `${startLine + i}: ${line}`).join('\n');
}

// =============================================================================
// Shared search orchestration
//
// hybridQuery() and vectorSearchQuery() are standalone functions (not Store
// methods) because they are orchestration over primitives — same rationale as
// reciprocalRankFusion(). They take a Store as first argument so both CLI
// and MCP can share the identical pipeline.
// =============================================================================

/**
 * Optional progress hooks for search orchestration.
 * CLI wires these to stderr for user feedback; MCP leaves them unset.
 */
export interface SearchHooks {
  /** BM25 probe found strong signal — expansion will be skipped */
  onStrongSignal?: (topScore: number) => void;
  /** Query expansion starting */
  onExpandStart?: () => void;
  /** Query expansion complete. Empty array = strong signal skip. elapsedMs = time taken. */
  onExpand?: (original: string, expanded: ExpandedQuery[], elapsedMs: number) => void;
  /** Embedding starting (vec/hyde queries) */
  onEmbedStart?: (count: number) => void;
  /** Embedding complete */
  onEmbedDone?: (elapsedMs: number) => void;
  /** Reranking is about to start */
  onRerankStart?: (chunkCount: number) => void;
  /** Reranking finished */
  onRerankDone?: (elapsedMs: number) => void;
}

export interface HybridQueryOptions {
  collection?: string | readonly string[];
  allowedPaths?: AllowedDocumentPaths;
  trace?: VectorSearchTrace;
  signal?: AbortSignal;
  decisionModel?: DecisionModelOptions;
  /** Optional session-start bounds supplied by a session-aware caller, not claim dates. */
  timeContext?: { sessionStartedFrom?: string; sessionStartedTo?: string };
  limit?: number;           // default 10
  minScore?: number;        // default 0
  candidateLimit?: number;  // optional cap after deduplication; default all retrieved candidates
  explain?: boolean;        // include decision-model judgment details
  intent?: string;          // domain intent hint for disambiguation
  skipRerank?: boolean;     // explicit local-only reciprocal-rank ordering
  chunkStrategy?: ChunkStrategy;
  hooks?: SearchHooks;
  /** Invoked when a retrieval lane degrades (e.g., vector embedding fails) while search continues. */
  onDegraded?: (info: { lane: "vec"; error: EmbedError }) => void;
}

export interface HybridQueryResult {
  file: string;             // internal filepath (qmd://collection/path)
  displayPath: string;
  title: string;
  body: string;             // full document body (for snippet extraction)
  bestChunk: string;        // best chunk text
  bestChunkPos: number;     // char offset of best chunk in body
  score: number;            // decision-model usefulness, or retrieval rank when explicitly skipping scoring
  context: string | null;   // user-set context
  docid: string;            // content hash prefix (6 chars)
  modifiedAt?: string;      // ISO timestamp of the source document's last modification
  ref?: PassageRef;
  explain?: HybridQueryExplain;
}

/** BM25 + literal vector recall, deduplication and independent decision-model scoring. */
export async function hybridQuery(
  store: Store, query: string, options?: HybridQueryOptions,
): Promise<HybridQueryResult[]> {
  return decisionQuery(store, query, options);
}

export interface VectorSearchOptions {
  collection?: string | readonly string[];
  /** Restrict only the listed collections to exact relative document paths. */
  allowedPaths?: AllowedDocumentPaths;
  limit?: number;           // default 10
  minScore?: number;        // default 0.3
  intent?: string;          // domain intent hint for disambiguation
  expand?: boolean;         // default true; false runs only the original query
  hooks?: Pick<SearchHooks, 'onExpand'>;
  trace?: VectorSearchTrace;
  /** Invoked when a vector query fails to embed (e.g., backend unavailable). */
  onDegraded?: (info: { lane: "vec"; error: EmbedError }) => void;
}

export interface VectorSearchResult {
  file: string;
  displayPath: string;
  title: string;
  body: string;
  score: number;
  context: string | null;
  docid: string;
  modifiedAt?: string;
  bestChunk: string;
  chunkPos: number;
  chunkLen: number;
  ref?: PassageRef;
}

/**
 * Vector-only semantic search with query expansion.
 *
 * Pipeline:
 * 1. expandQuery() → typed variants, filter to vec/hyde only (lex irrelevant here)
 * 2. searchVec() for original + vec/hyde variants (sequential — node-llama-cpp embed limitation)
 * 3. Dedup by filepath (keep max score)
 * 4. Sort by score descending, filter by minScore, slice to limit
 */
export async function vectorSearchQuery(
  store: Store,
  query: string,
  options?: VectorSearchOptions
): Promise<VectorSearchResult[]> {
  const limit = options?.limit ?? 10;
  const minScore = options?.minScore ?? 0.3;
  const collection = options?.collection;
  const allowedPaths = options?.allowedPaths;
  const intent = options?.intent;

  // #15: Preserve explicit empty scope (and zero registered collections) without invoking expandQuery.
  const effectiveCollections = resolveRetrievalCollections(store.db, collection);
  if (effectiveCollections?.length === 0) return [];

  const hasVectors = hasVectorIndex(store.db);
  if (!hasVectors) return [];

  // Expand query — filter to vec/hyde only (lex queries target FTS, not vector)
  const expandStart = Date.now();
  const allExpanded = options?.expand === false ? [] : await store.expandQuery(query);
  const vecExpanded = allExpanded.filter(q => q.type !== 'lex');
  options?.hooks?.onExpand?.(query, vecExpanded, Date.now() - expandStart);

  // Run original + vec/hyde expanded through vector, sequentially — concurrent embed() hangs.
  // Compile allowedPaths once across all expanded query variants when multiple queries run.
  const embedModel = getLlm(store).embedModelName;
  const queryTexts = [query, ...vecExpanded.map(q => q.query)];
  const allResults = new Map<string, VectorSearchResult>();
  const sharedScope = queryTexts.length > 1
    ? acquireAllowedPathScope(store.db, allowedPaths, effectiveCollections)
    : undefined;
  const effectiveAllowedPaths = sharedScope?.scope ?? allowedPaths;
  try {
    const onEmbedError = options?.onDegraded
      ? (error: EmbedError) => options.onDegraded!({ lane: "vec", error })
      : undefined;
    for (const q of queryTexts) {
      const vecResults = await store.searchVec(q, embedModel, limit, collection, undefined, undefined, options?.trace, effectiveAllowedPaths, onEmbedError);
      for (const r of vecResults) {
        const existing = allResults.get(r.filepath);
        if (!existing || r.score > existing.score) {
          allResults.set(r.filepath, {
            file: r.filepath,
            displayPath: r.displayPath,
            title: r.title,
            body: r.body || "",
            score: r.score,
            context: store.getContextForFile(r.filepath),
            docid: r.docid,
            ...(r.modifiedAt ? { modifiedAt: r.modifiedAt } : {}),
            bestChunk: r.body?.slice(r.chunkPos ?? 0, (r.chunkPos ?? 0) + (r.chunkLen ?? 0)) ?? "",
            chunkPos: r.chunkPos ?? 0,
            chunkLen: r.chunkLen ?? 0,
            ref: r.ref,
          });
        }
      }
    }
  } finally {
    sharedScope?.release();
  }

  return Array.from(allResults.values())
    .sort((a, b) => b.score - a.score)
    .filter(r => r.score >= minScore)
    .slice(0, limit);
}

// =============================================================================
// Structured search — pre-expanded queries from LLM
// =============================================================================

/**
 * A single sub-search in a structured search request.
 * Matches the format used in QMD training data.
 */
export interface StructuredSearchOptions extends Omit<HybridQueryOptions, "collection"> {
  collections?: string[];
}

/** Explicit typed retrieval variants, scored by the same decision-model query policy. */
export async function structuredSearch(
  store: Store, searches: ExpandedQuery[], options?: StructuredSearchOptions,
): Promise<HybridQueryResult[]> {
  if (searches.length === 0) return [];
  if (searches.length > 10) throw new Error("query supports at most 10 typed searches");
  // Validate queries before executing
  for (const search of searches) {
    if (!["lex", "vec", "hyde"].includes(search.type)) throw new Error("Unknown query search type");
    const location = search.line ? `Line ${search.line}` : 'Structured search';
    if (/[\r\n]/.test(search.query)) {
      throw new Error(`${location} (${search.type}): queries must be single-line. Remove newline characters.`);
    }
    if (search.type === 'lex') {
      const error = validateLexQuery(search.query);
      if (error) {
        throw new Error(`${location} (lex): ${error}`);
      }
    } else if (search.type === 'vec' || search.type === 'hyde') {
      const error = validateSemanticQuery(search.query);
      if (error) {
        throw new Error(`${location} (${search.type}): ${error}`);
      }
    }
  }

  return decisionQuery(store, searches.map(s => s.type + ": " + s.query).join("\n"),
    { ...options, collection: options?.collections },
    searches.map(s => ({ ...s, ...(s.type === "lex" ? { expression: buildFTS5Query(s.query) } : {}) })));
}
