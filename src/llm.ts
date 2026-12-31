/**
 * llm.ts - LLM abstraction layer for QMD using node-llama-cpp
 *
 * Provides embeddings, text generation, and reranking using local GGUF models.
 */

import type {
  Llama,
  LlamaModel,
  LlamaEmbeddingContext,
  Token as LlamaToken,
} from "node-llama-cpp";
import { EmbedError, QmdError, isEmbedError } from "./errors.js";
import {
  DEFAULT_EMBED_CONTEXT_SIZE,
  DEFAULT_EXPAND_CONTEXT_SIZE,
  DEFAULT_RERANK_CONTEXT_SIZE,
  isLlmDisabled,
  resolveSetting,
} from "./settings.js";
import { EmbeddingContextPool, runWorkStealingQueue } from "./embedding/pool.js";

type StdoutChunk = string | Uint8Array;
type WriteCallback = (err?: Error | null) => void;

type NodeLlamaCppModule = {
  getLlama: (options: Record<string, unknown>) => Promise<Llama>;
  getLlamaGpuTypes?: (include?: "supported" | "allValid") => Promise<LlamaGpuMode[]>;
  resolveModelFile: (
    model: string,
    optionsOrDirectory?: string | { directory?: string; cli?: boolean },
  ) => Promise<string>;
  LlamaChatSession: new (options: { contextSequence: unknown }) => {
    prompt: (prompt: string, options?: Record<string, unknown>) => Promise<string>;
  };
  LlamaLogLevel: { error: unknown };
};

let nodeLlamaCppImport: Promise<NodeLlamaCppModule> | null = null;

/**
 * Disable Metal residency sets before node-llama-cpp loads. The CLI launcher
 * already does this; library consumers enter through the dynamic import below.
 */
export function prepareNodeLlamaCppEnvironment(
  platform: NodeJS.Platform = process.platform,
  env: NodeJS.ProcessEnv = process.env,
): void {
  if (platform === "darwin" && env.QMD_METAL_KEEP_RESIDENCY !== "1") {
    env.GGML_METAL_NO_RESIDENCY ||= "1";
  }
}

async function loadNodeLlamaCpp(): Promise<NodeLlamaCppModule> {
  prepareNodeLlamaCppEnvironment();
  nodeLlamaCppImport ??= withNativeStdoutRedirectedToStderr(
    () => import("node-llama-cpp") as Promise<NodeLlamaCppModule>
  );
  return nodeLlamaCppImport;
}

export function setNodeLlamaCppModuleForTest(module: NodeLlamaCppModule | null): void {
  nodeLlamaCppImport = module ? Promise.resolve(module) : null;
  failedGpuInitModes.clear();
  noGpuAccelerationWarningShown = false;
  cpuForcedPrebuiltFallbackWarningShown = false;
  llamaDirWritableOverride = undefined;
}

type StdoutWrite = typeof process.stdout.write;
let nativeStdoutRedirectDepth = 0;
let originalStdoutWrite: StdoutWrite | null = null;

/**
 * Some node-llama-cpp native build/probe paths write library noise to stdout.
 * JSON APIs must reserve stdout for machine-readable payloads, so route that
 * noise to stderr while native llama initialization is in progress.
 */
export async function withNativeStdoutRedirectedToStderr<T>(fn: () => Promise<T>): Promise<T> {
  if (nativeStdoutRedirectDepth === 0) {
    originalStdoutWrite = process.stdout.write.bind(process.stdout) as StdoutWrite;
    process.stdout.write = ((chunk: StdoutChunk, encodingOrCallback?: BufferEncoding | WriteCallback, callback?: WriteCallback) => {
      if (typeof encodingOrCallback === "function") {
        return process.stderr.write(chunk, encodingOrCallback);
      }
      return process.stderr.write(chunk, encodingOrCallback, callback);
    }) as StdoutWrite;
  }
  nativeStdoutRedirectDepth++;
  try {
    return await fn();
  } finally {
    nativeStdoutRedirectDepth--;
    if (nativeStdoutRedirectDepth === 0 && originalStdoutWrite) {
      process.stdout.write = originalStdoutWrite;
      originalStdoutWrite = null;
    }
  }
}

import { homedir } from "os";
import { basename, dirname, isAbsolute, join, relative, resolve } from "path";
import {
  accessSync,
  closeSync,
  constants,
  existsSync,
  lstatSync,
  mkdirSync,
  mkdtempSync,
  openSync,
  readdirSync,
  readFileSync,
  readSync,
  realpathSync,
  renameSync,
  rmSync,
  statSync,
  unlinkSync,
  writeFileSync,
} from "fs";
import { createRequire } from "node:module";

// =============================================================================
// Embedding Formatting Functions
// =============================================================================

/**
 * Detect if a model URI uses the Qwen3-Embedding format.
 * Qwen3-Embedding uses a different prompting style than nomic/embeddinggemma.
 */
export function isQwen3EmbeddingModel(modelUri: string): boolean {
  return /qwen.*embed/i.test(modelUri) || /embed.*qwen/i.test(modelUri);
}

/**
 * Format a query for embedding.
 * Uses nomic-style task prefix format for embeddinggemma (default).
 * Uses Qwen3-Embedding instruct format when a Qwen embedding model is active.
 */
export function formatQueryForEmbedding(query: string, modelUri?: string): string {
  const uri = modelUri ?? resolveEmbedModel();
  if (isQwen3EmbeddingModel(uri)) {
    return `Instruct: Retrieve relevant documents for the given query\nQuery: ${query}`;
  }
  return `task: search result | query: ${query}`;
}

/**
 * Format a document for embedding.
 * Uses nomic-style format with title and text fields (default).
 * Qwen3-Embedding encodes documents as raw text without special prefixes.
 */
export function formatDocForEmbedding(text: string, title?: string, modelUri?: string): string {
  const uri = modelUri ?? resolveEmbedModel();
  if (isQwen3EmbeddingModel(uri)) {
    // Qwen3-Embedding: documents are raw text, no task prefix
    return title ? `${title}\n${text}` : text;
  }
  return `title: ${title || "none"} | text: ${text}`;
}

// =============================================================================
// Build Writability Check
// =============================================================================

const llamaCppRequire = createRequire(import.meta.url);

/** Test override for canWriteLlamaDir(); `undefined` uses the real probe. */
let llamaDirWritableOverride: boolean | undefined;

export function setLlamaDirWritableForTest(writable: boolean | undefined): void {
  llamaDirWritableOverride = writable;
}

/** Whether node-llama-cpp can write to its llama/ directory (false on NixOS). */
export function canWriteLlamaDir(pkgDir?: string): boolean {
  if (llamaDirWritableOverride !== undefined) return llamaDirWritableOverride;
  try {
    const dir = pkgDir ?? dirname(llamaCppRequire.resolve("node-llama-cpp/package.json"));
    accessSync(join(dir, "llama"), constants.W_OK);
    return true;
  } catch {
    return false;
  }
}

// =============================================================================
// Types
// =============================================================================

/**
 * Token with log probability
 */
export type TokenLogProb = {
  token: string;
  logprob: number;
};

/**
 * Embedding result
 */
export type EmbeddingResult = {
  embedding: number[];
  model: string;
};

/**
 * Identity and effective input token limit of the loaded embedding model (P2 / F11).
 */
export type EmbedModelIdentity = {
  modelId: string;
  maxInputTokens: number;
};

/**
 * Per-item outcome returned by `embedBatchDetailed` (Fable #2).
 */
export type EmbedBatchItemResult =
  | { ok: true; result: EmbeddingResult }
  | { ok: false; error: EmbedError };

/**
 * Generation result with optional logprobs
 */
export type GenerateResult = {
  text: string;
  model: string;
  logprobs?: TokenLogProb[];
  done: boolean;
};

/**
 * Rerank result for a single document
 */
export type RerankDocumentResult = {
  file: string;
  score: number;
  index: number;
};

/**
 * Batch rerank result
 */
export type RerankResult = {
  results: RerankDocumentResult[];
  model: string;
};

/**
 * Model info
 */
export type ModelInfo = {
  name: string;
  exists: boolean;
  path?: string;
};

/**
 * Options for embedding
 */
export type EmbedOptions = {
  model?: string;
  isQuery?: boolean;
  title?: string;
  signal?: AbortSignal;
};

/**
 * Options for text generation
 */
export type GenerateOptions = {
  model?: string;
  maxTokens?: number;
  temperature?: number;
};

/**
 * Options for reranking
 */
export type RerankOptions = {
  model?: string;
};

/**
 * Options for LLM sessions
 */
export type LLMSessionOptions = {
  /** Max session duration in ms (default: 10 minutes) */
  maxDuration?: number;
  /** External abort signal */
  signal?: AbortSignal;
  /** Debug name for logging */
  name?: string;
};

/**
 * Session interface for scoped LLM access with lifecycle guarantees
 */
export interface ILLMSession {
  /** @deprecated Use `embedStrict()` so embedding failures throw typed `EmbedError` instead of returning `null`. */
  embed(text: string, options?: EmbedOptions): Promise<EmbeddingResult | null>;
  embedStrict(text: string, options?: EmbedOptions): Promise<EmbeddingResult>;
  embedBatch(texts: string[], options?: EmbedOptions): Promise<(EmbeddingResult | null)[]>;
  embedBatchDetailed(texts: string[], options?: EmbedOptions): Promise<EmbedBatchItemResult[]>;
  getEmbedModelIdentity(): Promise<EmbedModelIdentity>;
  expandQuery(query: string, options?: { context?: string; includeLexical?: boolean }): Promise<Queryable[]>;
  rerank(query: string, documents: RerankDocument[], options?: RerankOptions): Promise<RerankResult>;
  /** Whether this session is still valid (not released or aborted) */
  readonly isValid: boolean;
  /** Abort signal for this session (aborts on release or maxDuration) */
  readonly signal: AbortSignal;
}

/**
 * Supported query types for different search backends
 */
export type QueryType = 'lex' | 'vec' | 'hyde';

/**
 * A single query and its target backend type
 */
export type Queryable = {
  type: QueryType;
  text: string;
};

/**
 * Document to rerank
 */
export type RerankDocument = {
  file: string;
  text: string;
  title?: string;
};

// =============================================================================
// Model Configuration
// =============================================================================

// HuggingFace model URIs for node-llama-cpp
// Format: hf:<user>/<repo>/<file>
// Override via QMD_EMBED_MODEL env var (e.g. hf:Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-Q8_0.gguf)
const DEFAULT_EMBED_MODEL = "hf:bek91/embeddinggemma-2-wsp-GGUF/embeddinggemma-2-wsp-Q8_0.gguf";
const DEFAULT_RERANK_MODEL = "hf:ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/qwen3-reranker-0.6b-q8_0.gguf";
// const DEFAULT_GENERATE_MODEL = "hf:ggml-org/Qwen3-0.6B-GGUF/Qwen3-0.6B-Q8_0.gguf";
const DEFAULT_GENERATE_MODEL = "hf:tobil/qmd-query-expansion-1.7B-gguf/qmd-query-expansion-1.7B-q4_k_m.gguf";

// Alternative generation models for query expansion:
// LiquidAI LFM2 - hybrid architecture optimized for edge/on-device inference
// Use these as base for fine-tuning with configs/sft_lfm2.yaml
export const LFM2_GENERATE_MODEL = "hf:LiquidAI/LFM2-1.2B-GGUF/LFM2-1.2B-Q4_K_M.gguf";
export const LFM2_INSTRUCT_MODEL = "hf:LiquidAI/LFM2.5-1.2B-Instruct-GGUF/LFM2.5-1.2B-Instruct-Q4_K_M.gguf";

export const DEFAULT_EMBED_MODEL_URI = DEFAULT_EMBED_MODEL;
export const DEFAULT_RERANK_MODEL_URI = DEFAULT_RERANK_MODEL;
export const DEFAULT_GENERATE_MODEL_URI = DEFAULT_GENERATE_MODEL;

function resolveEmbedContextSize(): number {
  return resolveSetting("embed.contextSize") ?? DEFAULT_EMBED_CONTEXT_SIZE;
}

export const EMBED_CONTEXT_SIZE = resolveEmbedContextSize();

export type ModelResolutionConfig = {
  embed?: string;
  generate?: string;
  rerank?: string;
};

export function resolveEmbedModel(config?: ModelResolutionConfig): string {
  const configured = config?.embed?.trim() ? config.embed : undefined;
  return resolveSetting("embed.model", { call: configured }) ?? DEFAULT_EMBED_MODEL;
}

export function resolveGenerateModel(config?: ModelResolutionConfig): string {
  const configured = config?.generate?.trim() ? config.generate : undefined;
  return resolveSetting("generate.model", { call: configured }) ?? DEFAULT_GENERATE_MODEL;
}

export function resolveRerankModel(config?: ModelResolutionConfig): string {
  const configured = config?.rerank?.trim() ? config.rerank : undefined;
  return resolveSetting("rerank.model", { call: configured }) ?? DEFAULT_RERANK_MODEL;
}

export function resolveModels(config?: ModelResolutionConfig): Required<ModelResolutionConfig> {
  return {
    embed: resolveEmbedModel(config),
    generate: resolveGenerateModel(config),
    rerank: resolveRerankModel(config),
  };
}

// Local model cache directory
const MODEL_CACHE_DIR = process.env.XDG_CACHE_HOME
  ? join(process.env.XDG_CACHE_HOME, "qmd", "models")
  : join(homedir(), ".cache", "qmd", "models");
export const DEFAULT_MODEL_CACHE_DIR = MODEL_CACHE_DIR;

export type PullResult = {
  model: string;
  path: string;
  sizeBytes: number;
  refreshed: boolean;
};

type HfRef = {
  repo: string;
  file: string;
  branch: string;
};

function parseHfUri(model: string): HfRef | null {
  if (!model.startsWith("hf:")) return null;
  const without = model.slice(3);
  const hashIndex = without.indexOf("#");
  const pathPart = hashIndex >= 0 ? without.slice(0, hashIndex) : without;
  const branch = hashIndex >= 0 && without.slice(hashIndex + 1) ? without.slice(hashIndex + 1) : "main";
  const parts = pathPart.split("/");
  if (parts.length < 3) return null;
  const repo = parts.slice(0, 2).join("/");
  const file = parts.slice(2).join("/");
  if (!file) return null;
  return { repo, file, branch };
}

const REMOTE_ETAG_TIMEOUT_MS = 10_000;

export function resolveHfEndpoint(env: Record<string, string | undefined> = process.env): string {
  const raw = (env.MODEL_ENDPOINT ?? env.HF_ENDPOINT ?? "").trim();
  if (!raw) return "https://huggingface.co";
  try {
    const parsed = new URL(raw);
    if (parsed.protocol === "https:" || parsed.protocol === "http:") {
      return parsed.toString().replace(/\/+$/, "");
    }
  } catch {
    // Fall back to canonical Hugging Face origin on malformed env value.
  }
  return "https://huggingface.co";
}

async function getRemoteEtag(ref: HfRef): Promise<string | null> {
  const baseUrl = resolveHfEndpoint();
  const url = `${baseUrl}/${ref.repo}/resolve/${encodeURIComponent(ref.branch)}/${ref.file}`;
  try {
    const resp = await fetch(url, {
      method: "HEAD",
      signal: AbortSignal.timeout(REMOTE_ETAG_TIMEOUT_MS),
    });
    if (!resp.ok) return null;
    const etag = resp.headers.get("etag")?.trim();
    return etag || null;
  } catch {
    return null;
  }
}

const GGUF_MAGIC = [0x47, 0x47, 0x55, 0x46] as const;

export type GgufFileInspection = {
  exists: boolean;
  valid: boolean;
  kind: "missing" | "gguf" | "html" | "invalid" | "unreadable";
  sizeBytes?: number;
  magic?: string;
  details: string;
};

function formatModelFileSize(sizeBytes: number): string {
  return `${(sizeBytes / 1024).toFixed(0)} KB`;
}

function printableMagic(header: Uint8Array): string {
  const text = new TextDecoder().decode(header);
  const hex = Array.from(header, (byte) => byte.toString(16).padStart(2, "0")).join("");
  return /^[\x20-\x7e]{1,4}$/.test(text) ? text : `0x${hex}`;
}

function realOrResolvePath(targetPath: string): string {
  try {
    return realpathSync(targetPath);
  } catch {
    return resolve(targetPath);
  }
}

function isPathInsideDirectory(filePath: string, dirPath: string): boolean {
  const realDir = realOrResolvePath(dirPath);
  const realFile = realOrResolvePath(filePath);
  const rel = relative(realDir, realFile);
  if (rel === "" || isAbsolute(rel)) return false;
  return !rel.split(/[/\\]/).includes("..");
}

/**
 * Inspect a potential GGUF model file without mutating it.
 * Used by doctor for early diagnostics and by runtime validation before load.
 * Distinguishes transient read/permission I/O failures ("unreadable") from
 * positively read corrupt/HTML files ("invalid" / "html").
 */
export function inspectGgufFile(filePath: string): GgufFileInspection {
  let sizeBytes: number | undefined;
  try {
    const stats = statSync(filePath);
    if (!stats.isFile()) {
      return {
        exists: true,
        valid: false,
        kind: "unreadable",
        details: "model path is not a regular file",
      };
    }

    sizeBytes = stats.size;
    const fd = openSync(filePath, "r");
    const sniff = new Uint8Array(512);
    let bytesRead = 0;
    try {
      bytesRead = readSync(fd, sniff, 0, 512, 0);
    } finally {
      closeSync(fd);
    }

    const readSlice = sniff.subarray(0, bytesRead);
    const header = readSlice.subarray(0, Math.min(4, bytesRead));
    if (bytesRead >= 4 && GGUF_MAGIC.every((byte, index) => header[index] === byte)) {
      return {
        exists: true,
        valid: true,
        kind: "gguf",
        sizeBytes,
        magic: "GGUF",
        details: `valid GGUF (${formatModelFileSize(sizeBytes)})`,
      };
    }

    const magic = bytesRead > 0 ? printableMagic(header) : "empty";
    const text = new TextDecoder().decode(readSlice).toLowerCase();
    const isHtml = text.includes("<!doctype") || text.includes("<html");
    if (isHtml) {
      return {
        exists: true,
        valid: false,
        kind: "html",
        sizeBytes,
        magic,
        details: `HTML page, not a GGUF model (${formatModelFileSize(sizeBytes)}); likely proxy/firewall/captive portal response`,
      };
    }

    return {
      exists: true,
      valid: false,
      kind: "invalid",
      sizeBytes,
      magic,
      details: `not valid GGUF (expected magic "GGUF", got "${magic}", ${formatModelFileSize(sizeBytes)})`,
    };
  } catch (error) {
    const code = (error as NodeJS.ErrnoException | undefined)?.code;
    if (code === "ENOENT") {
      return { exists: false, valid: false, kind: "missing", details: "file does not exist" };
    }
    return {
      exists: true,
      valid: false,
      kind: "unreadable",
      sizeBytes,
      details: `cannot read model file: ${error instanceof Error ? error.message : String(error)}`,
    };
  }
}

/**
 * Validate that a file is actually a GGUF model, not an HTML error page
 * from a proxy, firewall, or failed download.
 * Never deletes unreadable files or files outside QMD's managed model cache.
 * Throws a descriptive error if the file is not valid GGUF.
 */
function validateGgufFile(filePath: string, modelUri: string, cacheDir: string = MODEL_CACHE_DIR): void {
  const inspection = inspectGgufFile(filePath);
  if (!inspection.exists || inspection.valid) return; // let downstream handle missing files

  if (inspection.kind === "unreadable") {
    throw new Error(
      `Model file could not be read (${inspection.details}).\n` +
      `Model: ${modelUri}\n` +
      `Path:  ${filePath}\n\n` +
      `The file was not modified. Check file permissions or disk health and try again.`
    );
  }

  // Only remove positively invalid files ("html" / "invalid") that reside inside
  // QMD's managed cache directory; never unlink user-managed local model files.
  let removed = false;
  if (
    (inspection.kind === "html" || inspection.kind === "invalid") &&
    isPathInsideDirectory(filePath, cacheDir)
  ) {
    try {
      unlinkSync(filePath);
      removed = true;
    } catch { /* best effort */ }
  }

  if (inspection.kind === "html") {
    throw new Error(
      `Downloaded model file is an HTML page, not a GGUF model (${formatModelFileSize(inspection.sizeBytes ?? 0)}).\n` +
      `Something is intercepting the download from huggingface.co (a proxy, firewall, or captive portal).\n\n` +
      `Model: ${modelUri}\n` +
      `Path:  ${filePath}\n\n` +
      `To fix this, either:\n` +
      `  1. Try a HuggingFace mirror:  HF_ENDPOINT=https://hf-mirror.com qmd embed\n` +
      `  2. Download the model manually and set the env var, e.g.:\n` +
      `       QMD_EMBED_MODEL=/path/to/model.gguf qmd embed\n\n` +
      `Note: 'qmd search' works without any model downloads.`
    );
  }

  throw new Error(
    `Model file is not valid GGUF (expected magic "GGUF", got "${inspection.magic ?? "unknown"}", file is ${formatModelFileSize(inspection.sizeBytes ?? 0)}).\n` +
    `Model: ${modelUri}\n` +
    `Path:  ${filePath}\n\n` +
    (removed
      ? `The file has been removed. Run the command again to re-download.`
      : `The file was left untouched because it is outside the QMD model cache.`)
  );
}


/**
 * node-llama-cpp prints a multi-line download progress bar when the second
 * argument is a directory string (`cli` defaults to true). Agent transcripts
 * capture that as thousands of tokens. Always pass an options object so the
 * bar is off unless the caller opts in (#776).
 */
function resolveModelFileArgs(cacheDir: string, cli = false): { directory: string; cli: boolean } {
  return { directory: cacheDir, cli };
}

function modelFilenameForCache(model: string, hfRef: HfRef | null): string | undefined {
  if (hfRef) {
    return hfRef.file.split("/").pop();
  }
  if (/^https?:\/\//i.test(model)) {
    try {
      const name = new URL(model).pathname.split("/").pop();
      if (name) return decodeURIComponent(name);
    } catch {
      // Fall through to path basename
    }
  }
  return basename(model) || undefined;
}

const DEFAULT_HF_BRANCH = "main";
const SPLIT_GGUF_PART_REGEX = /-\d{5}-of-\d{5}\.gguf$/;

function sanitizeCacheSegment(segment: string): string {
  // Matches node-llama-cpp's filenamify default "!" replacement for path-unsafe characters.
  return segment.replace(/[<>:"/\\|?*]+/g, "!");
}

function stripGgufExtensionAndSplitSuffix(filename: string): string {
  const splitMatch = filename.match(SPLIT_GGUF_PART_REGEX);
  if (splitMatch) {
    return filename.slice(0, filename.length - splitMatch[0].length);
  }
  return filename.slice(0, -".gguf".length);
}

function doesFilenameMatchExactModelName(filename: string, modelName: string): boolean {
  if (!modelName.toLowerCase().endsWith("-gguf") || !filename.toLowerCase().endsWith(".gguf")) {
    return false;
  }
  const modelPrefix = modelName.slice(0, -"-gguf".length).toLowerCase();
  const baseName = filename.slice(0, -".gguf".length).toLowerCase();
  if (baseName.startsWith(modelPrefix)) return true;
  if (SPLIT_GGUF_PART_REGEX.test(filename)) {
    return stripGgufExtensionAndSplitSuffix(filename).toLowerCase().startsWith(modelPrefix);
  }
  return false;
}

function doesFilenameMatchExactFolderName(filename: string, folderName: string): boolean {
  if (!filename.toLowerCase().endsWith(".gguf")) return false;
  const folderLower = folderName.toLowerCase();
  if (filename.slice(0, -".gguf".length).toLowerCase() === folderLower) return true;
  if (SPLIT_GGUF_PART_REGEX.test(filename)) {
    return stripGgufExtensionAndSplitSuffix(filename).toLowerCase() === folderLower;
  }
  return false;
}

/**
 * Compute the exact cache filename that node-llama-cpp writes for a HuggingFace
 * URI (`hf:<user>/<repo>/<path/to/file.gguf>[#<branch>]`), matching
 * `node-llama-cpp`'s `buildHuggingFaceFilePrefix` + `filename` convention.
 */
function buildExpectedHfCacheFilename(hfRef: HfRef): string | null {
  const [user, repoName] = hfRef.repo.split("/");
  const fileParts = hfRef.file.split("/").filter(Boolean);
  const rawFilename = fileParts.at(-1);
  if (!user || !repoName || !rawFilename) return null;

  const filename = sanitizeCacheSegment(rawFilename);
  let pathParts = fileParts.slice(0, -1);
  const parts = ["hf", sanitizeCacheSegment(user)];
  if (!doesFilenameMatchExactModelName(filename, repoName) || hfRef.branch !== DEFAULT_HF_BRANCH) {
    parts.push(sanitizeCacheSegment(repoName));
  }
  if (hfRef.branch !== DEFAULT_HF_BRANCH) {
    parts.push(sanitizeCacheSegment(hfRef.branch));
  }
  if (pathParts.length > 0) {
    if (doesFilenameMatchExactFolderName(filename, pathParts.at(-1)!)) {
      pathParts = pathParts.slice(0, -1);
    }
    if (pathParts.length > 0) {
      parts.push(sanitizeCacheSegment(pathParts.join("__")));
    }
  }
  return `${parts.join("_")}_${filename}`;
}

/**
 * Strictly match cached GGUF artifacts belonging to a specific model URI.
 * For HuggingFace URIs, matches only the exact `node-llama-cpp` cache filename
 * for the requested repo, revision (`#branch`), and subpath — avoiding cross-branch
 * matches, arbitrary intervening path segments, `.etag` sidecars, or temp/backup files.
 */
function matchesCachedModelFile(entryName: string, filename: string, hfRef: HfRef | null): boolean {
  if (!filename || entryName.startsWith(".")) return false;
  if (!hfRef) return entryName === filename;
  const expected = buildExpectedHfCacheFilename(hfRef);
  return expected !== null && entryName === expected;
}

/**
 * Atomically promote one or more validated staged files into `cacheDir`.
 * Existing regular target files are moved to temporary backup paths first; if
 * any rename fails (e.g., partial multi-shard failure), every promoted file is
 * removed and every backup is restored so the prior working model stays intact.
 */
function promoteStagedFiles(filesToPromote: string[], cacheDir: string): Set<string> {
  const backupTag = `.qmd-bak-${process.pid}-${Date.now()}`;
  const backups: Array<{ targetPath: string; backupPath: string }> = [];
  const promoted: Array<{ stagedFile: string; targetPath: string }> = [];

  try {
    for (const stagedFile of filesToPromote) {
      const targetPath = join(cacheDir, basename(stagedFile));
      if (!existsSync(targetPath)) continue;
      let isFileOrLink = false;
      try {
        const stats = lstatSync(targetPath);
        isFileOrLink = stats.isFile() || stats.isSymbolicLink();
      } catch {
        isFileOrLink = false;
      }
      if (isFileOrLink) {
        const backupPath = `${targetPath}${backupTag}`;
        renameSync(targetPath, backupPath);
        backups.push({ targetPath, backupPath });
      }
    }

    for (const stagedFile of filesToPromote) {
      const targetPath = join(cacheDir, basename(stagedFile));
      renameSync(stagedFile, targetPath);
      promoted.push({ stagedFile, targetPath });
    }
  } catch (error) {
    for (let i = promoted.length - 1; i >= 0; i--) {
      const entry = promoted[i]!;
      try {
        if (existsSync(entry.targetPath)) {
          try {
            renameSync(entry.targetPath, entry.stagedFile);
          } catch {
            unlinkSync(entry.targetPath);
          }
        }
      } catch { /* best effort */ }
    }
    for (let i = backups.length - 1; i >= 0; i--) {
      const entry = backups[i]!;
      try {
        if (existsSync(entry.backupPath)) {
          renameSync(entry.backupPath, entry.targetPath);
        }
      } catch { /* best effort */ }
    }
    throw error;
  }

  for (const entry of backups) {
    if (existsSync(entry.backupPath)) {
      try {
        unlinkSync(entry.backupPath);
      } catch { /* best effort */ }
    }
  }

  return new Set(promoted.map((entry) => entry.targetPath));
}

export async function pullModels(
  models: string[],
  options: { refresh?: boolean; cacheDir?: string; cli?: boolean } = {}
): Promise<PullResult[]> {
  const cacheDir = options.cacheDir || MODEL_CACHE_DIR;
  if (!existsSync(cacheDir)) {
    mkdirSync(cacheDir, { recursive: true });
  }

  const results: PullResult[] = [];
  for (const model of models) {
    const hfRef = parseHfUri(model);
    const isRemoteUrl = /^https?:\/\//i.test(model);
    const isRemote = hfRef !== null || isRemoteUrl;
    const filename = modelFilenameForCache(model, hfRef);

    // Local model paths are never deleted or staged-downloaded; just resolve and validate.
    if (!isRemote) {
      const { resolveModelFile } = await loadNodeLlamaCpp();
      const path = await resolveModelFile(model, resolveModelFileArgs(cacheDir, options.cli === true));
      validateGgufFile(path, model, cacheDir);
      const sizeBytes = existsSync(path) ? statSync(path).size : 0;
      results.push({ model, path, sizeBytes, refreshed: false });
      continue;
    }

    const entries = readdirSync(cacheDir, { withFileTypes: true });
    const matchedCached = filename
      ? entries
          .filter((entry) => entry.isFile() && matchesCachedModelFile(entry.name, filename, hfRef))
          .map((entry) => join(cacheDir, entry.name))
      : [];

    const validCached: string[] = [];
    const unreadableCached: string[] = [];
    const corruptCached: string[] = [];
    for (const candidate of matchedCached) {
      const inspection = inspectGgufFile(candidate);
      if (inspection.valid) validCached.push(candidate);
      else if (inspection.kind === "unreadable") unreadableCached.push(candidate);
      else if (inspection.kind === "html" || inspection.kind === "invalid") corruptCached.push(candidate);
    }

    if (validCached.length === 0 && unreadableCached.length > 0) {
      validateGgufFile(unreadableCached[0]!, model, cacheDir);
    }

    const expectedHfCacheName = hfRef ? buildExpectedHfCacheFilename(hfRef) : null;
    const etagPath = hfRef && filename
      ? join(
          cacheDir,
          hfRef.branch === DEFAULT_HF_BRANCH && !hfRef.file.includes("/")
            ? `${filename}.etag`
            : `${expectedHfCacheName ?? filename}.etag`,
        )
      : null;
    const remoteEtag = hfRef ? await getRemoteEtag(hfRef) : null;
    const localEtag = etagPath && existsSync(etagPath)
      ? readFileSync(etagPath, "utf-8").trim()
      : null;

    if (validCached.length > 0 && !options.refresh) {
      // When remote ETag is unavailable (offline, 429, 5xx, missing header),
      // treat freshness as unknown and preserve the valid cached model.
      const keepExisting = !hfRef || remoteEtag === null || remoteEtag === localEtag;
      if (keepExisting) {
        const existingPath = validCached[0]!;
        results.push({
          model,
          path: existingPath,
          sizeBytes: statSync(existingPath).size,
          refreshed: false,
        });
        continue;
      }
    }

    // Download into a temporary staging directory inside cacheDir, validate the
    // downloaded GGUF file(s), and only then atomically rename into cacheDir so
    // any existing working model stays intact on network or validation failure.
    const stagingDir = mkdtempSync(join(cacheDir, ".qmd-pull-"));
    try {
      const { resolveModelFile } = await loadNodeLlamaCpp();
      const stagedPath = await resolveModelFile(model, resolveModelFileArgs(stagingDir, options.cli === true));

      let finalPath = stagedPath;
      if (isPathInsideDirectory(stagedPath, stagingDir)) {
        const stagedEntries = readdirSync(stagingDir, { withFileTypes: true })
          .filter((entry) => {
            if (!entry.isFile()) return false;
            const fullPath = join(stagingDir, entry.name);
            return fullPath === stagedPath || entry.name.endsWith(".gguf");
          })
          .map((entry) => join(stagingDir, entry.name))
          .sort();
        const filesToPromote = stagedEntries.length > 0 ? stagedEntries : [stagedPath];

        for (const stagedFile of filesToPromote) {
          const inspection = inspectGgufFile(stagedFile);
          if (!inspection.exists) {
            throw new Error(`Model download did not produce a file at ${stagedFile} for ${model}`);
          }
          validateGgufFile(stagedFile, model, stagingDir);
        }

        const promotedPaths = promoteStagedFiles(filesToPromote, cacheDir);
        finalPath = join(cacheDir, basename(stagedPath));

        // Remove stale or corrupt cached variants only after replacement succeeds.
        for (const oldPath of [...validCached, ...corruptCached]) {
          if (promotedPaths.has(oldPath)) continue;
          if (existsSync(oldPath) && isPathInsideDirectory(oldPath, cacheDir)) {
            try {
              unlinkSync(oldPath);
            } catch { /* best effort */ }
          }
        }
      } else {
        validateGgufFile(stagedPath, model, cacheDir);
      }

      if (etagPath) {
        if (remoteEtag) {
          writeFileSync(etagPath, remoteEtag + "\n", "utf-8");
        } else if (options.refresh && existsSync(etagPath)) {
          try {
            unlinkSync(etagPath);
          } catch { /* best effort */ }
        }
      }

      const sizeBytes = existsSync(finalPath) ? statSync(finalPath).size : 0;
      results.push({
        model,
        path: finalPath,
        sizeBytes,
        refreshed: validCached.length > 0,
      });
    } finally {
      rmSync(stagingDir, { recursive: true, force: true });
    }
  }
  return results;
}

// =============================================================================
// LLM Interface
// =============================================================================

/**
 * Abstract LLM interface - implement this for different backends
 */
export interface LLM {
  /**
   * Get embeddings for text (returns null on runtime failure for backward compatibility).
   * @deprecated Use `embedStrict()` (or `store.embedQuery()`) so embedding failures are not flattened to `null`.
   */
  embed(text: string, options?: EmbedOptions): Promise<EmbeddingResult | null>;

  /**
   * Get embeddings for text, throwing typed EmbedError on failure.
   */
  embedStrict?(text: string, options?: EmbedOptions): Promise<EmbeddingResult>;

  /**
   * Batch embed multiple texts with per-item typed error outcomes.
   */
  embedBatchDetailed?(texts: string[], options?: EmbedOptions): Promise<EmbedBatchItemResult[]>;

  /**
   * Return the loaded embedding model identity and effective input token limit.
   */
  getEmbedModelIdentity?(): Promise<EmbedModelIdentity>;

  /**
   * Generate text completion
   */
  generate(prompt: string, options?: GenerateOptions): Promise<GenerateResult | null>;

  /**
   * Check if a model exists/is available
   */
  modelExists(model: string): Promise<ModelInfo>;

  /**
   * Expand a search query into multiple variations for different backends.
   * Returns a list of Queryable objects.
   */
  expandQuery(query: string, options?: { context?: string, includeLexical?: boolean }): Promise<Queryable[]>;

  /**
   * Rerank documents by relevance to a query
   * Returns list of documents with relevance scores (higher = more relevant)
   */
  rerank(query: string, documents: RerankDocument[], options?: RerankOptions): Promise<RerankResult>;

  /**
   * Dispose of resources
   */
  dispose(): Promise<void>;
}

// =============================================================================
// node-llama-cpp Implementation
// =============================================================================

export type LlamaCppConfig = {
  embedModel?: string;
  generateModel?: string;
  rerankModel?: string;
  modelCacheDir?: string;
  /**
   * Context size used for query expansion generation contexts.
   * Default: 2048. Can also be set via QMD_EXPAND_CONTEXT_SIZE.
   */
  expandContextSize?: number;
  /**
   * Inactivity timeout in ms before unloading contexts (default: 2 minutes, 0 to disable).
   *
   * Per node-llama-cpp lifecycle guidance, we prefer keeping models loaded and only disposing
   * contexts when idle, since contexts (and their sequences) are the heavy per-session objects.
   * @see https://node-llama-cpp.withcat.ai/guide/objects-lifecycle
   */
  inactivityTimeoutMs?: number;
  /**
   * Whether to dispose models on inactivity (default: false).
   *
   * Keeping models loaded avoids repeated VRAM thrash; set to true only if you need aggressive
   * memory reclaim.
   */
  disposeModelsOnInactivity?: boolean;
  /**
   * Positive number of embedding contexts to retain after a batch completes.
   * Undefined keeps the full automatically sized pool until idle unload.
   */
  idleEmbeddingContexts?: number;
  /**
   * Explicitly enable or disable local LLM operations for this instance.
   * Defaults to QMD_DISABLE_LLM / strict CI=true|1.
   */
  disabled?: boolean;
};

/**
 * LLM implementation using node-llama-cpp
 */
// Default inactivity timeout: 5 minutes (keep models warm during typical search sessions)
const DEFAULT_INACTIVITY_TIMEOUT_MS = 5 * 60 * 1000;

export type LlamaGpuMode = "auto" | "metal" | "vulkan" | "cuda" | false;

type ParallelismOptions = {
  gpu: string | false;
  platform?: NodeJS.Platform;
  computed: number;
  envValue?: string;
};

export function resolveParallelismOverride(envValue = process.env.QMD_EMBED_PARALLELISM): number | undefined {
  const normalized = envValue?.trim() ?? "";
  if (!normalized || normalized.toLowerCase() === "auto") return undefined;

  const parsed = Number(normalized);
  if (!Number.isInteger(parsed) || parsed < 1) {
    process.stderr.write(`QMD Warning: invalid QMD_EMBED_PARALLELISM="${envValue}", using automatic parallelism.\n`);
    return undefined;
  }

  return parsed;
}

export function resolveSafeParallelism(options: ParallelismOptions): number {
  const override = resolveParallelismOverride(options.envValue);
  if (override !== undefined) return override;

  // node-llama-cpp/llama.cpp CUDA on Windows is unstable with multiple
  // simultaneous contexts (ggml-cuda.cu:98 in #519). Vulkan and CPU do not
  // show the same failure mode, so only serialize Windows CUDA by default
  // unless QMD_EMBED_CUDA_PARALLEL explicitly opts in.
  if (
    (options.platform ?? process.platform) === "win32" &&
    options.gpu === "cuda" &&
    !resolveSetting("embed.cudaParallel")
  ) {
    return 1;
  }

  return Math.max(1, options.computed);
}

/** Measured nomic-embed / embeddinggemma-300M embedding-context cost at 2048 tokens. */
export const BASELINE_EMBED_CONTEXT_MB = 150;

/**
 * VRAM to leave free when sizing the embedding-context pool so `query` can
 * still create a rerank context afterwards. Matches the 1000 MB figure
 * `ensureRerankContexts` already uses as its per-context cost.
 */
export const EMBED_POOL_RERANK_RESERVE_MB = 1000;

/**
 * GPU embedding-context pool size from free VRAM.
 *
 * Uses `fraction` (default 25%) of (free − reserve), then clamps to `[1, cap]`.
 * The reserve keeps the pool from consuming the memory `query` needs next for the reranker (#799).
 */
export function computeGpuContextPoolSize(options: {
  freeMB: number;
  perContextMB: number;
  reserveMB?: number;
  cap?: number;
  fraction?: number;
}): number {
  const perContextMB = Math.max(1, options.perContextMB);
  const reserveMB = Math.max(0, options.reserveMB ?? 0);
  const cap = options.cap ?? 8;
  const fraction = options.fraction !== undefined && options.fraction > 0 && options.fraction <= 1
    ? options.fraction
    : 0.25;
  const usableMB = Math.max(0, options.freeMB - reserveMB);
  const maxByVram = Math.floor((usableMB * fraction) / perContextMB);
  return Math.max(1, Math.min(cap, maxByVram));
}

/**
 * Estimate one embedding context's VRAM from the GGUF weight-file size.
 *
 * Small models (nomic / embeddinggemma-class, ≲350 MB) stay at the measured
 * 150 MB baseline so default `qmd embed` throughput is unchanged. Larger
 * files — Qwen3-Embedding-0.6B-Q8 is ~640 MB — were measured at ~1190 MB per
 * 2048-token context, about 1.85× the weight file, because the KV cache
 * dominates (#799).
 */
export function estimateEmbedContextMB(options: {
  modelBytes: number;
  contextSize?: number;
}): number {
  const contextSize = options.contextSize && options.contextSize > 0 ? options.contextSize : 2048;
  const modelMB = options.modelBytes / (1024 * 1024);
  const ctxScale = contextSize / 2048;
  if (!(modelMB > 0) || !Number.isFinite(modelMB)) {
    return Math.max(1, Math.round(BASELINE_EMBED_CONTEXT_MB * ctxScale));
  }
  const SMALL_MODEL_MB = 350;
  if (modelMB <= SMALL_MODEL_MB) {
    return Math.max(1, Math.round(BASELINE_EMBED_CONTEXT_MB * ctxScale));
  }
  return Math.max(1, Math.round(modelMB * 1.85 * ctxScale));
}

export function resolveLlamaGpuMode(
  envValue = process.env.QMD_LLAMA_GPU,
  forceCpuValue = process.env.QMD_FORCE_CPU
): LlamaGpuMode {
  const forceCpu = forceCpuValue?.trim().toLowerCase() ?? "";
  if (forceCpu && !["false", "off", "none", "disable", "disabled", "0"].includes(forceCpu)) {
    return false;
  }

  const normalized = envValue?.trim().toLowerCase() ?? "";
  if (!normalized) return "auto";
  if (["false", "off", "none", "disable", "disabled", "0"].includes(normalized)) return false;
  if (normalized === "metal" || normalized === "vulkan" || normalized === "cuda") return normalized;

  process.stderr.write(`QMD Warning: invalid QMD_LLAMA_GPU="${envValue}", using auto GPU selection.\n`);
  return "auto";
}


/** node-llama-cpp 3.20 made LlamaContextSequence.dispose() async (llama.cpp b10361).
 * Context.onDispose fires sequence.dispose() without awaiting, so dispose the
 * sequence first and wait, then dispose the parent context.
 */
async function disposeSequenceThenContext(
  sequence: { dispose: () => void | Promise<void> } | undefined,
  context: { dispose: () => Promise<void> },
): Promise<void> {
  if (sequence) await sequence.dispose();
  await context.dispose();
}

async function disposeWithTimeout(resourceName: string, dispose: () => Promise<void>, timeoutMs = 1000): Promise<void> {
  const timeoutPromise = new Promise<"timeout">((resolve) => {
    setTimeout(() => resolve("timeout"), timeoutMs).unref();
  });

  try {
    const result = await Promise.race([dispose(), timeoutPromise]);
    if (result === "timeout") {
      process.stderr.write(`QMD Warning: timed out disposing ${resourceName}; continuing shutdown.\n`);
    }
  } catch (error) {
    process.stderr.write(
      `QMD Warning: failed to dispose ${resourceName} (${error instanceof Error ? error.message : String(error)}); continuing shutdown.\n`
    );
  }
}

function resolveExpandContextSize(configValue?: number): number {
  if (configValue !== undefined) {
    if (!Number.isInteger(configValue) || configValue <= 0) {
      throw new Error(`Invalid expandContextSize: ${configValue}. Must be a positive integer.`);
    }
    return configValue;
  }

  const envValue = process.env.QMD_EXPAND_CONTEXT_SIZE?.trim();
  if (!envValue) return DEFAULT_EXPAND_CONTEXT_SIZE;

  const parsed = Number.parseInt(envValue, 10);
  if (!Number.isInteger(parsed) || parsed <= 0) {
    process.stderr.write(
      `QMD Warning: invalid QMD_EXPAND_CONTEXT_SIZE="${envValue}", using default ${DEFAULT_EXPAND_CONTEXT_SIZE}.\n`
    );
    return DEFAULT_EXPAND_CONTEXT_SIZE;
  }
  return parsed;
}

const failedGpuInitModes = new Set<LlamaGpuMode>();
let noGpuAccelerationWarningShown = false;
let cpuForcedPrebuiltFallbackWarningShown = false;

function isCpuModeRequested(): boolean {
  return resolveLlamaGpuMode() === false;
}

export type EmbedErrorPhase = "load" | "inference";

const BACKEND_GONE_INFERENCE_PATTERN =
  /disposed|destroyed|backend.*unavailable|context.*closed|model.*not loaded|device lost|out of memory/i;
const INPUT_TOO_LONG_PATTERN = /context size|too long|exceeds.*context|token limit/i;

export function classifyEmbedError(error: unknown, phase: EmbedErrorPhase = "load"): EmbedError {
  if (isEmbedError(error)) {
    return error;
  }
  if (error instanceof Error && error.name === "AbortError") {
    return new EmbedError("aborted", error.message || "Embedding operation aborted", { cause: error });
  }
  const message = error instanceof Error ? error.message : String(error);
  if (phase === "inference") {
    if (INPUT_TOO_LONG_PATTERN.test(message)) {
      return new EmbedError("input_too_long", message, { cause: error });
    }
    if (BACKEND_GONE_INFERENCE_PATTERN.test(message)) {
      return new EmbedError("backend_unavailable", message, { cause: error });
    }
    return new EmbedError("input_rejected", message, { cause: error });
  }
  return new EmbedError("backend_unavailable", message, { cause: error });
}

export class LlamaCpp implements LLM {
  // Optional override retained for existing unit tests that set `_ciMode = false`.
  // When undefined, delegates dynamically to `isLlmDisabled()` from settings.ts (#22).
  private _ciMode: boolean | undefined;
  private readonly disabledOption: boolean | undefined;
  private llama: Llama | null = null;
  private embedModel: LlamaModel | null = null;
  private embedModelPath: string | null = null;
  private readonly embedPool = new EmbeddingContextPool<LlamaEmbeddingContext>();
  private _lastEmbedError: EmbedError | null = null;
  private generateModel: LlamaModel | null = null;
  private rerankModel: LlamaModel | null = null;
  private rerankContexts: Awaited<ReturnType<LlamaModel["createRankingContext"]>>[] = [];

  private embedModelUri: string;
  private generateModelUri: string;
  private rerankModelUri: string;
  private modelCacheDir: string;
  private expandContextSize: number;

  // Ensure we don't load the same model/context concurrently (which can allocate duplicate VRAM).
  private embedModelLoadPromise: Promise<LlamaModel> | null = null;
  private generateModelLoadPromise: Promise<LlamaModel> | null = null;
  private rerankModelLoadPromise: Promise<LlamaModel> | null = null;
  private rerankContextsCreatePromise: Promise<Awaited<ReturnType<LlamaModel["createRankingContext"]>>[]> | null = null;
  // Guard against concurrent ensureLlama() calls creating duplicate Llama
  // instances. Without this, two concurrent callers each build their own
  // runtime and the last write to this.llama wins, leaving models/grammars
  // bound to different Llama instances ("different Llama instance" errors).
  private llamaLoadPromise: Promise<Llama> | null = null;

  // Inactivity timer for auto-unloading models
  private inactivityTimer: ReturnType<typeof setTimeout> | null = null;
  private inactivityTimeoutMs: number;
  private disposeModelsOnInactivity: boolean;
  private idleEmbeddingContexts: number | undefined;
  private embeddingPoolUsers = 0;

  // Track disposal state to prevent double-dispose
  private disposed = false;


  constructor(config: LlamaCppConfig = {}) {
    this.disabledOption = config.disabled;
    this.embedModelUri = resolveEmbedModel({ embed: config.embedModel });
    this.generateModelUri = resolveGenerateModel({ generate: config.generateModel });
    this.rerankModelUri = resolveRerankModel({ rerank: config.rerankModel });
    this.modelCacheDir = config.modelCacheDir || resolveSetting("paths.modelCacheDir") || MODEL_CACHE_DIR;
    this.expandContextSize = resolveExpandContextSize(config.expandContextSize);
    this.inactivityTimeoutMs = config.inactivityTimeoutMs ?? DEFAULT_INACTIVITY_TIMEOUT_MS;
    this.disposeModelsOnInactivity = config.disposeModelsOnInactivity ?? false;
    if (config.idleEmbeddingContexts !== undefined
      && (!Number.isInteger(config.idleEmbeddingContexts) || config.idleEmbeddingContexts < 1)) {
      throw new Error("idleEmbeddingContexts must be a positive integer");
    }
    this.idleEmbeddingContexts = config.idleEmbeddingContexts ?? resolveSetting("embed.idleContexts");
  }

  private isDisabled(): boolean {
    if (this._ciMode !== undefined) return this._ciMode;
    return isLlmDisabled({ store: this.disabledOption });
  }

  get lastEmbedError(): EmbedError | null {
    return this._lastEmbedError;
  }

  get embedModelName(): string {
    return this.embedModelUri;
  }

  get generateModelName(): string {
    return this.generateModelUri;
  }

  get rerankModelName(): string {
    return this.rerankModelUri;
  }

  /**
   * Whether this specific LlamaCpp instance can safely unload idle contexts (#21).
   */
  canUnload(): boolean {
    if (this.embeddingPoolUsers > 0 || this.embedPool.hasActiveLeases()) {
      return false;
    }
    const manager = sessionManagersByLlm.get(this);
    return manager ? manager.canUnload() : true;
  }

  /**
   * Reset the inactivity timer. Called after each model operation.
   * When timer fires, models are unloaded to free memory (if no active sessions on this instance).
   */
  private touchActivity(): void {
    // Clear existing timer
    if (this.inactivityTimer) {
      clearTimeout(this.inactivityTimer);
      this.inactivityTimer = null;
    }

    // Only set timer if we have disposable contexts and timeout is enabled
    if (this.inactivityTimeoutMs > 0 && this.hasLoadedContexts()) {
      this.inactivityTimer = setTimeout(() => {
        if (!this.canUnload()) {
          // Active sessions/operations on this instance - reschedule timer
          this.touchActivity();
          return;
        }
        this.unloadIdleResources().catch(err => {
          console.error("Error unloading idle resources:", err);
        });
      }, this.inactivityTimeoutMs);
      // Don't keep process alive just for this timer
      this.inactivityTimer.unref();
    }
  }

  /**
   * Check if any contexts are currently loaded (and therefore worth unloading on inactivity).
   */
  private hasLoadedContexts(): boolean {
    return !!(this.embedPool.size > 0 || this.rerankContexts.length > 0);
  }

  /**
   * Unload idle resources but keep the instance alive for future use.
   *
   * By default, this disposes contexts (and their dependent sequences), while keeping models loaded.
   * This matches the intended lifecycle: model → context → sequence, where contexts are per-session.
   */
  async unloadIdleResources(): Promise<void> {
    // Don't unload if already disposed
    if (this.disposed) {
      return;
    }

    // Clear timer
    if (this.inactivityTimer) {
      clearTimeout(this.inactivityTimer);
      this.inactivityTimer = null;
    }

    // Dispose contexts first
    await this.embedPool.disposeAll((ctx) => ctx.dispose());
    for (const ctx of this.rerankContexts) {
      await ctx.dispose();
    }
    this.rerankContexts = [];

    // Optionally dispose models too (opt-in)
    if (this.disposeModelsOnInactivity) {
      if (this.embedModel) {
        await this.embedModel.dispose();
        this.embedModel = null;
        this.embedModelPath = null;
      }
      if (this.generateModel) {
        await this.generateModel.dispose();
        this.generateModel = null;
      }
      if (this.rerankModel) {
        await this.rerankModel.dispose();
        this.rerankModel = null;
      }
      // Reset load promises so models can be reloaded later
      this.embedModelLoadPromise = null;
      this.generateModelLoadPromise = null;
      this.rerankModelLoadPromise = null;
      this.rerankContextsCreatePromise = null;
    }

    // Note: We keep llama instance alive - it's lightweight
  }

  /**
   * Ensure model cache directory exists
   */
  private ensureModelCacheDir(): void {
    if (!existsSync(this.modelCacheDir)) {
      mkdirSync(this.modelCacheDir, { recursive: true });
    }
  }

  /**
   * Initialize the llama instance (lazy)
   */
  private async ensureLlama(allowBuild = true): Promise<Llama> {
    if (this.llama) {
      return this.llama;
    }
    if (this.llamaLoadPromise) {
      return await this.llamaLoadPromise;
    }
    this.llamaLoadPromise = this.loadLlamaRuntime(allowBuild);
    try {
      return await this.llamaLoadPromise;
    } finally {
      this.llamaLoadPromise = null;
    }
  }

  private async loadLlamaRuntime(allowBuild = true): Promise<Llama> {
    if (!this.llama) {
      const gpuMode = resolveLlamaGpuMode();
      // Skip source build when install dir is read-only (e.g. NixOS store).
      const canBuild = allowBuild && canWriteLlamaDir();

      const { getLlama, getLlamaGpuTypes, LlamaLogLevel } = await loadNodeLlamaCpp();
      const loadLlama = async (gpu: LlamaGpuMode, sourceBuildAllowed = canBuild, buildOverride?: "auto" | "never") =>
        await withNativeStdoutRedirectedToStderr(() => getLlama({
          // Prefer packaged prebuilt bindings before compiling llama.cpp locally.
          // node-llama-cpp documents gpu:"auto" as the best default: Metal on
          // Apple Silicon, CUDA when fully available, Vulkan where available,
          // then CPU. Use build:"auto" for normal loads and build:"never" for
          // diagnostic/probe paths that must not compile llama.cpp.
          build: buildOverride ?? (sourceBuildAllowed ? "auto" : "never"),
          logLevel: LlamaLogLevel.error,
          gpu,
          progressLogs: false,
          skipDownload: !sourceBuildAllowed,
        }));
      const loadCpuCompatibleLlama = async () => {
        try {
          return await loadLlama(false, false);
        } catch (err) {
          // Some platforms, notably Apple Silicon, ship a Metal prebuilt but no
          // CPU-only prebuilt. Do a fast no-build lookup for an actual CPU
          // binding first; if it does not exist, use the packaged auto/Metal
          // binding and disable model offloading via gpuLayers: 0.
          if (!cpuForcedPrebuiltFallbackWarningShown) {
            cpuForcedPrebuiltFallbackWarningShown = true;
            process.stderr.write(
              `QMD Warning: CPU-only llama.cpp prebuilt not available (${err instanceof Error ? err.message : String(err)}); using packaged backend with GPU offloading disabled.\n`
            );
          }
          return await loadLlama("auto", false);
        }
      };

      let llama: Llama;
      if (gpuMode === false) {
        llama = await loadCpuCompatibleLlama();
      } else if (failedGpuInitModes.has(gpuMode)) {
        process.stderr.write(
          `QMD Warning: skipping previously failed GPU init${gpuMode === "auto" ? "" : ` for QMD_LLAMA_GPU=${gpuMode}`}, using CPU.\n`
        );
        llama = await loadCpuCompatibleLlama();
      } else {
        try {
          llama = await loadLlama(gpuMode);

          // If node-llama-cpp auto-detection chose CPU, do one no-build pass
          // over all OS-valid packaged GPU backends. This preserves the
          // documented auto mode for Metal/CUDA/Vulkan while recovering on
          // systems where a packaged backend can load but detection is too
          // conservative. Never compile during these extra probes.
          if (gpuMode === "auto" && llama.gpu === false && getLlamaGpuTypes) {
            const candidates = (await getLlamaGpuTypes("allValid"))
              .filter((candidate): candidate is Exclude<LlamaGpuMode, "auto" | false> => candidate !== false && candidate !== "auto");
            for (const candidate of candidates) {
              if (failedGpuInitModes.has(candidate)) continue;
              try {
                const gpuLlama = await loadLlama(candidate, false, "never");
                if (gpuLlama.gpu !== false) {
                  await disposeWithTimeout("CPU llama runtime", () => llama.dispose());
                  llama = gpuLlama;
                  break;
                }
                await disposeWithTimeout(`${candidate} probe runtime`, () => gpuLlama.dispose());
              } catch {
                failedGpuInitModes.add(candidate);
              }
            }
          }
        } catch (err) {
          // GPU backend (e.g. Vulkan/CUDA on headless/driverless machines) can throw at init.
          // Fall back to CPU so qmd still works, and cache the failure to avoid repeated
          // expensive native build/probe attempts in this process.
          failedGpuInitModes.add(gpuMode);
          process.stderr.write(
            `QMD Warning: GPU init failed${gpuMode === "auto" ? "" : ` for QMD_LLAMA_GPU=${gpuMode}`} (${err instanceof Error ? err.message : String(err)}), falling back to CPU.\n`
          );
          llama = await loadCpuCompatibleLlama();
        }
      }

      if (llama.gpu === false && !noGpuAccelerationWarningShown) {
        noGpuAccelerationWarningShown = true;
        process.stderr.write(
          "QMD Warning: no GPU acceleration, running on CPU (slow). Run 'qmd doctor' for device diagnostics.\n"
        );
      }
      this.llama = llama;
    }
    return this.llama;
  }

  private isCpuOffloadForced(): boolean {
    return isCpuModeRequested();
  }

  private modelLoadOptions(modelPath: string): { modelPath: string; gpuLayers?: number } {
    return {
      modelPath,
      ...(this.isCpuOffloadForced() ? { gpuLayers: 0 } : {}),
    };
  }

  /**
   * Resolve a model URI to a local path, downloading if needed.
   * Validates the downloaded file is actually a GGUF model (not an HTML error page
   * from a proxy or firewall).
   */
  private async resolveModel(modelUri: string): Promise<string> {
    this.ensureModelCacheDir();
    // resolveModelFile handles HF URIs and downloads to the cache dir
    const { resolveModelFile } = await loadNodeLlamaCpp();
    const modelPath = await resolveModelFile(modelUri, resolveModelFileArgs(this.modelCacheDir));
    validateGgufFile(modelPath, modelUri, this.modelCacheDir);
    return modelPath;
  }

  /**
   * Load embedding model (lazy)
   */
  private async ensureEmbedModel(): Promise<LlamaModel> {
    if (this.embedModel) {
      return this.embedModel;
    }
    if (this.embedModelLoadPromise) {
      return await this.embedModelLoadPromise;
    }

    this.embedModelLoadPromise = (async () => {
      const llama = await this.ensureLlama();
      const modelPath = await this.resolveModel(this.embedModelUri);
      const model = await llama.loadModel(this.modelLoadOptions(modelPath));
      this.embedModel = model;
      this.embedModelPath = modelPath;
      // Model loading counts as activity - ping to keep alive
      this.touchActivity();
      return model;
    })();

    try {
      return await this.embedModelLoadPromise;
    } finally {
      // Keep the resolved model cached; clear only the in-flight promise.
      this.embedModelLoadPromise = null;
    }
  }

  /**
   * Compute how many parallel contexts to create.
   *
   * GPU: constrained by VRAM (25% of free, capped at 8).
   * CPU: constrained by cores. Splitting threads across contexts enables
   *      true parallelism (each context runs on its own cores). Use at most
   *      half the math cores, with at least 4 threads per context.
   */
  private async computeParallelism(perContextMB: number, reserveMB = 0): Promise<number> {
    const llama = await this.ensureLlama();

    if (!this.isCpuOffloadForced() && llama.gpu) {
      try {
        const vram = await llama.getVramState();
        const freeMB = vram.free / (1024 * 1024);
        const fraction = resolveSetting("embed.gpuFraction");
        const computed = computeGpuContextPoolSize({ freeMB, perContextMB, reserveMB, fraction });
        return resolveSafeParallelism({ gpu: llama.gpu, computed });
      } catch {
        return resolveSafeParallelism({ gpu: llama.gpu, computed: 2 });
      }
    }

    // CPU: split cores across contexts. At least 4 threads per context.
    const cores = llama.cpuMathCores || 4;
    const maxContexts = Math.floor(cores / 4);
    const computed = Math.max(1, Math.min(4, maxContexts));
    return resolveSafeParallelism({ gpu: false, computed });
  }

  /**
   * Get the number of threads each context should use, given N parallel contexts.
   * Splits available math cores evenly across contexts.
   */
  private async threadsPerContext(parallelism: number): Promise<number> {
    const llama = await this.ensureLlama();
    if (!this.isCpuOffloadForced() && llama.gpu) return 0; // GPU: let the library decide
    const cores = llama.cpuMathCores || 4;
    return Math.max(1, Math.floor(cores / parallelism));
  }

  private createEmbedContext(model: LlamaModel, threads: number): Promise<LlamaEmbeddingContext> {
    // EmbeddingGemma uses bidirectional attention without a KV cache. Splitting
    // one input across native batches makes the final pooling ignore earlier tokens.
    const architecture = model.fileInfo?.metadata.general?.architecture;
    const fullInput = typeof architecture === "string" && /^gemma-embedding\d*$/i.test(architecture);
    const contextSize = fullInput ? this.resolveEmbedTokenLimit() : resolveEmbedContextSize();
    return model.createEmbeddingContext({
      contextSize,
      ...(fullInput ? { batchSize: contextSize } : {}),
      ...(threads > 0 ? { threads } : {}),
    });
  }

  private async resolveEmbedPoolPlan(): Promise<{
    model: LlamaModel;
    target: number;
    desiredThreads: number;
  }> {
    const model = await this.ensureEmbedModel();
    const configuredPerContextMB = resolveSetting("embed.vramPerContextMb");
    const contextSize = resolveEmbedContextSize();
    let perContextMB = configuredPerContextMB ?? BASELINE_EMBED_CONTEXT_MB;
    if (configuredPerContextMB === undefined && this.embedModelPath) {
      try {
        perContextMB = estimateEmbedContextMB({
          modelBytes: statSync(this.embedModelPath).size,
          contextSize,
        });
      } catch {
        // Keep the baseline if the file cannot be stat'd.
      }
    }
    const reserveMB = resolveSetting("embed.gpuReserveMb");
    const target = await this.computeParallelism(perContextMB, reserveMB);
    const desiredThreads = await this.threadsPerContext(target);
    return { model, target, desiredThreads };
  }

  /**
   * Load embedding contexts (lazy), scaling up cleanly to target parallelism (#1).
   * Never short-circuits on a smaller solo context, and replaces solo all-core
   * CPU contexts with homogeneous `floor(cores/target)`-thread contexts once idle.
   */
  private async ensureEmbedContexts(): Promise<LlamaEmbeddingContext[]> {
    const { model, target, desiredThreads } = await this.resolveEmbedPoolPlan();
    const contexts = await this.embedPool.ensurePool({
      target,
      desiredThreads,
      create: (threads) => this.createEmbedContext(model, threads),
      disposeContext: (ctx) => disposeWithTimeout("replaced embedding context", () => ctx.dispose()),
    });
    this.touchActivity();
    return contexts;
  }

  /**
   * Atomically acquire a leased homogeneous embedding pool for batch work.
   */
  private async withLeasedEmbedContexts<T>(
    fn: (contexts: readonly LlamaEmbeddingContext[]) => Promise<T>,
  ): Promise<T> {
    if (this.ensureEmbedContexts !== LlamaCpp.prototype.ensureEmbedContexts) {
      const contexts = await this.ensureEmbedContexts();
      return await fn(contexts);
    }
    const { model, target, desiredThreads } = await this.resolveEmbedPoolPlan();
    return await this.embedPool.withPoolLease(
      {
        target,
        desiredThreads,
        create: (threads) => this.createEmbedContext(model, threads),
        disposeContext: (ctx) => disposeWithTimeout("replaced embedding context", () => ctx.dispose()),
      },
      async (contexts) => {
        this.touchActivity();
        return await fn(contexts);
      },
    );
  }

  /**
   * Get a single embed context (for single-embed calls). Uses first from pool.
   */
  private async ensureEmbedContext(): Promise<LlamaEmbeddingContext> {
    if (this.embedPool.size > 0) {
      this.touchActivity();
      return this.embedPool.contexts[0]!;
    }

    const model = await this.ensureEmbedModel();
    const soloThreads = await this.threadsPerContext(1);
    const context = await this.embedPool.ensureSolo(
      (threads) => this.createEmbedContext(model, threads),
      soloThreads,
    );
    this.touchActivity();
    return context;
  }

  /**
   * Atomically acquire a leased solo embedding context so concurrent pool scaling
   * cannot dispose it mid-evaluation (Astra #2 / Fable #3).
   */
  private async withLeasedSoloEmbedContext<T>(
    fn: (context: LlamaEmbeddingContext) => Promise<T>,
  ): Promise<T> {
    // Preserve compatibility with tests that stub `llm.ensureEmbedContext` directly.
    if (this.ensureEmbedContext !== LlamaCpp.prototype.ensureEmbedContext) {
      const context = await this.ensureEmbedContext();
      return await this.embedPool.withContextLease(context, () => fn(context));
    }

    const model = await this.ensureEmbedModel();
    const soloThreads = await this.threadsPerContext(1);
    return await this.embedPool.withSoloContextLease(
      (threads) => this.createEmbedContext(model, threads),
      soloThreads,
      async (context) => {
        this.touchActivity();
        return await fn(context);
      },
    );
  }

  private async trimIdleEmbeddingContexts(): Promise<void> {
    if (this.idleEmbeddingContexts === undefined || this.embeddingPoolUsers > 0) {
      return;
    }

    await this.embedPool.trimTo(
      this.idleEmbeddingContexts,
      (context) => disposeWithTimeout("idle embedding context", () => context.dispose()),
    );
  }

  /** Defer trimming until a logical indexing operation finishes its last batch. */
  async withEmbeddingPool<T>(operation: () => Promise<T>): Promise<T> {
    this.embeddingPoolUsers++;
    try {
      return await operation();
    } finally {
      this.embeddingPoolUsers--;
      await this.trimIdleEmbeddingContexts();
    }
  }

  /**
   * Load generation model (lazy) - context is created fresh per call
   */
  private async ensureGenerateModel(): Promise<LlamaModel> {
    if (!this.generateModel) {
      if (this.generateModelLoadPromise) {
        return await this.generateModelLoadPromise;
      }

      this.generateModelLoadPromise = (async () => {
        const llama = await this.ensureLlama();
        const modelPath = await this.resolveModel(this.generateModelUri);
        const model = await llama.loadModel(this.modelLoadOptions(modelPath));
        this.generateModel = model;
        return model;
      })();

      try {
        await this.generateModelLoadPromise;
      } finally {
        this.generateModelLoadPromise = null;
      }
    }
    this.touchActivity();
    if (!this.generateModel) {
      throw new Error("Generate model not loaded");
    }
    return this.generateModel;
  }

  /**
   * Load rerank model (lazy)
   */
  private async ensureRerankModel(): Promise<LlamaModel> {
    if (this.rerankModel) {
      return this.rerankModel;
    }
    if (this.rerankModelLoadPromise) {
      return await this.rerankModelLoadPromise;
    }

    this.rerankModelLoadPromise = (async () => {
      const llama = await this.ensureLlama();
      const modelPath = await this.resolveModel(this.rerankModelUri);
      const model = await llama.loadModel(this.modelLoadOptions(modelPath));
      this.rerankModel = model;
      // Model loading counts as activity - ping to keep alive
      this.touchActivity();
      return model;
    })();

    try {
      return await this.rerankModelLoadPromise;
    } finally {
      this.rerankModelLoadPromise = null;
    }
  }

  /**
   * Load rerank contexts (lazy). Creates multiple contexts for parallel ranking.
   * Each context has its own sequence, so they can evaluate independently.
   *
   * VRAM per context is governed by contextSize alone —
   * LlamaRankingContextOptions has no flashAttention option.
   */
  // Qwen3 reranker template adds ~200 tokens overhead (system prompt, tags, etc.)
  // Default 2048 was too small for longer documents (e.g. session transcripts,
  // CJK text, or large markdown files) — callers hit "input lengths exceed
  // context size" errors even after truncation because the overhead estimate
  // was insufficient.  4096 comfortably fits the largest real-world chunks
  // while staying well below the 40 960-token auto size.
  // Override with QMD_RERANK_CONTEXT_SIZE env var if you need more headroom.
  private static readonly RERANK_CONTEXT_SIZE: number =
    resolveSetting("rerank.contextSize") ?? DEFAULT_RERANK_CONTEXT_SIZE;

  private async ensureRerankContexts(): Promise<Awaited<ReturnType<LlamaModel["createRankingContext"]>>[]> {
    if (this.rerankContexts.length > 0) {
      this.touchActivity();
      return this.rerankContexts;
    }

    if (this.rerankContextsCreatePromise) {
      return await this.rerankContextsCreatePromise;
    }

    // Same mutex as ensureEmbedContexts: two overlapping query/rerank calls on a
    // cold MCP server both saw length === 0, both created ranking contexts, and
    // the inactivity timer disposed the loser → "Object is disposed" (#682).
    this.rerankContextsCreatePromise = (async () => {
      this.touchActivity();
      const model = await this.ensureRerankModel();
      const n = Math.min(await this.computeParallelism(1000), 4);
      const threads = await this.threadsPerContext(n);
      for (let i = 0; i < n; i++) {
        try {
          this.rerankContexts.push(await model.createRankingContext({
            contextSize: LlamaCpp.RERANK_CONTEXT_SIZE,
            ...(threads > 0 ? { threads } : {}),
          }));
        } catch (error) {
          if (this.rerankContexts.length === 0) {
            // Surface the underlying failure (e.g. out of VRAM). A previous
            // "retry without flash attention" path was dead: ranking contexts
            // never accepted that option, so the retry repeated identical
            // arguments and the real error was discarded.
            const detail = error instanceof Error ? error.message : String(error);
            console.warn(
              `Reranker unavailable — skipping reranking (${detail}). ` +
              "Disable reranking in the caller to silence this warning.",
            );
            return [];
          }
          // At least one context exists — continue with reduced parallelism.
          break;
        }
      }
      this.touchActivity();
      return this.rerankContexts;
    })();

    try {
      return await this.rerankContextsCreatePromise;
    } finally {
      this.rerankContextsCreatePromise = null;
    }
  }

  // ==========================================================================
  // Tokenization
  // ==========================================================================

  private createDisabledEmbedError(): EmbedError {
    return new EmbedError(
      "backend_unavailable",
      "Embedding is disabled (CI=true or QMD_DISABLE_LLM=true)",
    );
  }

  /**
   * Tokenize text using the embedding model's tokenizer.
   * Loads ONLY the model — never allocates an inference context (#1).
   */
  async tokenize(text: string): Promise<readonly LlamaToken[]> {
    if (this.isDisabled()) {
      throw this.createDisabledEmbedError();
    }
    const model = await this.ensureEmbedModel();
    return model.tokenize(text);
  }

  /**
   * Count tokens in text using the embedding model's tokenizer
   */
  async countTokens(text: string): Promise<number> {
    const tokens = await this.tokenize(text);
    return tokens.length;
  }

  /**
   * Detokenize token IDs back to text.
   * Loads ONLY the model — never allocates an inference context (#1).
   */
  async detokenize(tokens: readonly LlamaToken[]): Promise<string> {
    if (this.isDisabled()) {
      throw this.createDisabledEmbedError();
    }
    const model = await this.ensureEmbedModel();
    return model.detokenize(tokens);
  }

  // ==========================================================================
  // Core API methods
  // ==========================================================================

  private resolveEmbedTokenLimit(): number {
    const configuredContextSize = resolveEmbedContextSize();
    const trainedContextSize = this.embedModel?.trainContextSize;
    if (typeof trainedContextSize === "number" && Number.isFinite(trainedContextSize) && trainedContextSize > 0) {
      return Math.max(1, Math.min(configuredContextSize, trainedContextSize));
    }
    return configuredContextSize;
  }

  /**
   * Return the loaded embedding model identity and effective max input token limit (F11 / #10).
   * Loads only the model (zero embedding contexts allocated).
   */
  async getEmbedModelIdentity(): Promise<EmbedModelIdentity> {
    if (this.isDisabled()) {
      throw this.createDisabledEmbedError();
    }
    await this.ensureEmbedModel();
    return {
      modelId: this.embedModelUri,
      maxInputTokens: this.resolveEmbedTokenLimit(),
    };
  }

  private assertEmbedModelMatches(requestedModel?: string): void {
    if (requestedModel === undefined) return;
    if (requestedModel.trim() !== this.embedModelUri.trim()) {
      throw new EmbedError(
        "model_mismatch",
        `Requested embedding model "${requestedModel}" does not match loaded model "${this.embedModelUri}"`,
      );
    }
  }

  /** Pass truncated token IDs directly; retokenizing a cut string can exceed the limit. */
  private truncateToContextSize(
    text: string
  ): { input: string | LlamaToken[]; truncated: boolean; limit: number } {
    const limit = this.resolveEmbedTokenLimit();
    // node-llama-cpp appends/prepends control tokens and reserves a slot in the sequence.
    const safeLimit = Math.max(1, limit - 4);
    const tokens = this.embedModel?.tokenize(text);
    if (tokens && tokens.length > safeLimit) {
      return { input: tokens.slice(0, safeLimit), truncated: true, limit };
    }
    return { input: text, truncated: false, limit };
  }

  /**
   * Embed a single text and throw typed `EmbedError` on failure (#5 / #10 / Astra #3 / Fable #2).
   */
  async embedStrict(text: string, options: EmbedOptions = {}): Promise<EmbeddingResult> {
    this._lastEmbedError = null;
    this.assertEmbedModelMatches(options.model);
    if (options.signal?.aborted) {
      const err = new EmbedError("aborted", "Embedding operation aborted", { cause: options.signal.reason });
      this._lastEmbedError = err;
      throw err;
    }
    if (this.isDisabled()) {
      const err = this.createDisabledEmbedError();
      this._lastEmbedError = err;
      throw err;
    }
    this.touchActivity();

    let phase: EmbedErrorPhase = "load";
    try {
      return await this.withLeasedSoloEmbedContext(async (context) => {
        if (options.signal?.aborted) {
          throw new EmbedError("aborted", "Embedding operation aborted", { cause: options.signal.reason });
        }
        phase = "inference";
        // Guard: truncate text that exceeds model context window to prevent GGML crash
        const { input, truncated, limit } = this.truncateToContextSize(text);
        if (truncated) {
          console.warn(`⚠ Text truncated to fit embedding context (${limit} tokens)`);
        }

        const embedding = await context.getEmbeddingFor(input);
        this._lastEmbedError = null;
        return {
          embedding: Array.from(embedding.vector),
          model: this.embedModelUri,
        };
      });
    } catch (error) {
      const embedError = classifyEmbedError(error, phase);
      this._lastEmbedError = embedError;
      throw embedError;
    }
  }

  /**
   * Backward-compatible shim returning `null` on runtime failures (recording `lastEmbedError`),
   * while always surfacing `model_mismatch` errors (#5 / #10 / Astra #3).
   * @deprecated Use `embedStrict()` (or `store.embedQuery()`) instead so embedding errors are not flattened to `null`.
   */
  async embed(text: string, options: EmbedOptions = {}): Promise<EmbeddingResult | null> {
    this._lastEmbedError = null;
    this.assertEmbedModelMatches(options.model);
    if (this.isDisabled()) {
      this._lastEmbedError = this.createDisabledEmbedError();
      return null;
    }
    try {
      return await this.embedStrict(text, options);
    } catch (error) {
      if (isEmbedError(error) && error.code === "model_mismatch") {
        throw error;
      }
      console.error("Embedding error:", error);
      return null;
    }
  }

  /**
   * Batch embed multiple texts with per-item typed outcomes (Fable #2).
   *
   * Run-level failures (disabled, model mismatch, signal aborted, model/pool load failure)
   * throw `EmbedError("backend_unavailable" | "model_mismatch" | "aborted")`.
   * Per-text inference failures return `{ ok: false, error: EmbedError }` without aborting
   * sibling items or leaking a shared `lastEmbedError`.
   */
  async embedBatchDetailed(
    texts: string[],
    options: EmbedOptions = {},
  ): Promise<EmbedBatchItemResult[]> {
    this._lastEmbedError = null;
    this.assertEmbedModelMatches(options.model);
    if (options.signal?.aborted) {
      const err = new EmbedError("aborted", "Embedding operation aborted", { cause: options.signal.reason });
      this._lastEmbedError = err;
      throw err;
    }
    if (this.isDisabled()) {
      const err = this.createDisabledEmbedError();
      this._lastEmbedError = err;
      throw err;
    }
    this.touchActivity();

    if (texts.length === 0) return [];

    this.embeddingPoolUsers++;
    try {
      let poolLoadFailed = false;
      const results = await this.withLeasedEmbedContexts(async (contexts) => {
        if (options.signal?.aborted) {
          throw new EmbedError("aborted", "Embedding operation aborted", { cause: options.signal.reason });
        }
        return await runWorkStealingQueue(texts, contexts, async (ctx, text): Promise<EmbedBatchItemResult> => {
          if (options.signal?.aborted) {
            return {
              ok: false,
              error: new EmbedError("aborted", "Embedding operation aborted", { cause: options.signal.reason }),
            };
          }
          try {
            const { input, truncated, limit } = this.truncateToContextSize(text);
            if (truncated) {
              console.warn(`⚠ Batch text truncated to fit embedding context (${limit} tokens)`);
            }
            const embedding = await ctx.getEmbeddingFor(input);
            this.touchActivity();
            return {
              ok: true,
              result: { embedding: Array.from(embedding.vector), model: this.embedModelUri },
            };
          } catch (err) {
            const embedError = classifyEmbedError(err, "inference");
            console.error("Embedding error for text:", err);
            return { ok: false, error: embedError };
          }
        });
      }).catch((error) => {
        poolLoadFailed = true;
        throw classifyEmbedError(error, "load");
      });

      if (!poolLoadFailed && options.signal?.aborted) {
        throw new EmbedError("aborted", "Embedding operation aborted", { cause: options.signal.reason });
      }
      return results;
    } catch (error) {
      const embedError = classifyEmbedError(error, "load");
      this._lastEmbedError = embedError;
      throw embedError;
    } finally {
      this.embeddingPoolUsers--;
      await this.trimIdleEmbeddingContexts();
    }
  }

  /**
   * Batch embed multiple texts efficiently using a work-stealing shared queue (B1).
   */
  async embedBatch(texts: string[], options: EmbedOptions = {}): Promise<(EmbeddingResult | null)[]> {
    this._lastEmbedError = null;
    if (this.isDisabled()) {
      const err = this.createDisabledEmbedError();
      this._lastEmbedError = err;
      throw err;
    }
    this.assertEmbedModelMatches(options.model);
    if (options.signal?.aborted) {
      const err = new EmbedError("aborted", "Embedding operation aborted", { cause: options.signal.reason });
      this._lastEmbedError = err;
      throw err;
    }
    if (texts.length === 0) {
      this.touchActivity();
      return [];
    }

    try {
      const detailed = await this.embedBatchDetailed(texts, options);
      const mapped = detailed.map((item) => (item.ok ? item.result : null));
      if (detailed.every((item) => item.ok)) {
        this._lastEmbedError = null;
      }
      return mapped;
    } catch (error) {
      if (isEmbedError(error) && (error.code === "model_mismatch" || error.code === "aborted")) {
        throw error;
      }
      this._lastEmbedError = classifyEmbedError(error, "load");
      console.error("Batch embedding error:", error);
      return texts.map(() => null);
    }
  }

  async generate(prompt: string, options: GenerateOptions = {}): Promise<GenerateResult | null> {
    if (this.isDisabled()) {
      throw new QmdError("backend_unavailable", "LLM operations are disabled (CI=true or QMD_DISABLE_LLM=true)");
    }
    // Ping activity at start to keep models alive during this operation
    this.touchActivity();

    // Ensure model is loaded
    await this.ensureGenerateModel();

    // Create fresh context -> sequence -> session for each call
    const context = await this.generateModel!.createContext();
    const sequence = context.getSequence();
    const { LlamaChatSession } = await loadNodeLlamaCpp();
    const session = new LlamaChatSession({ contextSequence: sequence });

    const maxTokens = options.maxTokens ?? 150;
    // Qwen3 recommends temp=0.7, topP=0.8, topK=20 for non-thinking mode
    // DO NOT use greedy decoding (temp=0) - causes repetition loops
    const temperature = options.temperature ?? 0.7;

    let result = "";
    try {
      await session.prompt(prompt, {
        maxTokens,
        temperature,
        topK: 20,
        topP: 0.8,
        onTextChunk: (text: string) => {
          result += text;
        },
      });

      return {
        text: result,
        model: this.generateModelUri,
        done: true,
      };
    } finally {
      // Sequence dispose is async as of node-llama-cpp 3.20; await it before the parent context.
      await disposeSequenceThenContext(sequence, context);
    }
  }

  async modelExists(modelUri: string): Promise<ModelInfo> {
    // For HuggingFace URIs, we assume they exist
    // For local paths, check if file exists
    if (modelUri.startsWith("hf:")) {
      return { name: modelUri, exists: true };
    }

    const exists = existsSync(modelUri);
    return {
      name: modelUri,
      exists,
      path: exists ? modelUri : undefined,
    };
  }

  // ==========================================================================
  // High-level abstractions
  // ==========================================================================

  async expandQuery(query: string, options: { context?: string, includeLexical?: boolean } = {}): Promise<Queryable[]> {
    if (this.isDisabled()) {
      throw new QmdError("backend_unavailable", "LLM operations are disabled (CI=true or QMD_DISABLE_LLM=true)");
    }
    // Ping activity at start to keep models alive during this operation
    this.touchActivity();

    const llama = await this.ensureLlama();
    await this.ensureGenerateModel();

    const includeLexical = options.includeLexical ?? true;
    const context = options.context;

    // The expansion prompt consumes ONLY the query text. Caller intent is
    // free-form meta-language that the expansion model reproduced verbatim as
    // lex/vec sub-queries — degenerate terms that match nothing. Intent still
    // shapes retrieval where it belongs: the reranker query prefix and
    // keyword-based chunk/snippet selection.
    const prompt = `/no_think Expand this search query: ${query}`;

    // Set up inside the try so any failure (grammar creation, context
    // allocation/VRAM, session prompt) falls back to the original query
    // instead of propagating and failing the caller's operation.
    let genContext: Awaited<ReturnType<LlamaModel["createContext"]>> | undefined;
    let sequence: { dispose: () => void | Promise<void> } | undefined;
    try {
      const grammar = await llama.createGrammar({
        grammar: `
        root ::= line+
        line ::= type ": " content "\\n"
        type ::= "lex" | "vec" | "hyde"
        content ::= [^\\n]+
      `
      });

      // Create a bounded context for expansion to prevent large default VRAM allocations.
      genContext = await this.generateModel!.createContext({
        contextSize: this.expandContextSize,
      });
      sequence = genContext.getSequence();
      const { LlamaChatSession } = await loadNodeLlamaCpp();
      const session = new LlamaChatSession({ contextSequence: sequence });

      // Qwen3 recommended settings for non-thinking mode:
      // temp=0.7, topP=0.8, topK=20, presence_penalty for repetition
      // DO NOT use greedy decoding (temp=0) - causes infinite loops
      const result = await session.prompt(prompt, {
        grammar,
        maxTokens: 600,
        temperature: 0.7,
        topK: 20,
        topP: 0.8,
        repeatPenalty: {
          lastTokens: 64,
          presencePenalty: 0.5,
        },
      });

      const lines = result.trim().split("\n");
      const queryLower = query.toLowerCase();
      const queryTerms = queryLower.replace(/[^a-z0-9\s]/g, " ").split(/\s+/).filter(Boolean);

      const hasQueryTerm = (text: string): boolean => {
        const lower = text.toLowerCase();
        if (queryTerms.length === 0) return true;
        return queryTerms.some(term => lower.includes(term));
      };

      const queryables: Queryable[] = lines.map(line => {
        const colonIdx = line.indexOf(":");
        if (colonIdx === -1) return null;
        const type = line.slice(0, colonIdx).trim();
        if (type !== 'lex' && type !== 'vec' && type !== 'hyde') return null;
        const text = line.slice(colonIdx + 1).trim();
        if (!hasQueryTerm(text)) return null;
        return { type: type as QueryType, text };
      }).filter((q): q is Queryable => q !== null);

      // Filter out lex entries if not requested
      const filtered = includeLexical ? queryables : queryables.filter(q => q.type !== 'lex');
      if (filtered.length > 0) return filtered;

      const fallback: Queryable[] = [
        { type: 'hyde', text: `Information about ${query}` },
        { type: 'lex', text: query },
        { type: 'vec', text: query },
      ];
      return includeLexical ? fallback : fallback.filter(q => q.type !== 'lex');
    } catch (error) {
      console.error("Structured query expansion failed:", error);
      // Fallback to original query
      const fallback: Queryable[] = [{ type: 'vec', text: query }];
      if (includeLexical) fallback.unshift({ type: 'lex', text: query });
      return fallback;
    } finally {
      if (genContext) await disposeSequenceThenContext(sequence, genContext);
    }
  }

  // Qwen3 reranker chat template overhead (system prompt, tags, separators).
  // Measured at ~350 tokens on real queries; use 512 as a safe upper bound so
  // the truncation budget never lets a document slip past the context limit.
  private static readonly RERANK_TEMPLATE_OVERHEAD = 512;
  private static readonly RERANK_TARGET_DOCS_PER_CONTEXT = 10;

  async rerank(
    query: string,
    documents: RerankDocument[],
    options: RerankOptions = {}
  ): Promise<RerankResult> {
    if (this.isDisabled()) {
      throw new QmdError("backend_unavailable", "LLM operations are disabled (CI=true or QMD_DISABLE_LLM=true)");
    }
    // Ping activity at start to keep models alive during this operation
    this.touchActivity();

    const contexts = await this.ensureRerankContexts();
    if (contexts.length === 0) {
      return {
        results: documents.map((d) => ({ ...d, score: 0.5, index: 0 })),
        model: "fallback",
      };
    }
    const model = await this.ensureRerankModel();

    // Truncate documents that would exceed the rerank context size.
    // Budget = contextSize - template overhead - query tokens
    const queryTokens = model.tokenize(query).length;
    const maxDocTokens = LlamaCpp.RERANK_CONTEXT_SIZE - LlamaCpp.RERANK_TEMPLATE_OVERHEAD - queryTokens;
    const truncationCache = new Map<string, string>();

    const truncatedDocs = documents.map((doc) => {
      const cached = truncationCache.get(doc.text);
      if (cached !== undefined) {
        return cached === doc.text ? doc : { ...doc, text: cached };
      }

      const tokens = model.tokenize(doc.text);
      const truncatedText = tokens.length <= maxDocTokens
        ? doc.text
        : model.detokenize(tokens.slice(0, maxDocTokens));
      truncationCache.set(doc.text, truncatedText);

      if (truncatedText === doc.text) return doc;
      return { ...doc, text: truncatedText };
    });

    // Deduplicate identical effective texts before scoring.
    // This avoids redundant work for repeated chunks and fixes collisions where
    // multiple docs map to the same chunk text.
    const textToDocs = new Map<string, { file: string; index: number }[]>();
    truncatedDocs.forEach((doc, index) => {
      const existing = textToDocs.get(doc.text);
      if (existing) {
        existing.push({ file: doc.file, index });
      } else {
        textToDocs.set(doc.text, [{ file: doc.file, index }]);
      }
    });

    // Extract just the text for ranking
    const texts = Array.from(textToDocs.keys());

    // Split documents across contexts for parallel evaluation.
    // Each context has its own sequence with a lock, so parallelism comes
    // from multiple contexts evaluating different chunks simultaneously.
    const activeContextCount = Math.max(
      1,
      Math.min(
        contexts.length,
        Math.ceil(texts.length / LlamaCpp.RERANK_TARGET_DOCS_PER_CONTEXT)
      )
    );
    const activeContexts = contexts.slice(0, activeContextCount);
    const chunkSize = Math.ceil(texts.length / activeContexts.length);
    const chunks = Array.from({ length: activeContexts.length }, (_, i) =>
      texts.slice(i * chunkSize, (i + 1) * chunkSize)
    ).filter(chunk => chunk.length > 0);

    const allScores = await Promise.all(
      chunks.map((chunk, i) => activeContexts[i]!.rankAll(query, chunk))
    );

    // Reassemble scores in original order and sort
    const flatScores = allScores.flat();
    const ranked = texts
      .map((text, i) => ({ document: text, score: flatScores[i]! }))
      .sort((a, b) => b.score - a.score);

    // Map back to our result format.
    const results: RerankDocumentResult[] = [];
    for (const item of ranked) {
      const docInfos = textToDocs.get(item.document) ?? [];
      for (const docInfo of docInfos) {
        results.push({
          file: docInfo.file,
          score: item.score,
          index: docInfo.index,
        });
      }
    }

    return {
      results,
      model: this.rerankModelUri,
    };
  }

  /**
   * Get device/GPU info for status display.
   * Initializes llama if not already done.
   */
  async getDeviceInfo(options: { allowBuild?: boolean } = {}): Promise<{
    gpu: string | false;
    gpuOffloading: boolean;
    gpuDevices: string[];
    vram?: { total: number; used: number; free: number };
    cpuCores: number;
  }> {
    const llama = await this.ensureLlama(options.allowBuild ?? true);
    const cpuForced = this.isCpuOffloadForced();
    const gpuDevices = cpuForced ? [] : await llama.getGpuDeviceNames();
    let vram: { total: number; used: number; free: number } | undefined;
    if (!cpuForced && llama.gpu) {
      try {
        const state = await llama.getVramState();
        vram = { total: state.total, used: state.used, free: state.free };
      } catch { /* no vram info */ }
    }
    return {
      gpu: cpuForced ? false : llama.gpu,
      gpuOffloading: !cpuForced && llama.supportsGpuOffloading,
      gpuDevices,
      vram,
      cpuCores: llama.cpuMathCores,
    };
  }

  async dispose(): Promise<void> {
    // Prevent double-dispose
    if (this.disposed) {
      return;
    }
    this.disposed = true;

    // Clear inactivity timer
    if (this.inactivityTimer) {
      clearTimeout(this.inactivityTimer);
      this.inactivityTimer = null;
    }

    // Explicitly dispose in dependency order: contexts first, then models, then llama.
    // Relying only on llama.dispose() leaves Metal resource sets alive until process
    // finalization on Apple Silicon, where ggml_metal_device_free can abort after
    // otherwise-successful CLI output (#368).
    await this.embedPool.disposeAll((ctx) => disposeWithTimeout("embedding context", () => ctx.dispose()));

    for (const ctx of this.rerankContexts) {
      await disposeWithTimeout("rerank context", () => ctx.dispose());
    }
    this.rerankContexts = [];

    if (this.embedModel) {
      await disposeWithTimeout("embedding model", () => this.embedModel!.dispose());
      this.embedModel = null;
      this.embedModelPath = null;
    }
    if (this.generateModel) {
      await disposeWithTimeout("generation model", () => this.generateModel!.dispose());
      this.generateModel = null;
    }
    if (this.rerankModel) {
      await disposeWithTimeout("rerank model", () => this.rerankModel!.dispose());
      this.rerankModel = null;
    }

    if (this.llama) {
      await disposeWithTimeout("llama runtime", () => this.llama!.dispose());
      this.llama = null;
    }

    // Clear any in-flight load/create promises
    this.embedModelLoadPromise = null;
    this.generateModelLoadPromise = null;
    this.rerankModelLoadPromise = null;
    this.rerankContextsCreatePromise = null;
    this.llamaLoadPromise = null;
  }
}

// =============================================================================
// Session Management Layer
// =============================================================================

/**
 * Manages LLM session lifecycle with reference counting.
 * Coordinates with LlamaCpp idle timeout to prevent disposal during active sessions.
 */
class LLMSessionManager {
  private llm: LlamaCpp;
  private _activeSessionCount = 0;
  private _inFlightOperations = 0;

  constructor(llm: LlamaCpp) {
    this.llm = llm;
  }

  get activeSessionCount(): number {
    return this._activeSessionCount;
  }

  get inFlightOperations(): number {
    return this._inFlightOperations;
  }

  /**
   * Returns true only when both session count and in-flight operations are 0.
   * Used by LlamaCpp to determine if idle unload is safe.
   */
  canUnload(): boolean {
    return this._activeSessionCount === 0 && this._inFlightOperations === 0;
  }

  acquire(): void {
    this._activeSessionCount++;
  }

  release(): void {
    this._activeSessionCount = Math.max(0, this._activeSessionCount - 1);
  }

  operationStart(): void {
    this._inFlightOperations++;
  }

  operationEnd(): void {
    this._inFlightOperations = Math.max(0, this._inFlightOperations - 1);
  }

  getLlamaCpp(): LlamaCpp {
    return this.llm;
  }
}

/**
 * Error thrown when an operation is attempted on a released or aborted session.
 */
export class SessionReleasedError extends Error {
  constructor(message = "LLM session has been released or aborted") {
    super(message);
    this.name = "SessionReleasedError";
  }
}

/**
 * Scoped LLM session with automatic lifecycle management.
 * Wraps LlamaCpp methods with operation tracking and abort handling.
 */
class LLMSession implements ILLMSession {
  private manager: LLMSessionManager;
  private released = false;
  private abortController: AbortController;
  private maxDurationTimer: ReturnType<typeof setTimeout> | null = null;
  private name: string;

  constructor(manager: LLMSessionManager, options: LLMSessionOptions = {}) {
    this.manager = manager;
    this.name = options.name || "unnamed";
    this.abortController = new AbortController();

    // Link external abort signal if provided
    if (options.signal) {
      if (options.signal.aborted) {
        this.abortController.abort(options.signal.reason);
      } else {
        options.signal.addEventListener("abort", () => {
          this.abortController.abort(options.signal!.reason);
        }, { once: true, signal: this.abortController.signal });
      }
    }

    // Set up max duration timer
    const maxDuration = options.maxDuration ?? 10 * 60 * 1000; // Default 10 minutes
    if (maxDuration > 0) {
      this.maxDurationTimer = setTimeout(() => {
        this.abortController.abort(new Error(`Session "${this.name}" exceeded max duration of ${maxDuration}ms`));
      }, maxDuration);
      this.maxDurationTimer.unref(); // Don't keep process alive
    }

    // Acquire session lease
    this.manager.acquire();
  }

  get isValid(): boolean {
    return !this.released && !this.abortController.signal.aborted;
  }

  get signal(): AbortSignal {
    return this.abortController.signal;
  }

  /**
   * Release the session and decrement ref count.
   * Called automatically by withLLMSession when the callback completes.
   */
  release(): void {
    if (this.released) return;
    this.released = true;

    if (this.maxDurationTimer) {
      clearTimeout(this.maxDurationTimer);
      this.maxDurationTimer = null;
    }

    this.abortController.abort(new Error("Session released"));
    this.manager.release();
  }

  /**
   * Wrap an operation with tracking and abort checking.
   */
  private async withOperation<T>(fn: () => Promise<T>): Promise<T> {
    if (!this.isValid) {
      throw new SessionReleasedError();
    }

    this.manager.operationStart();
    try {
      // Check abort before starting
      if (this.abortController.signal.aborted) {
        throw new SessionReleasedError(
          this.abortController.signal.reason?.message || "Session aborted"
        );
      }
      return await fn();
    } finally {
      this.manager.operationEnd();
    }
  }

  /** @deprecated Use `embedStrict()` instead. */
  async embed(text: string, options?: EmbedOptions): Promise<EmbeddingResult | null> {
    return this.withOperation(() => this.manager.getLlamaCpp().embed(text, options));
  }

  async embedStrict(text: string, options?: EmbedOptions): Promise<EmbeddingResult> {
    return this.withOperation(() => this.manager.getLlamaCpp().embedStrict(text, options));
  }

  async embedBatch(texts: string[], options?: EmbedOptions): Promise<(EmbeddingResult | null)[]> {
    return this.withOperation(() => this.manager.getLlamaCpp().embedBatch(texts, options));
  }

  async embedBatchDetailed(texts: string[], options?: EmbedOptions): Promise<EmbedBatchItemResult[]> {
    return this.withOperation(() => this.manager.getLlamaCpp().embedBatchDetailed(texts, options));
  }

  async getEmbedModelIdentity(): Promise<EmbedModelIdentity> {
    return this.withOperation(() => this.manager.getLlamaCpp().getEmbedModelIdentity());
  }

  async expandQuery(
    query: string,
    options?: { context?: string; includeLexical?: boolean }
  ): Promise<Queryable[]> {
    return this.withOperation(() => this.manager.getLlamaCpp().expandQuery(query, options));
  }

  async rerank(
    query: string,
    documents: RerankDocument[],
    options?: RerankOptions
  ): Promise<RerankResult> {
    return this.withOperation(() => this.manager.getLlamaCpp().rerank(query, documents, options));
  }
}

// Per-instance session managers (#21): every LlamaCpp tracks its own active sessions/ops.
const sessionManagersByLlm = new WeakMap<LlamaCpp, LLMSessionManager>();

function getSessionManagerForLlm(llm: LlamaCpp): LLMSessionManager {
  let manager = sessionManagersByLlm.get(llm);
  if (!manager) {
    manager = new LLMSessionManager(llm);
    sessionManagersByLlm.set(llm, manager);
  }
  return manager;
}

/**
 * Execute a function with a scoped LLM session.
 * The session provides lifecycle guarantees - resources won't be disposed mid-operation.
 *
 * @example
 * ```typescript
 * await withLLMSession(async (session) => {
 *   const expanded = await session.expandQuery(query);
 *   const embeddings = await session.embedBatch(texts);
 *   const reranked = await session.rerank(query, docs);
 *   return reranked;
 * }, { maxDuration: 10 * 60 * 1000, name: 'querySearch' });
 * ```
 */
export async function withLLMSession<T>(
  fn: (session: ILLMSession) => Promise<T>,
  options?: LLMSessionOptions
): Promise<T> {
  const manager = getSessionManagerForLlm(getDefaultLlamaCpp());
  const session = new LLMSession(manager, options);

  try {
    return await fn(session);
  } finally {
    session.release();
  }
}

/**
 * Execute a function with a scoped LLM session using a specific LlamaCpp instance.
 * Unlike withLLMSession, this does not use the global singleton and tracks leases
 * directly on the given instance (#21).
 */
export async function withLLMSessionForLlm<T>(
  llm: LlamaCpp,
  fn: (session: ILLMSession) => Promise<T>,
  options?: LLMSessionOptions
): Promise<T> {
  const manager = getSessionManagerForLlm(llm);
  const session = new LLMSession(manager, options);

  try {
    return await fn(session);
  } finally {
    session.release();
  }
}

/**
 * Check if idle unload is safe (no active sessions or operations) for the given
 * LlamaCpp instance, or the default singleton if omitted (#21).
 */
export function canUnloadLLM(llm?: LlamaCpp): boolean {
  if (llm) return llm.canUnload();
  return defaultLlamaCpp ? defaultLlamaCpp.canUnload() : true;
}

// =============================================================================
// Darwin Metal exit-crash mitigation
// =============================================================================
//
// libggml-metal on macOS keeps allocated model memory wired via "residency
// sets" with a 180-second keep_alive timer (added in ggml-org/llama.cpp#11427).
// The process-static `std::vector<std::unique_ptr<ggml_metal_device>>`
// destructor fires during libc `exit()` → `__cxa_finalize_ranges` and asserts
// `[rsets->data count] == 0` — but the keep_alive hasn't expired, so the
// assertion fails and `ggml_abort` dumps a multi-kilobyte stack trace to
// stderr after the user-visible output. See ggml-org/llama.cpp#22593.
//
// No JS-side dispose call (`llama.dispose()`, `model.dispose()`, etc.) can
// prevent it: the static destructor runs after every JS-reachable cleanup,
// and `process.reallyExit` on Node calls libc `exit()` not `_exit()` (it
// does NOT skip C++ static destructors — verified in
// node/src/api/environment.cc).
//
// The actual fix is to disable residency sets via `GGML_METAL_NO_RESIDENCY=1`,
// which the CLI launcher and library loader set before Node loads the native binding. For QMD's
// short-lived CLI workflow this has no measurable cost (subsequent calls
// don't reuse the warm mapping). The functions below report whether that
// mitigation is in effect — kept here, in the module that depends on the
// underlying resource, so doctor can answer "is the protection active?"
// without reaching into env handling directly.
//
// Setting `QMD_METAL_KEEP_RESIDENCY=1` opts back into residency sets (with
// the visible-noise consequences). The legacy `QMD_DISABLE_DARWIN_SAFE_EXIT`
// env var is accepted as a no-op alias for back-compat; it had no effect on
// Node prior to this fix.

/**
 * Whether QMD's darwin Metal exit-crash mitigation is active in this process:
 *   true  → residency sets disabled, process exit completes silently
 *   false → either non-darwin, or `QMD_METAL_KEEP_RESIDENCY=1` overrode it,
 *           in which case the libggml-metal teardown assertion may fire
 */
export function isDarwinMetalMitigationActive(): boolean {
  if (process.platform !== "darwin") return false;
  if (process.env.QMD_METAL_KEEP_RESIDENCY === "1") return false;
  return process.env.GGML_METAL_NO_RESIDENCY === "1";
}

/**
 * Compatibility shim: previous releases installed a `process.on('exit')` hook
 * that tried to skip the C++ static destructor by calling `process.reallyExit`.
 * That mechanism didn't work on Node (Environment::Exit still calls libc
 * `exit()`), so it was replaced by `GGML_METAL_NO_RESIDENCY=1` from bin/qmd.
 * Kept as a no-op for code paths that still call it; safe to remove once no
 * production launcher predates the residency-set fix.
 */
export function installDarwinExitGuard(): void {
  // Intentional no-op. See isDarwinMetalMitigationActive() for the real check.
}

/** @deprecated Replaced by isDarwinMetalMitigationActive. */
export function isDarwinExitGuardInstalled(): boolean {
  return isDarwinMetalMitigationActive();
}

// =============================================================================
// Singleton for default LlamaCpp instance
// =============================================================================

let defaultLlamaCpp: LlamaCpp | null = null;

/**
 * Get the default LlamaCpp instance (creates one if needed). The LlamaCpp
 * constructor installs the darwin exit guard, so any code path that obtains
 * the singleton is protected.
 */
export function getDefaultLlamaCpp(): LlamaCpp {
  if (!defaultLlamaCpp) {
    defaultLlamaCpp = new LlamaCpp();
  }
  return defaultLlamaCpp;
}

/**
 * Set a custom default LlamaCpp instance (useful for testing). Setting a
 * non-null instance also ensures the darwin exit guard is installed — keeps
 * the invariant intact for test doubles that didn't go through the real
 * constructor.
 */
export function setDefaultLlamaCpp(llm: LlamaCpp | null): void {
  if (llm !== null) installDarwinExitGuard();
  defaultLlamaCpp = llm;
}

/**
 * Peek at the default LlamaCpp instance without instantiating one. Used by
 * doctor and lifecycle diagnostics.
 */
export function hasDefaultLlamaCpp(): boolean {
  return defaultLlamaCpp !== null;
}

/**
 * Dispose the default LlamaCpp instance if it exists.
 * Call this before process exit to prevent NAPI crashes.
 */
export async function disposeDefaultLlamaCpp(): Promise<void> {
  if (defaultLlamaCpp) {
    await defaultLlamaCpp.dispose();
    defaultLlamaCpp = null;
  }
}
