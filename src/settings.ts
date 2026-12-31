/**
 * settings.ts - Unified Settings Registry for QMD (P7).
 *
 * Resolution precedence for every setting:
 *   call option > store option > environment variable > default
 *
 * No arbitrary hardcoded ceilings: duration/limit settings explicitly support
 * `0 = unlimited` (or fail-fast for SQLite busy timeout).
 */

export type SqliteSynchronousMode = "OFF" | "NORMAL" | "FULL" | "EXTRA";
export type ChangeDetectionMode = "stat" | "hash";
type EmbedParallelismSetting = "auto" | number;
export type LlamaGpuSetting = "auto" | "metal" | "vulkan" | "cuda" | false;

export interface SettingValues {
  "embed.maxDurationMs": number;
  "embed.commitGroup": number;
  "embed.chunkRetries": number;
  "embed.parallelism": EmbedParallelismSetting;
  "embed.contextSize": number | undefined;
  "embed.cacheMaxEntries": number;
  "embed.idleContexts": number | undefined;
  "embed.vramPerContextMb": number | undefined;
  "embed.gpuReserveMb": number;
  "embed.gpuFraction": number;
  "embed.cudaParallel": boolean;
  "embed.maxDocsPerBatch": number | undefined;
  "embed.maxBatchMb": number | undefined;
  "embed.model": string | undefined;
  "rerank.model": string | undefined;
  "rerank.contextSize": number;
  "generate.model": string | undefined;
  "generate.expandContextSize": number;
  "sqlite.busyTimeoutMs": number;
  "sqlite.synchronous": SqliteSynchronousMode;
  "retrieval.denseScopeThreshold": number;
  "retrieval.suggestionBudget": number;
  "indexing.changeDetection": ChangeDetectionMode;
  "query.overallTimeoutMs": number;
  "llm.disabled": boolean;
  "llm.gpu": LlamaGpuSetting;
  "llm.forceCpu": boolean;
  "llm.metalKeepResidency": boolean;
  "llm.disableDarwinSafeExit": boolean;
  "paths.configDir": string | undefined;
  "paths.cacheDir": string | undefined;
  "paths.modelCacheDir": string | undefined;
  "paths.indexPath": string | undefined;
  "paths.skillsDir": string | undefined;
  "server.host": string;
  "server.allowedOrigins": string | undefined;
  "server.allowedHosts": string | undefined;
  "trust.localConfig": boolean;
  "trust.updateHooks": boolean;
  "cli.editorUri": string | undefined;
  "cli.doctorDeviceProbe": boolean;
  "cli.wrapperCapture": string | undefined;
}

export type SettingKey = keyof SettingValues;

export interface ResolveSettingOptions<T> {
  call?: T;
  store?: T;
  env?: NodeJS.ProcessEnv;
}

interface SettingDefinition<K extends SettingKey> {
  readonly key: K;
  readonly envVar: string;
  readonly aliases?: readonly string[];
  readonly defaultValue: SettingValues[K];
  readonly zeroMeansUnlimited?: boolean;
  readonly description: string;
  readonly parseEnv: (env: NodeJS.ProcessEnv) => SettingValues[K] | undefined;
}

const TRUTHY_BOOLS = new Set(["1", "true", "yes", "on"]);
const FALSY_BOOLS = new Set(["0", "false", "no", "off", "none", "disable", "disabled", "skip"]);
// Runtime GPU/CPU disable tokens matching resolveLlamaGpuMode() & `qmd doctor` (excludes "no"/"skip").
const GPU_DISABLED_TOKENS = new Set(["0", "false", "off", "none", "disable", "disabled"]);
const SQLITE_SYNC_MODES = new Set<SqliteSynchronousMode>(["OFF", "NORMAL", "FULL", "EXTRA"]);
const CHANGE_DETECTION_MODES = new Set<ChangeDetectionMode>(["stat", "hash"]);

function readFirstEnv(env: NodeJS.ProcessEnv, names: readonly string[]): string | undefined {
  for (const name of names) {
    const raw = env[name];
    if (raw !== undefined && raw.trim() !== "") {
      return raw.trim();
    }
  }
  return undefined;
}

function parseNonEmptyString(env: NodeJS.ProcessEnv, names: readonly string[]): string | undefined {
  return readFirstEnv(env, names);
}

function parseNonNegativeInt(env: NodeJS.ProcessEnv, names: readonly string[]): number | undefined {
  const raw = readFirstEnv(env, names);
  if (raw === undefined) return undefined;
  const parsed = Number(raw);
  if (!Number.isFinite(parsed) || !Number.isInteger(parsed) || parsed < 0) return undefined;
  return parsed;
}

function parsePositiveInt(env: NodeJS.ProcessEnv, names: readonly string[]): number | undefined {
  const parsed = parseNonNegativeInt(env, names);
  return parsed !== undefined && parsed >= 1 ? parsed : undefined;
}

function parseNonNegativeFloat(env: NodeJS.ProcessEnv, names: readonly string[]): number | undefined {
  const raw = readFirstEnv(env, names);
  if (raw === undefined) return undefined;
  const parsed = Number(raw);
  if (!Number.isFinite(parsed) || parsed < 0) return undefined;
  return parsed;
}

function parsePositiveFloat(env: NodeJS.ProcessEnv, names: readonly string[]): number | undefined {
  const parsed = parseNonNegativeFloat(env, names);
  return parsed !== undefined && parsed > 0 ? parsed : undefined;
}

function parseUnitFraction(env: NodeJS.ProcessEnv, names: readonly string[]): number | undefined {
  const parsed = parsePositiveFloat(env, names);
  if (parsed === undefined || parsed > 1) return undefined;
  return parsed;
}

function clampUnitInterval(value: number): number {
  return Math.min(1, Math.max(0, value));
}

function parseClampedUnitInterval(env: NodeJS.ProcessEnv, names: readonly string[]): number | undefined {
  const raw = readFirstEnv(env, names);
  if (raw === undefined) return undefined;
  const parsed = Number(raw);
  if (!Number.isFinite(parsed)) return undefined;
  return clampUnitInterval(parsed);
}

function parseChangeDetectionMode(
  env: NodeJS.ProcessEnv,
  names: readonly string[],
): ChangeDetectionMode | undefined {
  const raw = readFirstEnv(env, names);
  if (raw === undefined) return undefined;
  const normalized = raw.toLowerCase();
  if (CHANGE_DETECTION_MODES.has(normalized as ChangeDetectionMode)) {
    return normalized as ChangeDetectionMode;
  }
  return undefined;
}

function parseBooleanFlag(env: NodeJS.ProcessEnv, names: readonly string[]): boolean | undefined {
  const raw = readFirstEnv(env, names);
  if (raw === undefined) return undefined;
  const normalized = raw.toLowerCase();
  if (TRUTHY_BOOLS.has(normalized)) return true;
  if (FALSY_BOOLS.has(normalized)) return false;
  return undefined;
}

export function parseForceCpuValue(raw: string | undefined): boolean | undefined {
  const trimmed = raw?.trim();
  if (!trimmed) return undefined;
  return !GPU_DISABLED_TOKENS.has(trimmed.toLowerCase());
}

function parseStrictOneFlag(env: NodeJS.ProcessEnv, names: readonly string[]): boolean | undefined {
  const raw = readFirstEnv(env, names);
  if (raw === undefined) return undefined;
  return raw === "1";
}

export function parseParallelismValue(raw: string | undefined): EmbedParallelismSetting | undefined {
  const trimmed = raw?.trim();
  if (!trimmed) return undefined;
  if (trimmed.toLowerCase() === "auto") return "auto";
  const parsed = Number(trimmed);
  if (!Number.isInteger(parsed) || parsed < 1) return undefined;
  return parsed;
}

export function parseLlamaGpuValue(raw: string | undefined): LlamaGpuSetting | undefined {
  const trimmed = raw?.trim();
  if (!trimmed) return undefined;
  const normalized = trimmed.toLowerCase();
  if (GPU_DISABLED_TOKENS.has(normalized)) return false;
  if (normalized === "auto" || normalized === "metal" || normalized === "vulkan" || normalized === "cuda") {
    return normalized;
  }
  return undefined;
}

function parseSqliteSynchronous(
  env: NodeJS.ProcessEnv,
  names: readonly string[],
): SqliteSynchronousMode | undefined {
  const raw = readFirstEnv(env, names);
  if (raw === undefined) return undefined;
  const upper = raw.toUpperCase();
  if (SQLITE_SYNC_MODES.has(upper as SqliteSynchronousMode)) {
    return upper as SqliteSynchronousMode;
  }
  return undefined;
}

/**
 * Strict CI environment check (#22).
 * Only `CI=true` (case-insensitive) or `CI=1` counts as CI.
 * `CI=false`, `CI=0`, or unset NEVER disables LLM/embedding operations.
 */
export function isStrictCiEnv(env: NodeJS.ProcessEnv = process.env): boolean {
  const raw = env.CI?.trim().toLowerCase();
  return raw === "true" || raw === "1";
}

function defineSetting<K extends SettingKey>(def: SettingDefinition<K>): SettingDefinition<K> {
  return def;
}

export const DEFAULT_EMBED_MAX_DURATION_MS = 30 * 60_000;
const DEFAULT_EMBED_COMMIT_GROUP = 32;
const DEFAULT_EMBED_CHUNK_RETRIES = 3;
export const DEFAULT_EMBED_CONTEXT_SIZE = 2048;
export const DEFAULT_RERANK_CONTEXT_SIZE = 4096;
export const DEFAULT_EXPAND_CONTEXT_SIZE = 2048;
const DEFAULT_SQLITE_BUSY_TIMEOUT_MS = 120_000;
export const DEFAULT_DENSE_SCOPE_THRESHOLD = 0.35;
export const DEFAULT_SUGGESTION_BUDGET = 10_000;
const DEFAULT_QUERY_TIMEOUT_MS = 60_000;

const SETTINGS_REGISTRY: { readonly [K in SettingKey]: SettingDefinition<K> } = {
  "embed.maxDurationMs": defineSetting({
    key: "embed.maxDurationMs",
    envVar: "QMD_EMBED_MAX_DURATION_MS",
    defaultValue: DEFAULT_EMBED_MAX_DURATION_MS,
    zeroMeansUnlimited: true,
    description: "Maximum embedding session duration in ms (0 = unlimited).",
    parseEnv: (env) => parseNonNegativeInt(env, ["QMD_EMBED_MAX_DURATION_MS"]),
  }),
  "embed.commitGroup": defineSetting({
    key: "embed.commitGroup",
    envVar: "QMD_EMBED_COMMIT_GROUP",
    defaultValue: DEFAULT_EMBED_COMMIT_GROUP,
    description: "Number of chunks embedded per commit group.",
    parseEnv: (env) => parsePositiveInt(env, ["QMD_EMBED_COMMIT_GROUP"]),
  }),
  "embed.chunkRetries": defineSetting({
    key: "embed.chunkRetries",
    envVar: "QMD_EMBED_CHUNK_RETRIES",
    defaultValue: DEFAULT_EMBED_CHUNK_RETRIES,
    description: "Maximum retry attempts per failed chunk (0 = no retries).",
    parseEnv: (env) => parseNonNegativeInt(env, ["QMD_EMBED_CHUNK_RETRIES"]),
  }),
  "embed.parallelism": defineSetting({
    key: "embed.parallelism",
    envVar: "QMD_EMBED_PARALLELISM",
    defaultValue: "auto",
    description: "Embedding context pool parallelism ('auto' or positive integer).",
    parseEnv: (env) => parseParallelismValue(readFirstEnv(env, ["QMD_EMBED_PARALLELISM"])),
  }),
  "embed.contextSize": defineSetting({
    key: "embed.contextSize",
    envVar: "QMD_EMBED_CONTEXT_SIZE",
    defaultValue: undefined,
    description: "Optional override for embedding context window size in tokens.",
    parseEnv: (env) => parsePositiveInt(env, ["QMD_EMBED_CONTEXT_SIZE"]),
  }),
  "embed.cacheMaxEntries": defineSetting({
    key: "embed.cacheMaxEntries",
    envVar: "QMD_EMBED_CACHE_MAX_ENTRIES",
    defaultValue: 0,
    zeroMeansUnlimited: true,
    description: "Maximum in-memory embedding cache entries (0 = unlimited).",
    parseEnv: (env) => parseNonNegativeInt(env, ["QMD_EMBED_CACHE_MAX_ENTRIES"]),
  }),
  "embed.idleContexts": defineSetting({
    key: "embed.idleContexts",
    envVar: "QMD_EMBED_IDLE_CONTEXTS",
    defaultValue: undefined,
    description: "Optional number of idle embedding contexts to retain after batches.",
    parseEnv: (env) => parsePositiveInt(env, ["QMD_EMBED_IDLE_CONTEXTS"]),
  }),
  "embed.vramPerContextMb": defineSetting({
    key: "embed.vramPerContextMb",
    envVar: "QMD_EMBED_VRAM_PER_CONTEXT_MB",
    defaultValue: undefined,
    description: "Optional explicit VRAM estimate per embedding context in MB.",
    parseEnv: (env) => parsePositiveFloat(env, ["QMD_EMBED_VRAM_PER_CONTEXT_MB"]),
  }),
  "embed.gpuReserveMb": defineSetting({
    key: "embed.gpuReserveMb",
    envVar: "QMD_EMBED_GPU_RESERVE_MB",
    defaultValue: 1000,
    description: "VRAM reserve in MB kept free when sizing the embedding context pool.",
    parseEnv: (env) => parseNonNegativeFloat(env, ["QMD_EMBED_GPU_RESERVE_MB"]),
  }),
  "embed.gpuFraction": defineSetting({
    key: "embed.gpuFraction",
    envVar: "QMD_EMBED_GPU_FRACTION",
    defaultValue: 0.25,
    description: "Fraction of usable free VRAM (0, 1] allocated to embedding contexts.",
    parseEnv: (env) => parseUnitFraction(env, ["QMD_EMBED_GPU_FRACTION"]),
  }),
  "embed.cudaParallel": defineSetting({
    key: "embed.cudaParallel",
    envVar: "QMD_EMBED_CUDA_PARALLEL",
    defaultValue: false,
    description: "Opt into parallel CUDA embedding contexts on Windows.",
    parseEnv: (env) => parseBooleanFlag(env, ["QMD_EMBED_CUDA_PARALLEL"]),
  }),
  "embed.maxDocsPerBatch": defineSetting({
    key: "embed.maxDocsPerBatch",
    envVar: "QMD_EMBED_MAX_DOCS_PER_BATCH",
    defaultValue: undefined,
    zeroMeansUnlimited: true,
    description: "Optional maximum documents per embedding batch (0 = unlimited).",
    parseEnv: (env) => parseNonNegativeInt(env, ["QMD_EMBED_MAX_DOCS_PER_BATCH"]),
  }),
  "embed.maxBatchMb": defineSetting({
    key: "embed.maxBatchMb",
    envVar: "QMD_EMBED_MAX_BATCH_MB",
    defaultValue: undefined,
    zeroMeansUnlimited: true,
    description: "Optional maximum megabytes per embedding batch (0 = unlimited).",
    parseEnv: (env) => parseNonNegativeFloat(env, ["QMD_EMBED_MAX_BATCH_MB"]),
  }),
  "embed.model": defineSetting({
    key: "embed.model",
    envVar: "QMD_EMBED_MODEL",
    defaultValue: undefined,
    description: "Embedding model URI or local GGUF path.",
    parseEnv: (env) => parseNonEmptyString(env, ["QMD_EMBED_MODEL"]),
  }),
  "rerank.model": defineSetting({
    key: "rerank.model",
    envVar: "QMD_RERANK_MODEL",
    defaultValue: undefined,
    description: "Reranking model URI or local GGUF path.",
    parseEnv: (env) => parseNonEmptyString(env, ["QMD_RERANK_MODEL"]),
  }),
  "rerank.contextSize": defineSetting({
    key: "rerank.contextSize",
    envVar: "QMD_RERANK_CONTEXT_SIZE",
    defaultValue: DEFAULT_RERANK_CONTEXT_SIZE,
    description: "Reranking context window size in tokens.",
    parseEnv: (env) => parsePositiveInt(env, ["QMD_RERANK_CONTEXT_SIZE"]),
  }),
  "generate.model": defineSetting({
    key: "generate.model",
    envVar: "QMD_GENERATE_MODEL",
    defaultValue: undefined,
    description: "Query expansion / generation model URI or local GGUF path.",
    parseEnv: (env) => parseNonEmptyString(env, ["QMD_GENERATE_MODEL"]),
  }),
  "generate.expandContextSize": defineSetting({
    key: "generate.expandContextSize",
    envVar: "QMD_EXPAND_CONTEXT_SIZE",
    defaultValue: DEFAULT_EXPAND_CONTEXT_SIZE,
    description: "Query expansion context window size in tokens.",
    parseEnv: (env) => parsePositiveInt(env, ["QMD_EXPAND_CONTEXT_SIZE"]),
  }),
  "sqlite.busyTimeoutMs": defineSetting({
    key: "sqlite.busyTimeoutMs",
    envVar: "QMD_SQLITE_BUSY_TIMEOUT_MS",
    aliases: ["QMD_SQLITE_BUSY_TIMEOUT"],
    defaultValue: DEFAULT_SQLITE_BUSY_TIMEOUT_MS,
    description: "SQLite PRAGMA busy_timeout in ms (0 = fail-fast).",
    parseEnv: (env) => parseNonNegativeInt(env, ["QMD_SQLITE_BUSY_TIMEOUT_MS", "QMD_SQLITE_BUSY_TIMEOUT"]),
  }),
  "sqlite.synchronous": defineSetting({
    key: "sqlite.synchronous",
    envVar: "QMD_SQLITE_SYNCHRONOUS",
    defaultValue: "NORMAL",
    description: "SQLite PRAGMA synchronous mode (OFF, NORMAL, FULL, EXTRA).",
    parseEnv: (env) => parseSqliteSynchronous(env, ["QMD_SQLITE_SYNCHRONOUS"]),
  }),
  "retrieval.denseScopeThreshold": defineSetting({
    key: "retrieval.denseScopeThreshold",
    envVar: "QMD_DENSE_SCOPE_THRESHOLD",
    defaultValue: DEFAULT_DENSE_SCOPE_THRESHOLD,
    description: "Eligible indexed doc fraction [0, 1] above which unfiltered KNN + post-filter beats scoped IN KNN.",
    parseEnv: (env) => parseClampedUnitInterval(env, ["QMD_DENSE_SCOPE_THRESHOLD"]),
  }),
  "retrieval.suggestionBudget": defineSetting({
    key: "retrieval.suggestionBudget",
    envVar: "QMD_SUGGESTION_BUDGET",
    defaultValue: DEFAULT_SUGGESTION_BUDGET,
    zeroMeansUnlimited: true,
    description: "Maximum candidate paths scanned for Levenshtein suggestions on missing get (0 = unlimited).",
    parseEnv: (env) => parseNonNegativeInt(env, ["QMD_SUGGESTION_BUDGET"]),
  }),
  "indexing.changeDetection": defineSetting({
    key: "indexing.changeDetection",
    envVar: "QMD_CHANGE_DETECTION",
    defaultValue: "stat",
    description: "Filesystem change detection strategy during indexing ('stat' or 'hash').",
    parseEnv: (env) => parseChangeDetectionMode(env, ["QMD_CHANGE_DETECTION"]),
  }),
  "query.overallTimeoutMs": defineSetting({
    key: "query.overallTimeoutMs",
    envVar: "QMD_QUERY_TIMEOUT_MS",
    defaultValue: DEFAULT_QUERY_TIMEOUT_MS,
    zeroMeansUnlimited: true,
    description: "Overall query execution timeout in ms (0 = unlimited).",
    parseEnv: (env) => parseNonNegativeInt(env, ["QMD_QUERY_TIMEOUT_MS"]),
  }),
  "llm.disabled": defineSetting({
    key: "llm.disabled",
    envVar: "QMD_DISABLE_LLM",
    defaultValue: false,
    description: "Disable local LLM inference (falls back to strict CI=true|1).",
    parseEnv: (env) => {
      const explicit = parseBooleanFlag(env, ["QMD_DISABLE_LLM"]);
      if (explicit !== undefined) return explicit;
      return isStrictCiEnv(env) ? true : undefined;
    },
  }),
  "llm.gpu": defineSetting({
    key: "llm.gpu",
    envVar: "QMD_LLAMA_GPU",
    defaultValue: "auto",
    description: "Preferred llama.cpp GPU backend (auto, metal, vulkan, cuda, or false).",
    parseEnv: (env) => parseLlamaGpuValue(readFirstEnv(env, ["QMD_LLAMA_GPU"])),
  }),
  "llm.forceCpu": defineSetting({
    key: "llm.forceCpu",
    envVar: "QMD_FORCE_CPU",
    defaultValue: false,
    description: "Force CPU execution without GPU backend probing.",
    parseEnv: (env) => parseForceCpuValue(readFirstEnv(env, ["QMD_FORCE_CPU"])),
  }),
  "llm.metalKeepResidency": defineSetting({
    key: "llm.metalKeepResidency",
    envVar: "QMD_METAL_KEEP_RESIDENCY",
    defaultValue: false,
    description: "Keep Metal residency sets enabled on macOS (opt out of GGML_METAL_NO_RESIDENCY).",
    parseEnv: (env) => parseStrictOneFlag(env, ["QMD_METAL_KEEP_RESIDENCY"]),
  }),
  "llm.disableDarwinSafeExit": defineSetting({
    key: "llm.disableDarwinSafeExit",
    envVar: "QMD_DISABLE_DARWIN_SAFE_EXIT",
    defaultValue: false,
    description: "Legacy no-op alias retained for backward compatibility.",
    parseEnv: (env) => parseBooleanFlag(env, ["QMD_DISABLE_DARWIN_SAFE_EXIT"]),
  }),
  "paths.configDir": defineSetting({
    key: "paths.configDir",
    envVar: "QMD_CONFIG_DIR",
    defaultValue: undefined,
    description: "Override QMD configuration directory.",
    parseEnv: (env) => parseNonEmptyString(env, ["QMD_CONFIG_DIR"]),
  }),
  "paths.cacheDir": defineSetting({
    key: "paths.cacheDir",
    envVar: "QMD_CACHE_DIR",
    defaultValue: undefined,
    description: "Override QMD cache directory.",
    parseEnv: (env) => parseNonEmptyString(env, ["QMD_CACHE_DIR"]),
  }),
  "paths.modelCacheDir": defineSetting({
    key: "paths.modelCacheDir",
    envVar: "QMD_MODEL_CACHE_DIR",
    defaultValue: undefined,
    description: "Override QMD GGUF model cache directory.",
    parseEnv: (env) => parseNonEmptyString(env, ["QMD_MODEL_CACHE_DIR"]),
  }),
  "paths.indexPath": defineSetting({
    key: "paths.indexPath",
    envVar: "QMD_INDEX_PATH",
    defaultValue: undefined,
    description: "Override default SQLite index database path.",
    parseEnv: (env) => parseNonEmptyString(env, ["QMD_INDEX_PATH"]),
  }),
  "paths.skillsDir": defineSetting({
    key: "paths.skillsDir",
    envVar: "QMD_SKILLS_DIR",
    defaultValue: undefined,
    description: "Override directory containing bundled QMD skill files.",
    parseEnv: (env) => parseNonEmptyString(env, ["QMD_SKILLS_DIR"]),
  }),
  "server.host": defineSetting({
    key: "server.host",
    envVar: "QMD_HOST",
    defaultValue: "localhost",
    description: "Bind host for HTTP MCP server.",
    parseEnv: (env) => parseNonEmptyString(env, ["QMD_HOST"]),
  }),
  "server.allowedOrigins": defineSetting({
    key: "server.allowedOrigins",
    envVar: "QMD_ALLOWED_ORIGINS",
    defaultValue: undefined,
    description: "Comma-separated allowed HTTP origins for MCP server.",
    parseEnv: (env) => parseNonEmptyString(env, ["QMD_ALLOWED_ORIGINS"]),
  }),
  "server.allowedHosts": defineSetting({
    key: "server.allowedHosts",
    envVar: "QMD_ALLOWED_HOSTS",
    defaultValue: undefined,
    description: "Comma-separated allowed HTTP Host headers for MCP server.",
    parseEnv: (env) => parseNonEmptyString(env, ["QMD_ALLOWED_HOSTS"]),
  }),
  "trust.localConfig": defineSetting({
    key: "trust.localConfig",
    envVar: "QMD_TRUST_LOCAL_CONFIG",
    defaultValue: false,
    description: "Opt into trusting project-local .qmd/index.yml configuration.",
    parseEnv: (env) => parseBooleanFlag(env, ["QMD_TRUST_LOCAL_CONFIG"]),
  }),
  "trust.updateHooks": defineSetting({
    key: "trust.updateHooks",
    envVar: "QMD_TRUST_UPDATE_HOOKS",
    defaultValue: false,
    description: "Opt into running collection update shell hooks unattended.",
    parseEnv: (env) => parseBooleanFlag(env, ["QMD_TRUST_UPDATE_HOOKS"]),
  }),
  "cli.editorUri": defineSetting({
    key: "cli.editorUri",
    envVar: "QMD_EDITOR_URI",
    defaultValue: undefined,
    description: "Hyperlink template for clickable file paths in CLI output.",
    parseEnv: (env) => parseNonEmptyString(env, ["QMD_EDITOR_URI"]),
  }),
  "cli.doctorDeviceProbe": defineSetting({
    key: "cli.doctorDeviceProbe",
    envVar: "QMD_DOCTOR_DEVICE_PROBE",
    aliases: ["QMD_STATUS_DEVICE_PROBE"],
    defaultValue: true,
    description: "Enable or skip native GPU/device probing during `qmd doctor`.",
    parseEnv: (env) => parseBooleanFlag(env, ["QMD_DOCTOR_DEVICE_PROBE", "QMD_STATUS_DEVICE_PROBE"]),
  }),
  "cli.wrapperCapture": defineSetting({
    key: "cli.wrapperCapture",
    envVar: "QMD_WRAPPER_CAPTURE",
    defaultValue: undefined,
    description: "Internal test capture hook used by the CLI launcher wrapper.",
    parseEnv: (env) => parseNonEmptyString(env, ["QMD_WRAPPER_CAPTURE"]),
  }),
};

function collectRegisteredEnvVars(): ReadonlySet<string> {
  const vars = new Set<string>();
  for (const def of Object.values(SETTINGS_REGISTRY)) {
    vars.add(def.envVar);
    if (def.aliases) {
      for (const alias of def.aliases) {
        vars.add(alias);
      }
    }
  }
  return vars;
}

/**
 * Exhaustive set of every registered `QMD_*` environment variable name (including aliases).
 * Enforced by the `anti-slop/no-unregistered-qmd-env` lint rule and unit tests.
 */
export const REGISTERED_QMD_ENV_VARS: ReadonlySet<string> = collectRegisteredEnvVars();

/**
 * Resolve a registered setting in priority order:
 *   call option > store option > environment variable > default
 */
export function resolveSetting<K extends SettingKey>(
  key: K,
  options: ResolveSettingOptions<SettingValues[K]> = {},
): SettingValues[K] {
  if (options.call !== undefined) return options.call;
  if (options.store !== undefined) return options.store;
  const def = SETTINGS_REGISTRY[key];
  const envValue = def.parseEnv(options.env ?? process.env);
  if (envValue !== undefined) return envValue;
  return def.defaultValue;
}

export function isLlmDisabled(options: ResolveSettingOptions<boolean> = {}): boolean {
  return resolveSetting("llm.disabled", options);
}

export function resolveEmbedMaxDurationMs(options: ResolveSettingOptions<number> = {}): number {
  return resolveSetting("embed.maxDurationMs", options);
}

export function resolveEmbedCommitGroup(options: ResolveSettingOptions<number> = {}): number {
  return resolveSetting("embed.commitGroup", options);
}

export function resolveEmbedChunkRetries(options: ResolveSettingOptions<number> = {}): number {
  return resolveSetting("embed.chunkRetries", options);
}

export function resolveSqliteBusyTimeoutMs(options: ResolveSettingOptions<number> = {}): number {
  return resolveSetting("sqlite.busyTimeoutMs", options);
}

export function resolveSqliteSynchronous(
  options: ResolveSettingOptions<SqliteSynchronousMode> = {},
): SqliteSynchronousMode {
  return resolveSetting("sqlite.synchronous", options);
}

export function resolveDenseScopeThreshold(options: ResolveSettingOptions<number> = {}): number {
  const value = resolveSetting("retrieval.denseScopeThreshold", options);
  return Number.isFinite(value) ? clampUnitInterval(value) : DEFAULT_DENSE_SCOPE_THRESHOLD;
}

export function resolveChangeDetection(
  options: ResolveSettingOptions<ChangeDetectionMode> = {},
): ChangeDetectionMode {
  return resolveSetting("indexing.changeDetection", options);
}

export function resolveSuggestionBudget(options: ResolveSettingOptions<number> = {}): number {
  return resolveSetting("retrieval.suggestionBudget", options);
}

export function resolveQueryTimeoutMs(options: ResolveSettingOptions<number> = {}): number {
  return resolveSetting("query.overallTimeoutMs", options);
}
