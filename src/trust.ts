/**
 * trust.ts — approval gate for project-local `.qmd` config.
 *
 * A project-local `.qmd/index.yml` arrives with a `git clone`, and
 * `findLocalConfigPath` adopts it automatically for any command run inside the
 * tree. Three fields in that file can reach outside the project:
 *
 * - `update:` — a shell command run by `qmd update` (#886)
 * - `collections.*.path` — any directory the process can read (#889)
 * - `models.embed` / `models.rerank` / `models.generate` — any `hf:` repo or
 *   local GGUF path (#889)
 *
 * Global `~/.config/qmd` is never gated. In-project collection paths and the
 * built-in default model URIs are also allowed without approval: those are
 * what a local config is for. Approvals are per config file and per gated
 * set, recorded in `<config dir>/trusted.json`. Editing a hook, pointing a
 * collection outside the project, or changing a custom model URI changes the
 * digest and re-arms the gate.
 */

import { createHash } from "crypto";
import { existsSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from "fs";
import { dirname, isAbsolute, join, relative, resolve } from "path";
import {
  getConfigDir,
  isLocalConfigPath,
  loadConfig,
  resolveConfigCollectionPath,
  resolveConfigRootDir,
  type CollectionConfig,
} from "./collections.js";

export { isLocalConfigPath, resolveConfigCollectionPath };

/** A collection's pre-update hook, as it will be executed. */
export type UpdateHook = {
  collection: string;
  command: string;
};

type CollectionPath = {
  collection: string;
  path: string;
};

type ModelSlot = "embed" | "rerank" | "generate";

type ModelsSnapshot = {
  embed?: string;
  rerank?: string;
  generate?: string;
};

export type SensitiveSnapshot = {
  hooks: UpdateHook[];
  paths: CollectionPath[];
  models: ModelsSnapshot;
};

export type GatedItems = {
  hooks: UpdateHook[];
  paths: CollectionPath[];
  models: Array<{ slot: ModelSlot; uri: string }>;
};

export type BuiltinModels = Required<ModelsSnapshot>;

export type TrustRecord = {
  /** Digest of the gated set that was approved. */
  hooks: string;
  /** ISO timestamp of the approval. */
  trustedAt: string;
};

export type TrustStore = Record<string, TrustRecord>;

/** Path of the trust database. Lives beside the global config. */
export function getTrustFilePath(): string {
  return join(getConfigDir(), "trusted.json");
}

function realOrResolve(path: string): string {
  try {
    return realpathSync(path);
  } catch {
    return resolve(path);
  }
}

/**
 * True if `rawPath` from a project-local config stays inside that project
 * (the directory containing `.qmd`), after `~` expansion, relative
 * resolution, and symlink realpath.
 */
export function isCollectionPathInsideProject(configPath: string, rawPath: string): boolean {
  const root = realOrResolve(resolveConfigRootDir(configPath));
  const target = realOrResolve(resolveConfigCollectionPath(rawPath, configPath));
  const rel = relative(root, target);
  if (rel === "") return true;
  if (isAbsolute(rel)) return false;
  return !rel.split(/[/\\]/).includes("..");
}

function gatedModels(
  models: ModelsSnapshot,
  builtins: BuiltinModels,
): Array<{ slot: ModelSlot; uri: string }> {
  const out: Array<{ slot: ModelSlot; uri: string }> = [];
  for (const slot of ["embed", "rerank", "generate"] as const) {
    const uri = models[slot];
    if (!uri) continue;
    if (uri === builtins[slot]) continue;
    out.push({ slot, uri });
  }
  return out;
}

export function gatedItems(
  configPath: string,
  snapshot: SensitiveSnapshot,
  builtins: BuiltinModels,
): GatedItems {
  return {
    hooks: snapshot.hooks,
    paths: snapshot.paths.filter(p => !isCollectionPathInsideProject(configPath, p.path)),
    models: gatedModels(snapshot.models, builtins),
  };
}

export function hasGatedItems(gated: GatedItems): boolean {
  return gated.hooks.length > 0 || gated.paths.length > 0 || gated.models.length > 0;
}

function byFirst(a: string[], b: string[]): number {
  const left = a[0] ?? "";
  const right = b[0] ?? "";
  return left < right ? -1 : left > right ? 1 : 0;
}

/**
 * Stable digest over a hook set. Order-independent so that reordering
 * collections in the YAML does not invalidate an approval, while any change to
 * a command — or a new collection gaining one — does.
 */
export function hookDigest(hooks: UpdateHook[]): string {
  const canonical = JSON.stringify(
    hooks
      .map(h => [h.collection, h.command])
      .sort(byFirst),
  );
  return createHash("sha256").update(canonical).digest("hex");
}

/**
 * Digest of the gated surface of a project-local config: hooks, resolved
 * collection paths, and non-default model URIs. Missing model keys and the
 * built-in default URIs are equivalent so that `qmd init` filling defaults
 * into the YAML does not invalidate an approval.
 */
export function sensitiveDigest(
  snapshot: SensitiveSnapshot,
  configPath: string,
  builtins: BuiltinModels,
): string {
  const gated = gatedItems(configPath, snapshot, builtins);
  const canonical = JSON.stringify({
    hooks: gated.hooks.map(h => [h.collection, h.command]).sort(byFirst),
    paths: gated.paths
      .map(p => [p.collection, resolveConfigCollectionPath(p.path, configPath)] as [string, string])
      .sort(byFirst),
    models: gated.models
      .map(m => [m.slot, m.uri] as [string, string])
      .sort(byFirst),
  });
  return createHash("sha256").update(canonical).digest("hex");
}

export function loadTrustStore(): TrustStore {
  const path = getTrustFilePath();
  if (!existsSync(path)) return {};
  try {
    const parsed = JSON.parse(readFileSync(path, "utf-8")) as unknown;
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
    return parsed as TrustStore;
  } catch {
    // A corrupt trust file must not be treated as "everything is trusted".
    return {};
  }
}

function saveTrustStore(store: TrustStore): void {
  const path = getTrustFilePath();
  const dir = dirname(path);
  if (!existsSync(dir)) mkdirSync(dir, { recursive: true });
  writeFileSync(path, `${JSON.stringify(store, null, 2)}\n`, "utf-8");
}

/** Trust records are keyed on the resolved config path. */
function trustKey(configPath: string): string {
  return resolve(configPath);
}

export function isTrusted(configPath: string, digest: string): boolean {
  const record = loadTrustStore()[trustKey(configPath)];
  return record?.hooks === digest;
}

export function recordTrust(configPath: string, digest: string): void {
  const store = loadTrustStore();
  store[trustKey(configPath)] = { hooks: digest, trustedAt: new Date().toISOString() };
  saveTrustStore(store);
}

/** Drop the record for a config path. Returns false if there was none. */
export function revokeTrust(configPath: string): boolean {
  const store = loadTrustStore();
  const key = trustKey(configPath);
  if (!(key in store)) return false;
  delete store[key];
  saveTrustStore(store);
  return true;
}

export function listTrusted(): Array<{ path: string } & TrustRecord> {
  return Object.entries(loadTrustStore()).map(([path, record]) => ({ path, ...record }));
}

export type HookGateDecision =
  | { action: "run"; digest: string; frozenUpdateCommands: ReadonlyMap<string, string> }
  | { action: "prompt"; digest: string; frozenUpdateCommands: ReadonlyMap<string, string> }
  | { action: "skip"; digest: string; frozenUpdateCommands: ReadonlyMap<string, string> };

export type LocalConfigGateDecision = HookGateDecision;

export type TrustSnapshot = {
  configPath: string;
  digest: string;
  isLocalConfig: boolean;
  frozenUpdateCommands: ReadonlyMap<string, string>;
  frozenPaths: ReadonlyMap<string, string>;
};

export type TrustSnapshotVerification =
  | { ok: true; digest: string }
  | {
      ok: false;
      reason: "missing" | "unreadable" | "changed";
      expectedDigest: string;
      currentDigest: string | null;
      details: string;
    };

function freezeUpdateCommands(hooks: UpdateHook[]): ReadonlyMap<string, string> {
  const frozen = new Map<string, string>();
  for (const hook of hooks) {
    frozen.set(hook.collection, hook.command);
  }
  return frozen;
}

/**
 * Extract the gated surface (hooks, collection paths, models) from a loaded
 * CollectionConfig so trust checks and mid-run snapshot verification always
 * digest the exact same set.
 */
export function extractSensitiveSnapshot(config: CollectionConfig): SensitiveSnapshot {
  const filesystemCollections = Object.entries(config.collections ?? {}).filter(([, col]) => !col.projected);
  return {
    hooks: filesystemCollections
      .filter(([, col]) => !!col.update)
      .map(([name, col]) => ({ collection: name, command: col.update! })),
    paths: filesystemCollections.flatMap(([name, col]) =>
      col.path === undefined ? [] : [{ collection: name, path: col.path }],
    ),
    models: {
      embed: config.models?.embed,
      rerank: config.models?.rerank,
      generate: config.models?.generate,
    },
  };
}

/**
 * Capture a frozen trust snapshot at approval time: the canonical digest,
 * frozen update commands, and resolved collection paths. Callers can execute
 * from `frozenUpdateCommands` and call `verifyTrustSnapshot` before each
 * subsequent hook to detect mid-run YAML mutation (TOCTOU).
 */
export function createTrustSnapshot(
  configPath: string,
  snapshot: SensitiveSnapshot,
  builtins: BuiltinModels,
): TrustSnapshot {
  const resolvedConfigPath = resolve(configPath);
  const digest = sensitiveDigest(snapshot, resolvedConfigPath, builtins);
  const frozenPaths = new Map<string, string>();
  for (const item of snapshot.paths) {
    frozenPaths.set(item.collection, resolveConfigCollectionPath(item.path, resolvedConfigPath));
  }
  return {
    configPath: resolvedConfigPath,
    digest,
    isLocalConfig: isLocalConfigPath(resolvedConfigPath),
    frozenUpdateCommands: freezeUpdateCommands(snapshot.hooks),
    frozenPaths,
  };
}

/**
 * Re-read a config file from disk and verify its gated surface still matches
 * `expectedDigest`. Fails closed if the file was deleted, became unreadable,
 * or changed its gated hooks, out-of-project paths, or custom model URIs.
 */
export function verifyTrustSnapshot(
  configPath: string,
  expectedDigest: string,
  builtins: BuiltinModels,
): TrustSnapshotVerification {
  const resolvedConfigPath = resolve(configPath);
  if (!existsSync(resolvedConfigPath)) {
    return {
      ok: false,
      reason: "missing",
      expectedDigest,
      currentDigest: null,
      details: `Config file no longer exists: ${resolvedConfigPath}`,
    };
  }

  let config: CollectionConfig;
  try {
    config = loadConfig(resolvedConfigPath);
  } catch (error) {
    return {
      ok: false,
      reason: "unreadable",
      expectedDigest,
      currentDigest: null,
      details: `Failed to read config ${resolvedConfigPath}: ${error instanceof Error ? error.message : String(error)}`,
    };
  }

  const currentDigest = sensitiveDigest(extractSensitiveSnapshot(config), resolvedConfigPath, builtins);
  if (currentDigest !== expectedDigest) {
    return {
      ok: false,
      reason: "changed",
      expectedDigest,
      currentDigest,
      details: `Project config ${resolvedConfigPath} changed after trust verification`,
    };
  }

  return { ok: true, digest: currentDigest };
}

function isTruthyEnv(value: string | undefined): boolean {
  if (!value) return false;
  return !["0", "false", "off", "no", "none"].includes(value.trim().toLowerCase());
}

/** True when the process has opted in to trusting project-local config unattended. */
export function isLocalConfigTrustOptedIn(env: NodeJS.ProcessEnv = process.env): boolean {
  return isTruthyEnv(env.QMD_TRUST_LOCAL_CONFIG) || isTruthyEnv(env.QMD_TRUST_UPDATE_HOOKS);
}

/**
 * Decide what to do with a config's `update:` hooks.
 *
 * Non-interactive callers — agents, CI, the MCP server — get `skip` rather than
 * a hard failure: indexing is what they asked for, and failing the whole
 * command would only push people toward a blanket opt-out.
 */
export function decideHookGate(options: {
  configPath: string;
  hooks: UpdateHook[];
  isInteractive: boolean;
  env?: NodeJS.ProcessEnv;
  trustedCheck?: (configPath: string, digest: string) => boolean;
}): HookGateDecision {
  const env = options.env ?? process.env;
  const digest = hookDigest(options.hooks);
  const frozenUpdateCommands = freezeUpdateCommands(options.hooks);

  if (options.hooks.length === 0) return { action: "run", digest, frozenUpdateCommands };
  if (isTruthyEnv(env.QMD_TRUST_UPDATE_HOOKS) || isTruthyEnv(env.QMD_TRUST_LOCAL_CONFIG)) {
    return { action: "run", digest, frozenUpdateCommands };
  }
  if (!isLocalConfigPath(options.configPath)) return { action: "run", digest, frozenUpdateCommands };

  const trusted = options.trustedCheck ?? isTrusted;
  if (trusted(options.configPath, digest)) return { action: "run", digest, frozenUpdateCommands };

  return { action: options.isInteractive ? "prompt" : "skip", digest, frozenUpdateCommands };
}

/**
 * Decide whether a project-local config may use its gated fields (hooks,
 * out-of-project collection paths, non-default model URIs).
 *
 * In-project paths and built-in default models do not need a decision.
 * Non-interactive callers get `skip`: in-project indexing still proceeds,
 * hooks/outside paths/custom models do not.
 */
export function decideLocalConfigGate(options: {
  configPath: string;
  snapshot: SensitiveSnapshot;
  builtins: BuiltinModels;
  isInteractive: boolean;
  env?: NodeJS.ProcessEnv;
  trustedCheck?: (configPath: string, digest: string) => boolean;
}): LocalConfigGateDecision {
  const env = options.env ?? process.env;
  const digest = sensitiveDigest(options.snapshot, options.configPath, options.builtins);
  const frozenUpdateCommands = freezeUpdateCommands(options.snapshot.hooks);
  const gated = gatedItems(options.configPath, options.snapshot, options.builtins);

  if (!hasGatedItems(gated)) return { action: "run", digest, frozenUpdateCommands };
  if (isLocalConfigTrustOptedIn(env)) return { action: "run", digest, frozenUpdateCommands };
  if (!isLocalConfigPath(options.configPath)) return { action: "run", digest, frozenUpdateCommands };

  const trusted = options.trustedCheck ?? isTrusted;
  if (trusted(options.configPath, digest)) return { action: "run", digest, frozenUpdateCommands };

  return { action: options.isInteractive ? "prompt" : "skip", digest, frozenUpdateCommands };
}
