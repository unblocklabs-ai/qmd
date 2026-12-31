/**
 * Collections configuration management
 *
 * This module manages the YAML-based collection configuration at ~/.config/qmd/index.yml.
 * Collections define which directories to index and their associated contexts.
 */

import { existsSync, mkdirSync, readFileSync, writeFileSync } from "fs";
import { basename, dirname, isAbsolute, join, resolve } from "path";
import { qmdHomedir } from "./paths.js";
import YAML from "yaml";

// ============================================================================
// Types
// ============================================================================

/**
 * Context definitions for a collection
 * Key is path prefix (e.g., "/", "/2024", "/Board of Directors")
 * Value is the context description
 */
export type ContextMap = Record<string, string>;

/**
 * A single collection configuration
 */
export interface Collection {
  path: string;              // Absolute path to index
  pattern: string;           // Glob pattern (e.g., "**/*.md")
  projected?: boolean;       // Maintained by the application, not a filesystem scan
  ignore?: string[];         // Glob patterns to exclude (e.g., ["Sessions/**"])
  context?: ContextMap;      // Optional context definitions
  update?: string;           // Optional bash command to run during qmd update
  includeByDefault?: boolean; // Include in queries by default (default: true)
}

type CollectionInput = Omit<Collection, "path" | "pattern" | "projected"> & (
  | { projected: true; path?: string; pattern?: string }
  | { projected?: boolean; path: string; pattern?: string }
);

/**
 * Model configuration for embedding, reranking, and generation
 */
export interface ModelsConfig {
  embed?: string;
  rerank?: string;
  generate?: string;
}

/**
 * The complete configuration file structure
 */
export interface CollectionConfig {
  global_context?: string;                    // Context applied to all collections
  editor_uri?: string;                        // Editor URI template for terminal hyperlinks
  editor_uri_template?: string;               // Alias for editor_uri
  editorUri?: string;                         // camelCase alias for editor_uri
  "editor-uri"?: string;                      // kebab-case alias for editor_uri
  collections: Record<string, CollectionInput>; // Collection name -> config
  models?: ModelsConfig;
}

/**
 * Collection with its name (for return values)
 */
export interface NamedCollection extends Collection {
  name: string;
}

// ============================================================================
// Configuration paths
// ============================================================================

// Current index name (default: "index")
let currentIndexName: string = "index";

// CLI config source. SDK stores use explicit, per-store config access.
let configSource: { type: 'file'; path?: string } | { type: 'inline'; config: CollectionConfig } = { type: 'file' };

/**
 * Set the config source for SDK mode.
 * - File path: load/save from a specific YAML file
 * - Inline config: use an in-memory CollectionConfig (saveConfig updates in place, no file I/O)
 * - undefined: reset to default file-based config
 */
export function setConfigSource(source?: { configPath?: string; config?: CollectionConfig }): void {
  if (!source) {
    configSource = { type: 'file' };
    return;
  }
  if (source.config) {
    // Ensure collections object exists
    if (!source.config.collections) {
      source.config.collections = {};
    }
    configSource = { type: 'inline', config: source.config };
  } else if (source.configPath) {
    configSource = { type: 'file', path: resolve(source.configPath) };
  } else {
    configSource = { type: 'file' };
  }
}

/**
 * Set the current index name for config file lookup
 * Config file will be ~/.config/qmd/{indexName}.yml
 */
export function setConfigIndexName(name: string): void {
  // Resolve relative paths to absolute paths and sanitize for use as filename
  if (name.includes('/')) {
    const absolutePath = resolve(process.cwd(), name);
    // Replace path separators with underscores to create a valid filename
    currentIndexName = absolutePath.replace(/\//g, '_').replace(/^_/, '');
  } else {
    currentIndexName = name;
  }
}

export function getConfigDir(): string {
  // Allow override via QMD_CONFIG_DIR for testing
  if (process.env.QMD_CONFIG_DIR) {
    return process.env.QMD_CONFIG_DIR;
  }
  // Respect XDG Base Directory specification (consistent with store.ts)
  if (process.env.XDG_CONFIG_HOME) {
    return join(process.env.XDG_CONFIG_HOME, "qmd");
  }
  return join(qmdHomedir(), ".config", "qmd");
}

function getConfigFilePath(): string {
  return join(getConfigDir(), `${currentIndexName}.yml`);
}

/**
 * Find a project-local QMD config by walking upward from startDir.
 * The local config lives at .qmd/index.yaml or .qmd/index.yml and,
 * when used by the CLI, keeps both config and index DB writes inside
 * the project instead of the global ~/.config / ~/.cache locations.
 */
export function findLocalConfigPath(startDir: string = process.cwd()): string | undefined {
  let dir = resolve(startDir);

  while (true) {
    const qmdDir = join(dir, ".qmd");
    const yamlPath = join(qmdDir, "index.yaml");
    if (existsSync(yamlPath)) return yamlPath;

    const ymlPath = join(qmdDir, "index.yml");
    if (existsSync(ymlPath)) return ymlPath;

    const parent = dirname(dir);
    if (parent === dir) return undefined;
    dir = parent;
  }
}

/** Return the local SQLite index path paired with a local .qmd/index.yaml file. */
export function getLocalDbPath(configPath: string): string {
  return join(dirname(configPath), "index.sqlite");
}

/**
 * Whether a config path is project-local — i.e. discovered by walking up from
 * the working directory rather than written by the user in their config dir.
 *
 * `findLocalConfigPath` and `qmd init` both use `.qmd/index.y{a,}ml`, and the
 * global config lives in a directory named `qmd`, so the parent directory name
 * separates the two cases without extra bookkeeping.
 */
export function isLocalConfigPath(configPath: string): boolean {
  if (!configPath || configPath === "<inline>") return false;
  return basename(dirname(resolve(configPath))) === ".qmd";
}

/**
 * Canonical root directory for resolving relative collection paths in a config file:
 * - For a project-local `.qmd/index.y{a,}ml` config: the project root (parent of `.qmd`)
 * - For any other config file: the directory containing the config file
 */
export function resolveConfigRootDir(configPath: string): string {
  const resolved = resolve(configPath);
  return isLocalConfigPath(resolved) ? dirname(dirname(resolved)) : dirname(resolved);
}

/** Expand a leading `~` to the user home directory. */
function expandUserPath(raw: string): string {
  if (raw === "~") return qmdHomedir();
  if (raw.startsWith("~/") || raw.startsWith("~\\")) {
    return join(qmdHomedir(), raw.slice(2));
  }
  return raw;
}

/**
 * Resolve a collection `path` from a config file: `~` expansion, then relative
 * paths against the config/project root directory rather than `process.cwd()`.
 */
export function resolveConfigCollectionPath(rawPath: string, configPath: string): string {
  const expanded = expandUserPath(String(rawPath ?? "").trim());
  if (!expanded) return resolveConfigRootDir(configPath);
  if (isAbsolute(expanded)) return resolve(expanded);
  return resolve(resolveConfigRootDir(configPath), expanded);
}

/**
 * Ensure config directory exists
 */
function ensureConfigDir(): void {
  const configDir = getConfigDir();
  if (!existsSync(configDir)) {
    mkdirSync(configDir, { recursive: true });
  }
}

// ============================================================================
// Core functions
// ============================================================================

function resolveConfigFilePath(path?: string): string {
  return path ?? (configSource.type === 'file' ? configSource.path : undefined) ?? getConfigFilePath();
}

function readConfigFile(configPath: string, resolvePaths: boolean): CollectionConfig {
  if (!existsSync(configPath)) {
    return { collections: {} };
  }

  try {
    const content = readFileSync(configPath, "utf-8");
    const parsed = YAML.parse(content) as CollectionConfig | null | undefined;
    const config = parsed ?? { collections: {} };

    // Ensure collections object exists
    if (!config.collections) {
      config.collections = {};
    }

    if (resolvePaths) {
      for (const collection of Object.values(config.collections)) {
        if (!collection || collection.projected || typeof collection.path !== "string") {
          continue;
        }
        collection.path = resolveConfigCollectionPath(collection.path, configPath);
      }
    }

    return config;
  } catch (error) {
    throw new Error(`Failed to parse ${configPath}: ${error}`);
  }
}

export function loadRawConfig(path?: string): CollectionConfig {
  if (path === undefined && configSource.type === 'inline') {
    return configSource.config;
  }
  return readConfigFile(resolveConfigFilePath(path), false);
}

/**
 * Load configuration from the configured source.
 * - Inline config: returns the in-memory object directly
 * - File-based: reads from YAML file (default ~/.config/qmd/index.yml) and
 *   resolves relative collection paths against the config/project root directory
 * Returns empty config if file doesn't exist
 */
export function loadConfig(path?: string): CollectionConfig {
  // SDK inline config mode
  if (path === undefined && configSource.type === 'inline') {
    return configSource.config;
  }

  // File-based config (SDK custom path or default)
  return readConfigFile(resolveConfigFilePath(path), true);
}

/**
 * Save configuration to the configured source.
 * - Inline config: updates the in-memory object (no file I/O)
 * - File-based: writes to YAML file (default ~/.config/qmd/index.yml)
 */
export function saveConfig(config: CollectionConfig, path?: string): void {
  // SDK inline config mode: update in place, no file I/O
  if (path === undefined && configSource.type === 'inline') {
    configSource.config = config;
    return;
  }

  const configPath = path ?? (configSource.type === 'file' ? configSource.path : undefined) ?? getConfigFilePath();
  const configDir = dirname(configPath);
  if (!existsSync(configDir)) {
    mkdirSync(configDir, { recursive: true });
  }

  try {
    const yaml = YAML.stringify(config, {
      indent: 2,
      lineWidth: 0,  // Don't wrap lines
    });
    writeFileSync(configPath, yaml, "utf-8");
  } catch (error) {
    throw new Error(`Failed to write ${configPath}: ${error}`);
  }
}

export type ConfigAccess = { load: () => CollectionConfig; save: (config: CollectionConfig) => void };
const defaultConfigAccess: ConfigAccess = { load: loadRawConfig, save: saveConfig };

function namedCollection(name: string, collection: CollectionInput): NamedCollection {
  return { ...collection, name, path: collection.path ?? "", pattern: collection.pattern ?? "**/*.md" };
}

/**
 * Get a specific collection by name
 * Returns null if not found
 */
export function getCollection(name: string): NamedCollection | null {
  const config = loadConfig();
  const collection = config.collections[name];

  if (!collection) {
    return null;
  }

  return namedCollection(name, collection);
}

/**
 * List all collections
 */
export function listCollections(): NamedCollection[] {
  const config = loadConfig();
  return Object.entries(config.collections).map(([name, collection]) => namedCollection(name, collection));
}

/**
 * Get collections that are included by default in queries
 */
function getDefaultCollections(): NamedCollection[] {
  return listCollections().filter(c => c.includeByDefault !== false);
}

/**
 * Get collection names that are included by default
 */
export function getDefaultCollectionNames(): string[] {
  return getDefaultCollections().map(c => c.name);
}

/**
 * Update a collection's settings
 */
export function updateCollectionSettings(
  name: string,
  settings: { update?: string | null; includeByDefault?: boolean }
): boolean {
  const config = loadRawConfig();
  const collection = config.collections[name];
  if (!collection) return false;

  if (settings.update !== undefined) {
    if (settings.update === null) {
      delete collection.update;
    } else {
      collection.update = settings.update;
    }
  }

  if (settings.includeByDefault !== undefined) {
    if (settings.includeByDefault === true) {
      // true is default, remove the field
      delete collection.includeByDefault;
    } else {
      collection.includeByDefault = settings.includeByDefault;
    }
  }

  saveConfig(config);
  return true;
}

/**
 * Add or update a collection
 */
export function addCollection(
  name: string,
  path: string,
  pattern: string = "**/*.md"
): void {
  putCollection(name, { path, pattern }, defaultConfigAccess);
}

export function putCollection(name: string, collection: CollectionInput, source: ConfigAccess): void {
  const config = source.load();
  config.collections[name] = { ...collection, context: collection.context ?? config.collections[name]?.context };
  source.save(config);
}

/**
 * Remove a collection
 */
export function removeCollection(name: string, source = defaultConfigAccess): boolean {
  const config = source.load();

  if (!config.collections[name]) {
    return false;
  }

  delete config.collections[name];
  source.save(config);
  return true;
}

/**
 * Rename a collection
 */
export function renameCollection(oldName: string, newName: string, source = defaultConfigAccess): boolean {
  const config = source.load();

  if (!config.collections[oldName]) {
    return false;
  }

  if (config.collections[newName]) {
    throw new Error(`Collection '${newName}' already exists`);
  }

  config.collections[newName] = config.collections[oldName];
  delete config.collections[oldName];
  source.save(config);
  return true;
}

// ============================================================================
// Context management
// ============================================================================

/**
 * Set global context
 */
export function setGlobalContext(context: string | undefined, source = defaultConfigAccess): void {
  const config = source.load();
  config.global_context = context;
  source.save(config);
}

/**
 * Add or update a context for a specific path in a collection
 */
export function addContext(
  collectionName: string,
  pathPrefix: string,
  contextText: string,
  source = defaultConfigAccess,
): boolean {
  const config = source.load();
  const collection = config.collections[collectionName];

  if (!collection) {
    return false;
  }

  if (!collection.context) {
    collection.context = {};
  }

  collection.context[pathPrefix] = contextText;
  source.save(config);
  return true;
}

/**
 * Remove a context from a collection
 */
export function removeContext(
  collectionName: string,
  pathPrefix: string,
  source = defaultConfigAccess,
): boolean {
  const config = source.load();
  const collection = config.collections[collectionName];

  if (!collection?.context?.[pathPrefix]) {
    return false;
  }

  delete collection.context[pathPrefix];

  // Remove empty context object
  if (Object.keys(collection.context).length === 0) {
    delete collection.context;
  }

  source.save(config);
  return true;
}

/**
 * List all contexts across all collections
 */
export function listAllContexts(): Array<{
  collection: string;
  path: string;
  context: string;
}> {
  const config = loadConfig();
  const results: Array<{ collection: string; path: string; context: string }> = [];

  // Add global context if present
  if (config.global_context) {
    results.push({
      collection: "*",
      path: "/",
      context: config.global_context,
    });
  }

  // Add collection contexts
  for (const [name, collection] of Object.entries(config.collections)) {
    if (collection.context) {
      for (const [path, context] of Object.entries(collection.context)) {
        results.push({
          collection: name,
          path,
          context,
        });
      }
    }
  }

  return results;
}

// ============================================================================
// Utility functions
// ============================================================================

/**
 * Get the config file path (useful for error messages)
 */
export function getConfigPath(): string {
  if (configSource.type === 'inline') return '<inline>';
  return configSource.path || getConfigFilePath();
}

/**
 * Check if config file exists
 */
export function configExists(): boolean {
  if (configSource.type === 'inline') return true;
  const path = configSource.path || getConfigFilePath();
  return existsSync(path);
}
