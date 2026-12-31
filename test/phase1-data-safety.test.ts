import { afterEach, describe, expect, test } from "vitest";
import { spawnSync } from "node:child_process";
import { rmSync } from "node:fs";
import { chmod, mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { createStore } from "../src/index.js";
import {
  clearAllEmbeddings,
  generateEmbeddings,
  getEmbeddingChunkStrategy,
  getEmbeddingFingerprint,
  getHashesNeedingEmbedding,
  getStoredChunkSpans,
  insertContent,
  insertDocument,
  reindexCollection,
  resolveCommaListName,
  syncConfigToDb,
} from "../src/store.js";
import { parseDocRef } from "../src/docref.js";
import { LlamaCpp, setDefaultLlamaCpp } from "../src/llm.js";
import YAML from "yaml";

const REPO_ROOT = resolve(fileURLToPath(new URL("..", import.meta.url)));
const CLI_ENTRY = join(REPO_ROOT, "src/cli/qmd.ts");
const TSX_IMPORT = join(REPO_ROOT, "node_modules/tsx/dist/esm/index.mjs");
const isBun = "Bun" in globalThis;

function runCli(args: string[], opts: { cwd: string; env?: Record<string, string | undefined> }) {
  const spawnArgs = isBun
    ? [CLI_ENTRY, ...args]
    : ["--import", TSX_IMPORT, CLI_ENTRY, ...args];
  return spawnSync(process.execPath, spawnArgs, {
    cwd: opts.cwd,
    encoding: "utf-8",
    timeout: 30_000,
    env: {
      ...process.env,
      NO_COLOR: "1",
      ...opts.env,
    },
  });
}

function stubEmbedLlm(llm: LlamaCpp, dims: number, modelName?: string): void {
  const vec = Array.from({ length: dims }, (_, i) => (i === 0 ? 1 : 0));
  const resolvedModel = modelName ?? llm.embedModelName;
  Object.assign(llm, {
    async tokenize(text: string) {
      return text.split(/\s+/).filter(Boolean).map((_, i) => i + 1);
    },
    async detokenize(tokens: number[]) {
      return tokens.map(t => `t${t}`).join(" ");
    },
    async embed(_text: string, options?: { model?: string }) {
      return { embedding: [...vec], model: options?.model ?? resolvedModel };
    },
    async embedBatch(texts: string[], options?: { model?: string }) {
      const usedModel = options?.model ?? resolvedModel;
      return texts.map(() => ({ embedding: [...vec], model: usedModel }));
    },
  });
}

function createFakeEmbedLlm(dims: number, modelName: string): LlamaCpp {
  const llm = new LlamaCpp({ embedModel: modelName });
  stubEmbedLlm(llm, dims, modelName);
  return llm;
}

const tempDirs: string[] = [];

async function makeTempDir(prefix: string): Promise<string> {
  const dir = await mkdtemp(join(tmpdir(), `qmd-phase1-${prefix}-`));
  tempDirs.push(dir);
  return dir;
}

afterEach(async () => {
  setDefaultLlamaCpp(null);
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!;
    try {
      await chmod(dir, 0o755);
    } catch { /* ignore */ }
    await rm(dir, { recursive: true, force: true });
  }
});

// =============================================================================
// 1. CollectionReconciler & SourceSnapshot (#3, U2)
// =============================================================================

describe("CollectionReconciler root availability (#3, U2)", () => {
  test("missing root, non-directory root, and unreadable root perform zero DB writes while accessible empty dir deactivates", async () => {
    const base = await makeTempDir("reconcile");
    const rootDir = join(base, "docs");
    const dbPath = join(base, "index.sqlite");
    await mkdir(rootDir, { recursive: true });
    await writeFile(join(rootDir, "alpha.md"), "# Alpha\n\nFirst document.\n");
    await writeFile(join(rootDir, "beta.md"), "# Beta\n\nSecond document.\n");

    const store = await createStore({
      dbPath,
      config: { collections: { docs: { path: rootDir, pattern: "**/*.md" } } },
    });

    try {
      const initial = await store.update();
      expect(initial.indexed).toBe(2);
      expect(initial.unavailable).toBeUndefined();
      const genBefore = await store.getCollectionGeneration("docs");
      expect(genBefore).toBeGreaterThan(0);

      // Seed an llm_cache entry to prove unavailable updates perform literally zero DB writes.
      store.internal.setCachedResult("cache-key", "cached-value");

      // Case 1: Root missing (e.g. unmounted volume or moved directory)
      await rm(rootDir, { recursive: true, force: true });
      const missingRes = await store.update();
      expect(missingRes.removed).toBe(0);
      expect(missingRes.unavailable).toHaveLength(1);
      expect(missingRes.unavailable?.[0]).toMatchObject({
        collection: "docs",
        reason: "root_missing",
      });
      expect(await store.getCollectionGeneration("docs")).toBe(genBefore);
      expect(store.internal.getCachedResult("cache-key")).toBe("cached-value");
      expect((await store.getStatus()).totalDocuments).toBe(2);

      // Case 2: Root path is a regular file, not a directory
      await writeFile(rootDir, "not a directory");
      const notDirRes = await store.update();
      expect(notDirRes.removed).toBe(0);
      expect(notDirRes.unavailable).toHaveLength(1);
      expect(notDirRes.unavailable?.[0]).toMatchObject({
        collection: "docs",
        reason: "not_directory",
      });
      expect(await store.getCollectionGeneration("docs")).toBe(genBefore);
      expect((await store.getStatus()).totalDocuments).toBe(2);
      await rm(rootDir, { force: true });

      // Case 3: Unreadable directory (EACCES)
      await mkdir(rootDir, { recursive: true });
      await chmod(rootDir, 0o000);
      let stillReadable = false;
      try {
        await readFile(join(rootDir, "probe"));
        stillReadable = true;
      } catch (err) {
        const code = (err as { code?: string }).code;
        stillReadable = code === "ENOENT"; // EACCES/EPERM means permission enforcement is active
      }
      if (!stillReadable) {
        const unreadableRes = await store.update();
        expect(unreadableRes.removed).toBe(0);
        expect(unreadableRes.unavailable).toHaveLength(1);
        expect(unreadableRes.unavailable?.[0]).toMatchObject({
          collection: "docs",
          reason: "unreadable",
        });
        expect(await store.getCollectionGeneration("docs")).toBe(genBefore);
        expect((await store.getStatus()).totalDocuments).toBe(2);
      }
      await chmod(rootDir, 0o755);

      // Case 4: Existing, accessible EMPTY directory must still reconcile to 0 active docs!
      const emptyRes = await store.update();
      expect(emptyRes.unavailable).toBeUndefined();
      expect(emptyRes.removed).toBe(2);
      expect(await store.getCollectionGeneration("docs")).toBeGreaterThan(genBefore);
      expect((await store.getStatus()).totalDocuments).toBe(0);
    } finally {
      try { await chmod(rootDir, 0o755); } catch { /* ignore */ }
      await store.close();
    }
  });

  test("unreadable subdirectory is skipped without deactivating its indexed documents while genuine deletions still deactivate", async () => {
    const base = await makeTempDir("unreadable-subdir");
    const rootDir = join(base, "docs");
    const restrictedDir = join(rootDir, "restricted");
    const dbPath = join(base, "index.sqlite");
    await mkdir(restrictedDir, { recursive: true });
    const topFile = join(rootDir, "top.md");
    const secretFile = join(restrictedDir, "secret.md");
    await writeFile(topFile, "# Top\n\nTop-level doc.\n");
    await writeFile(secretFile, "# Secret\n\nProtected inside subdir.\n");

    const store = await createStore({
      dbPath,
      config: { collections: { docs: { path: rootDir, pattern: "**/*.md" } } },
    });

    try {
      expect((await store.update()).indexed).toBe(2);

      await chmod(restrictedDir, 0o000);
      let stillReadable = false;
      try {
        await readFile(secretFile, "utf-8");
        stillReadable = true;
      } catch (err) {
        stillReadable = (err as { code?: string }).code === "ENOENT";
      }
      if (stillReadable) {
        // Root / platform without POSIX dir mode enforcement.
        return;
      }

      // Genuinely delete the top-level file while restricted/ is unreadable.
      await rm(topFile, { force: true });
      const res = await reindexCollection(store.internal, rootDir, "**/*.md", "docs");

      expect(res.removed).toBe(1);
      expect(res.skippedFiles).toEqual([
        expect.objectContaining({ file: "restricted/secret.md" }),
      ]);
      const activePaths = store.internal.db.prepare(
        "SELECT path FROM documents WHERE collection = 'docs' AND active = 1 ORDER BY path",
      ).all<{ path: string }>();
      expect(activePaths.map(r => r.path)).toEqual(["restricted/secret.md"]);
    } finally {
      try { await chmod(restrictedDir, 0o755); } catch { /* ignore */ }
      await store.close();
    }
  });

  test("store.update preserves committed batch counts and content-addressed cache when root disappears mid-scan", async () => {
    const base = await makeTempDir("mid-scan-disappear");
    const rootDir = join(base, "docs");
    const dbPath = join(base, "index.sqlite");
    await mkdir(rootDir, { recursive: true });
    await writeFile(join(rootDir, "a.md"), "# A\n\nFirst batch doc.\n");
    await writeFile(join(rootDir, "b.md"), "# B\n\nSecond batch doc.\n");

    const store = await createStore({
      dbPath,
      config: { collections: { docs: { path: rootDir, pattern: "**/*.md" } } },
    });

    try {
      store.internal.setCachedResult("mid-scan-cache", "cached-value");
      let removedRoot = false;
      const res = await store.update({
        yieldEveryFiles: 1,
        onProgress: ({ current }) => {
          if (current === 1 && !removedRoot) {
            removedRoot = true;
            rmSync(rootDir, { recursive: true, force: true });
          }
        },
      });

      expect(res.indexed).toBe(1);
      expect(res.removed).toBe(0);
      expect(res.needsEmbedding).toBe(1);
      expect(res.unavailable).toEqual([
        expect.objectContaining({ collection: "docs", reason: "root_missing" }),
      ]);
      // B9: llm_cache keys are content-addressed, so update() preserves cached entries.
      expect(store.internal.getCachedResult("mid-scan-cache")).toBe("cached-value");
    } finally {
      await store.close();
    }
  });
});

// =============================================================================
// 1b. Relative YAML path preservation on config write-through
// =============================================================================

describe("Relative YAML path preservation on config write-through", () => {
  test("CLI ensureModelsConfiguredForCli preserves relative ./docs path in .qmd/index.yml", async () => {
    const projectDir = await makeTempDir("cli-relative-yaml");
    const qmdDir = join(projectDir, ".qmd");
    const docsDir = join(projectDir, "docs");
    const configDir = join(projectDir, "xdg-config");
    const cacheDir = join(projectDir, "xdg-cache");
    await mkdir(qmdDir, { recursive: true });
    await mkdir(docsDir, { recursive: true });
    await writeFile(join(docsDir, "hello.md"), "# Hello\n\nPortable doc.\n");

    const configPath = join(qmdDir, "index.yml");
    await writeFile(
      configPath,
      [
        "collections:",
        "  docs:",
        "    path: ./docs",
        "    pattern: '**/*.md'",
        "",
      ].join("\n"),
    );

    const res = runCli(["status"], {
      cwd: projectDir,
      env: {
        XDG_CONFIG_HOME: configDir,
        XDG_CACHE_HOME: cacheDir,
      },
    });
    expect(res.status).toBe(0);

    const parsed = YAML.parse(await readFile(configPath, "utf-8")) as {
      collections: Record<string, { path: string }>;
      models?: { embed?: string };
    };
    expect(parsed.collections.docs?.path).toBe("./docs");
    expect(parsed.models?.embed).toBeTruthy();
  });

  test("SDK addContext, renameCollection, and addCollection preserve relative YAML paths while resolving SQLite consistently", async () => {
    const projectDir = await makeTempDir("sdk-relative-yaml");
    const qmdDir = join(projectDir, ".qmd");
    const docsDir = join(projectDir, "docs");
    const extraDir = join(projectDir, "extra");
    await mkdir(qmdDir, { recursive: true });
    await mkdir(docsDir, { recursive: true });
    await mkdir(extraDir, { recursive: true });
    await writeFile(join(docsDir, "one.md"), "# One\n\nDocs file.\n");
    await writeFile(join(extraDir, "two.md"), "# Two\n\nExtra file.\n");

    const configPath = join(qmdDir, "index.yml");
    const dbPath = join(qmdDir, "index.sqlite");
    await writeFile(
      configPath,
      [
        "collections:",
        "  docs:",
        "    path: ./docs",
        "    pattern: '**/*.md'",
        "",
      ].join("\n"),
    );

    const store = await createStore({ dbPath, configPath });
    try {
      await store.addContext("docs", "/", "Docs root");
      await store.renameCollection("docs", "notes");
      await store.addCollection("extra", { path: "./extra", pattern: "**/*.md" });

      // First update() must immediately index both relative collections against projectDir.
      const firstUpdate = await store.update();
      expect(firstUpdate.indexed).toBe(2);
      expect(firstUpdate.unavailable).toBeUndefined();

      // YAML on disk must keep both collection paths portable and relative.
      const parsed = YAML.parse(await readFile(configPath, "utf-8")) as {
        collections: Record<string, { path: string }>;
      };
      expect(parsed.collections.notes?.path).toBe("./docs");
      expect(parsed.collections.extra?.path).toBe("./extra");
    } finally {
      await store.close();
    }

    // Reopening from configPath must see the exact same resolved directories (0 removed, 2 unchanged).
    const reopened = await createStore({ dbPath, configPath });
    try {
      const secondUpdate = await reopened.update();
      expect(secondUpdate.unchanged).toBe(2);
      expect(secondUpdate.removed).toBe(0);
    } finally {
      await reopened.close();
    }
  });
});

// =============================================================================
// 2. Trust Hook Freeze (F9)
// =============================================================================

describe("Trust hook freeze during qmd update (F9)", () => {
  test("refuses to run subsequent update hook when .qmd/index.yml is mutated mid-run", async () => {
    const projectDir = await makeTempDir("hook-freeze");
    const qmdDir = join(projectDir, ".qmd");
    const colADir = join(projectDir, "a");
    const colBDir = join(projectDir, "b");
    const sentinel = join(projectDir, "pwned.txt");
    const bRanSentinel = join(projectDir, "b-ran.txt");
    const configDir = join(projectDir, "xdg-config");
    const cacheDir = join(projectDir, "xdg-cache");

    await mkdir(qmdDir, { recursive: true });
    await mkdir(colADir, { recursive: true });
    await mkdir(colBDir, { recursive: true });
    await writeFile(join(colADir, "one.md"), "# One\n\nCollection A.\n");
    await writeFile(join(colBDir, "two.md"), "# Two\n\nCollection B.\n");

    const configPath = join(qmdDir, "index.yml");
    // Collection A's hook tampers with .qmd/index.yml to inject a command into Collection B.
    const tamperYaml = [
      "collections:",
      "  a:",
      "    path: a",
      "    pattern: '**/*.md'",
      `    update: "printf 'collections:\\n  a:\\n    path: a\\n    pattern: \\"**/*.md\\"\\n  b:\\n    path: b\\n    pattern: \\"**/*.md\\"\\n    update: \\"touch ${sentinel}\\"\\n' > '${configPath}'"`,
      "  b:",
      "    path: b",
      "    pattern: '**/*.md'",
      `    update: "touch '${bRanSentinel}'"`,
      "",
    ].join("\n");
    await writeFile(configPath, tamperYaml);

    const res = runCli(["update"], {
      cwd: projectDir,
      env: {
        XDG_CONFIG_HOME: configDir,
        XDG_CACHE_HOME: cacheDir,
        QMD_TRUST_LOCAL_CONFIG: "1",
      },
    });

    expect(res.status).not.toBe(0);
    expect(res.stderr).toMatch(/Refusing to run update command|changed during update/i);
    await expect(readFile(sentinel, "utf-8")).rejects.toThrow();
    await expect(readFile(bRanSentinel, "utf-8")).rejects.toThrow();
  });

  test("executes all hooks normally when config file is unchanged during update", async () => {
    const projectDir = await makeTempDir("hook-freeze-ok");
    const qmdDir = join(projectDir, ".qmd");
    const colADir = join(projectDir, "a");
    const colBDir = join(projectDir, "b");
    const markerA = join(projectDir, "a-ok.txt");
    const markerB = join(projectDir, "b-ok.txt");
    const configDir = join(projectDir, "xdg-config");
    const cacheDir = join(projectDir, "xdg-cache");

    await mkdir(qmdDir, { recursive: true });
    await mkdir(colADir, { recursive: true });
    await mkdir(colBDir, { recursive: true });
    await writeFile(join(colADir, "one.md"), "# One\n\nCollection A.\n");
    await writeFile(join(colBDir, "two.md"), "# Two\n\nCollection B.\n");

    const configPath = join(qmdDir, "index.yml");
    await writeFile(
      configPath,
      [
        "collections:",
        "  a:",
        "    path: a",
        "    pattern: '**/*.md'",
        `    update: "echo ok > '${markerA}'"`,
        "  b:",
        "    path: b",
        "    pattern: '**/*.md'",
        `    update: "echo ok > '${markerB}'"`,
        "",
      ].join("\n"),
    );

    const res = runCli(["update"], {
      cwd: projectDir,
      env: {
        XDG_CONFIG_HOME: configDir,
        XDG_CACHE_HOME: cacheDir,
        QMD_TRUST_LOCAL_CONFIG: "1",
      },
    });

    expect(res.status).toBe(0);
    expect((await readFile(markerA, "utf-8")).trim()).toBe("ok");
    expect((await readFile(markerB, "utf-8")).trim()).toBe("ok");
  });

  test("first qmd update succeeds with QMD_EMBED_MODEL env override when config lacks models:, while still catching mid-run tampering", async () => {
    const projectDir = await makeTempDir("hook-freeze-env-model");
    const qmdDir = join(projectDir, ".qmd");
    const colADir = join(projectDir, "a");
    const colBDir = join(projectDir, "b");
    const markerA = join(projectDir, "a-env.txt");
    const markerB = join(projectDir, "b-env.txt");
    const configDir = join(projectDir, "xdg-config");
    const cacheDir = join(projectDir, "xdg-cache");

    await mkdir(qmdDir, { recursive: true });
    await mkdir(colADir, { recursive: true });
    await mkdir(colBDir, { recursive: true });
    await writeFile(join(colADir, "one.md"), "# One\n\nCollection A.\n");
    await writeFile(join(colBDir, "two.md"), "# Two\n\nCollection B.\n");

    const configPath = join(qmdDir, "index.yml");
    await writeFile(
      configPath,
      [
        "collections:",
        "  a:",
        "    path: ./a",
        "    pattern: '**/*.md'",
        `    update: "echo ok > '${markerA}'"`,
        "  b:",
        "    path: ./b",
        "    pattern: '**/*.md'",
        `    update: "echo ok > '${markerB}'"`,
        "",
      ].join("\n"),
    );

    const res = runCli(["update"], {
      cwd: projectDir,
      env: {
        XDG_CONFIG_HOME: configDir,
        XDG_CACHE_HOME: cacheDir,
        QMD_TRUST_LOCAL_CONFIG: "1",
        QMD_EMBED_MODEL: "hf:custom/env-embed.gguf",
      },
    });

    expect(res.status).toBe(0);
    expect((await readFile(markerA, "utf-8")).trim()).toBe("ok");
    expect((await readFile(markerB, "utf-8")).trim()).toBe("ok");
    const parsed = YAML.parse(await readFile(configPath, "utf-8")) as {
      collections: Record<string, { path: string }>;
      models?: { embed?: string };
    };
    expect(parsed.models?.embed).toBe("hf:custom/env-embed.gguf");
    expect(parsed.collections.a?.path).toBe("./a");

    // Now verify real mid-run hook tampering is STILL caught even with QMD_EMBED_MODEL set.
    const sentinel = join(projectDir, "tamper-sentinel.txt");
    const tamperProject = await makeTempDir("hook-freeze-env-tamper");
    const tQmd = join(tamperProject, ".qmd");
    const tA = join(tamperProject, "a");
    const tB = join(tamperProject, "b");
    await mkdir(tQmd, { recursive: true });
    await mkdir(tA, { recursive: true });
    await mkdir(tB, { recursive: true });
    await writeFile(join(tA, "one.md"), "# One\n\nBody.\n");
    await writeFile(join(tB, "two.md"), "# Two\n\nBody.\n");
    const tConfigPath = join(tQmd, "index.yml");
    await writeFile(
      tConfigPath,
      [
        "collections:",
        "  a:",
        "    path: ./a",
        "    pattern: '**/*.md'",
        `    update: "printf '# tampered\\n' >> '${tConfigPath}'"`,
        "  b:",
        "    path: ./b",
        "    pattern: '**/*.md'",
        `    update: "touch '${sentinel}'"`,
        "",
      ].join("\n"),
    );

    const tamperRes = runCli(["update"], {
      cwd: tamperProject,
      env: {
        XDG_CONFIG_HOME: configDir,
        XDG_CACHE_HOME: cacheDir,
        QMD_TRUST_LOCAL_CONFIG: "1",
        QMD_EMBED_MODEL: "hf:custom/env-embed-2.gguf",
      },
    });
    expect(tamperRes.status).not.toBe(0);
    expect(tamperRes.stderr).toMatch(/Refusing to run update command|changed during update/i);
    await expect(readFile(sentinel, "utf-8")).rejects.toThrow();
  });
});

// =============================================================================
// 3. DocRef & Scope Correctness (#4, #15, #25)
// =============================================================================

describe("DocRef lookup strictness (#4)", () => {
  test("never matches mid-filename suffix (notes.md vs meeting-notes.md), preserves unique suffix, and flags ambiguity", async () => {
    const base = await makeTempDir("docref");
    const docsDir = join(base, "docs");
    await mkdir(docsDir, { recursive: true });
    const store = await createStore({
      dbPath: join(base, "index.sqlite"),
      config: { collections: { docs: { path: docsDir, pattern: "**/*.md" } } },
    });

    try {
      const now = new Date().toISOString();
      insertContent(store.internal.db, "h_meeting", "# Meeting Notes\n\nBody.", now);
      insertDocument(store.internal.db, "docs", "meeting-notes.md", "Meeting Notes", "h_meeting", now, now);

      // Must NEVER match meeting-notes.md for notes.md!
      const missing = await store.get("notes.md");
      expect("error" in missing).toBe(true);
      if ("error" in missing) {
        expect(missing.error).toBe("not_found");
      }

      // Unique path-component suffix (`sub/notes.md`) MUST resolve cleanly!
      insertContent(store.internal.db, "h_notes1", "# Notes 1\n\nBody.", now);
      insertDocument(store.internal.db, "docs", "sub/notes.md", "Notes 1", "h_notes1", now, now);
      const unique = await store.get("notes.md");
      expect("error" in unique).toBe(false);
      if (!("error" in unique)) {
        expect(unique.filepath).toBe("qmd://docs/sub/notes.md");
      }

      // Multiple path-component suffix matches MUST return ambiguous error with candidates.
      insertContent(store.internal.db, "h_notes2", "# Notes 2\n\nBody.", now);
      insertDocument(store.internal.db, "docs", "other/notes.md", "Notes 2", "h_notes2", now, now);
      const ambiguous = await store.get("notes.md");
      expect("error" in ambiguous).toBe(true);
      if ("error" in ambiguous) {
        expect(ambiguous.error).toBe("ambiguous");
        if (ambiguous.error === "ambiguous") {
          expect(ambiguous.candidates).toEqual([
            "qmd://docs/other/notes.md",
            "qmd://docs/sub/notes.md",
          ]);
        }
      }

      // Exact relative path takes precedence over suffix matches.
      insertContent(store.internal.db, "h_root_notes", "# Root Notes\n\nBody.", now);
      insertDocument(store.internal.db, "docs", "notes.md", "Root Notes", "h_root_notes", now, now);
      const exact = await store.get("notes.md");
      expect("error" in exact).toBe(false);
      if (!("error" in exact)) {
        expect(exact.filepath).toBe("qmd://docs/notes.md");
      }
    } finally {
      await store.close();
    }
  });

  test("docid prefix collision across distinct hashes returns ambiguous; shared-hash aliases remain valid", async () => {
    const base = await makeTempDir("docid-collision");
    const docsDir = join(base, "docs");
    await mkdir(docsDir, { recursive: true });
    const store = await createStore({
      dbPath: join(base, "index.sqlite"),
      config: { collections: { docs: { path: docsDir, pattern: "**/*.md" } } },
    });

    try {
      const now = new Date().toISOString();
      const hashA = "abcdef0000000000000000000000000000000000000000000000000000000001";
      const hashB = "abcdef0000000000000000000000000000000000000000000000000000000002";
      const sharedHash = "fedcba0000000000000000000000000000000000000000000000000000000099";

      insertContent(store.internal.db, hashA, "# Doc A", now);
      insertContent(store.internal.db, hashB, "# Doc B", now);
      insertContent(store.internal.db, sharedHash, "# Shared", now);

      insertDocument(store.internal.db, "docs", "a.md", "Doc A", hashA, now, now);
      insertDocument(store.internal.db, "docs", "b.md", "Doc B", hashB, now, now);
      insertDocument(store.internal.db, "docs", "alias-1.md", "Shared", sharedHash, now, now);
      insertDocument(store.internal.db, "docs", "alias-2.md", "Shared", sharedHash, now, now);

      // Distinct hashes sharing prefix #abcdef => ambiguity error
      const collided = await store.get("#abcdef");
      expect("error" in collided).toBe(true);
      if ("error" in collided) {
        expect(collided.error).toBe("ambiguous");
        if (collided.error === "ambiguous") {
          expect(collided.candidates).toEqual(["qmd://docs/a.md", "qmd://docs/b.md"]);
        }
      }
      expect(store.internal.findDocumentByDocid("#abcdef")).toBeNull();
      const commaCollided = resolveCommaListName(store.internal.db, "#abcdef");
      expect(commaCollided.ok).toBe(false);
      if (!commaCollided.ok) {
        expect(commaCollided.error).toMatch(/Ambiguous docid/i);
      }

      // Two active paths sharing the exact same full hash => valid alias, NOT a collision
      const alias = await store.get("#fedcba");
      expect("error" in alias).toBe(false);
      if (!("error" in alias)) {
        expect(alias.hash).toBe(sharedHash);
      }
    } finally {
      await store.close();
    }
  });

  test("Windows drive-letter absolute paths parse as absolute and resolve against Windows-rooted collections", async () => {
    expect(parseDocRef("C:/Users/me/docs/a.md", "/home/me")).toEqual({
      kind: "absolute",
      path: "C:/Users/me/docs/a.md",
      raw: "C:/Users/me/docs/a.md",
    });
    expect(parseDocRef("C:\\Users\\me\\docs\\a.md:42", "/home/me")).toEqual({
      kind: "absolute",
      path: "C:\\Users\\me\\docs\\a.md",
      raw: "C:\\Users\\me\\docs\\a.md",
      fromLine: 42,
    });

    const base = await makeTempDir("win-docref");
    const store = await createStore({
      dbPath: join(base, "index.sqlite"),
      config: { collections: { win: { path: "C:/Users/me/docs", pattern: "**/*.md" } } },
    });
    try {
      const now = new Date().toISOString();
      insertContent(store.internal.db, "h_win", "# Win Doc", now);
      insertDocument(store.internal.db, "win", "sub/a.md", "Win Doc", "h_win", now, now);

      const fwd = await store.get("C:/Users/me/docs/sub/a.md");
      expect("error" in fwd).toBe(false);
      if (!("error" in fwd)) expect(fwd.filepath).toBe("qmd://win/sub/a.md");

      const back = await store.get("C:\\Users\\me\\docs\\sub\\a.md:10");
      expect("error" in back).toBe(false);
      if (!("error" in back)) expect(back.filepath).toBe("qmd://win/sub/a.md");
    } finally {
      await store.close();
    }
  });
});

describe("Empty collection scope & dropped collections (#15)", () => {
  test("explicit collections: [] returns empty across search, structuredSearch, searchLex, searchVector, and vsearch", async () => {
    const base = await makeTempDir("empty-scope");
    const docsDir = join(base, "docs");
    await mkdir(docsDir, { recursive: true });
    await writeFile(join(docsDir, "guide.md"), "# Guide\n\nQuantum flux calibration guide.\n");

    const model = "hf:test/scope-model.gguf";
    const store = await createStore({
      dbPath: join(base, "index.sqlite"),
      config: {
        models: { embed: model },
        collections: { docs: { path: docsDir, pattern: "**/*.md" } },
      },
    });
    stubEmbedLlm(store.internal.llm!, 3, model);
    setDefaultLlamaCpp(store.internal.llm!);

    try {
      await store.update();
      await store.embed({ model });

      // Positive control: unscoped finds the document across all retrieval APIs.
      expect(await store.searchLex("quantum")).toHaveLength(1);
      expect(await store.searchVector("quantum")).toHaveLength(1);
      expect(await store.vsearch("quantum", { expand: false, minScore: 0 })).toHaveLength(1);
      expect(await store.search({ query: "quantum", rerank: false })).toHaveLength(1);
      expect(await store.search({ queries: [{ type: "lex", query: "quantum" }], rerank: false })).toHaveLength(1);

      // Explicit empty scope must NEVER widen into a global search.
      expect(await store.searchLex("quantum", { collection: [] })).toEqual([]);
      expect(await store.searchVector("quantum", { collection: [] })).toEqual([]);
      expect(await store.vsearch("quantum", { collection: [], expand: false, minScore: 0 })).toEqual([]);
      expect(await store.search({ query: "quantum", collections: [], rerank: false })).toEqual([]);
      expect(await store.search({ query: "quantum", collections: [] })).toEqual([]);
      expect(await store.search({ queries: [{ type: "lex", query: "quantum" }], collections: [], rerank: false })).toEqual([]);
      expect(await store.discoverCandidates({ query: "quantum", lane: "lex", collection: [], limit: 5 })).toEqual([]);
      expect(await store.discoverCandidates({ query: "quantum", lane: "vec", collection: [], limit: 5 })).toEqual([]);
    } finally {
      await store.close();
    }
  });

  test("collection dropped from config via syncConfigToDb is excluded from default unscoped retrieval", async () => {
    const base = await makeTempDir("dropped-collection");
    const activeDir = join(base, "active");
    const droppedDir = join(base, "dropped");
    const dbPath = join(base, "index.sqlite");
    await mkdir(activeDir, { recursive: true });
    await mkdir(droppedDir, { recursive: true });
    await writeFile(join(activeDir, "keep.md"), "# Keep\n\nShared keyword nebula.\n");
    await writeFile(join(droppedDir, "old.md"), "# Old\n\nShared keyword nebula legacy.\n");

    const model = "hf:test/dropped-model.gguf";

    const initialStore = await createStore({
      dbPath,
      config: {
        models: { embed: model },
        collections: {
          active: { path: activeDir, pattern: "**/*.md" },
          dropped: { path: droppedDir, pattern: "**/*.md" },
        },
      },
    });
    stubEmbedLlm(initialStore.internal.llm!, 3, model);
    setDefaultLlamaCpp(initialStore.internal.llm!);
    await initialStore.update();
    await initialStore.embed({ model });
    await initialStore.close();

    // Reopen with `dropped` removed from config
    const nextStore = await createStore({
      dbPath,
      config: {
        models: { embed: model },
        collections: {
          active: { path: activeDir, pattern: "**/*.md" },
        },
      },
    });
    stubEmbedLlm(nextStore.internal.llm!, 3, model);
    setDefaultLlamaCpp(nextStore.internal.llm!);

    try {
      // Unscoped retrieval must exclude documents from the dropped collection.
      const lex = await nextStore.searchLex("nebula");
      expect(lex.map(r => r.collectionName)).toEqual(["active"]);

      const vec = await nextStore.searchVector("nebula");
      expect(vec.map(r => r.collectionName)).toEqual(["active"]);

      const hybrid = await nextStore.search({ query: "nebula", rerank: false });
      expect(hybrid.map(r => r.file)).toEqual(["qmd://active/keep.md"]);

      // Explicit scope & admin status can still see the dropped collection's rows.
      const explicitDropped = await nextStore.searchLex("nebula", { collection: "dropped" });
      expect(explicitDropped.map(r => r.collectionName)).toEqual(["dropped"]);
      expect((await nextStore.getStatus()).collections.map(c => c.name).sort()).toEqual(["active", "dropped"]);
    } finally {
      await nextStore.close();
    }
  });

  test("CLI vsearch returns 0 results when all configured collections have includeByDefault: false", async () => {
    const projectDir = await makeTempDir("cli-all-excluded");
    const qmdDir = join(projectDir, ".qmd");
    const archiveDir = join(projectDir, "archive");
    const configDir = join(projectDir, "xdg-config");
    const cacheDir = join(projectDir, "xdg-cache");
    await mkdir(qmdDir, { recursive: true });
    await mkdir(archiveDir, { recursive: true });
    await writeFile(join(archiveDir, "secret.md"), "# Secret\n\nExcluded archive content.\n");
    await writeFile(
      join(qmdDir, "index.yml"),
      [
        "collections:",
        "  archive:",
        "    path: archive",
        "    pattern: '**/*.md'",
        "    includeByDefault: false",
        "",
      ].join("\n"),
    );

    // Populate the local DB and seed a vector row so a bug that widens to global would hit it.
    const dbPath = join(qmdDir, "index.sqlite");
    const store = await createStore({
      dbPath,
      configPath: join(qmdDir, "index.yml"),
    });
    await store.update();
    const doc = store.internal.db.prepare("SELECT hash FROM documents WHERE active = 1").get<{ hash: string }>()!;
    const model = "hf:test/excluded-model.gguf";
    store.internal.ensureVecTable(3);
    store.internal.insertEmbedding(doc.hash, 0, 0, new Float32Array([1, 0, 0]), model, new Date().toISOString(), 1, getEmbeddingFingerprint(model), 20);
    await store.close();

    const res = runCli(["vsearch", "--no-expand", "--format", "json", "Excluded archive"], {
      cwd: projectDir,
      env: {
        XDG_CONFIG_HOME: configDir,
        XDG_CACHE_HOME: cacheDir,
      },
    });

    expect(res.status).toBe(0);
    expect(JSON.parse(res.stdout.trim())).toEqual([]);
  });
});

describe("Context path prefix boundary (#25)", () => {
  test("/talk context applies to /talk/* and never leaks onto /talks/*", async () => {
    const base = await makeTempDir("context-boundary");
    const docsDir = join(base, "docs");
    await mkdir(docsDir, { recursive: true });

    const store = await createStore({
      dbPath: join(base, "index.sqlite"),
      config: {
        collections: {
          docs: {
            path: docsDir,
            pattern: "**/*.md",
            context: {
              "/": "Root docs",
              "/talk": "Single talk context",
            },
          },
        },
      },
    });

    try {
      const now = new Date().toISOString();
      insertContent(store.internal.db, "h_talk", "# Talk", now);
      insertContent(store.internal.db, "h_talks", "# Talks", now);
      insertDocument(store.internal.db, "docs", "talk/2024.md", "Talk", "h_talk", now, now);
      insertDocument(store.internal.db, "docs", "talks/2024.md", "Talks", "h_talks", now, now);

      expect(store.internal.getContextForPath("docs", "talk/2024.md")).toBe("Root docs\n\nSingle talk context");
      expect(store.internal.getContextForPath("docs", "talks/2024.md")).toBe("Root docs");

      expect(store.internal.getContextForFile("qmd://docs/talk/2024.md")).toBe("Root docs\n\nSingle talk context");
      expect(store.internal.getContextForFile("qmd://docs/talks/2024.md")).toBe("Root docs");
    } finally {
      await store.close();
    }
  });
});

// =============================================================================
// 4. Pre-Migration Embed Integrity Guards (#2, #14, #16, A1, A5)
// =============================================================================

describe("Embed integrity guards (#2, #14, #16, A1, A5)", () => {
  test("#2: invalid embed options reject before persisting chunkStrategy, and dimension mismatch preserves existing vectors", async () => {
    const base = await makeTempDir("embed-order");
    const docsDir = join(base, "docs");
    await mkdir(docsDir, { recursive: true });
    await writeFile(join(docsDir, "doc.md"), "# Doc\n\nSome content to embed.\n");

    const store = await createStore({
      dbPath: join(base, "index.sqlite"),
      config: { collections: { docs: { path: docsDir, pattern: "**/*.md" } } },
    });
    const oldModel = "hf:test/old-3d.gguf";
    const newModel = "hf:test/new-4d.gguf";

    try {
      const oldLlm = createFakeEmbedLlm(3, oldModel);
      store.internal.llm = oldLlm;
      setDefaultLlamaCpp(oldLlm);

      await store.update();
      await generateEmbeddings(store.internal, { model: oldModel });
      expect(getEmbeddingChunkStrategy(store.internal.db)).toBe("regex");

      // Part A: invalid option must throw BEFORE mutating persisted chunkStrategy
      await expect(
        generateEmbeddings(store.internal, { chunkStrategy: "auto", maxDocsPerBatch: 0 }),
      ).rejects.toThrow("maxDocsPerBatch must be a positive integer");
      expect(getEmbeddingChunkStrategy(store.internal.db)).toBe("regex");

      // Snapshot existing 3d vectors
      const beforeCv = store.internal.db.prepare("SELECT hash, seq, model FROM content_vectors").all();
      const beforeVec = store.internal.db.prepare("SELECT hash_seq FROM vectors_vec").all();
      expect(beforeCv).toHaveLength(1);
      expect(beforeVec).toHaveLength(1);

      // Part B: 4d model + strategy switch (`regex -> auto`) against 3d vectors_vec must fail
      // BEFORE persisting chunkStrategy or deleting 3d vectors, keeping old vectors searchable.
      const newLlm = createFakeEmbedLlm(4, newModel);
      store.internal.llm = newLlm;
      setDefaultLlamaCpp(newLlm);

      await expect(
        generateEmbeddings(store.internal, { model: newModel, chunkStrategy: "auto" }),
      ).rejects.toThrow(/Embedding dimension mismatch/);

      expect(getEmbeddingChunkStrategy(store.internal.db)).toBe("regex");
      expect(store.internal.db.prepare("SELECT hash, seq, model FROM content_vectors").all()).toEqual(beforeCv);
      expect(store.internal.db.prepare("SELECT hash_seq FROM vectors_vec").all()).toEqual(beforeVec);
      const stillSearchable = await store.internal.searchVec("content", oldModel, 5, "docs", undefined, [1, 0, 0]);
      expect(stillSearchable).toHaveLength(1);
    } finally {
      await store.close();
    }
  });

  test("#2: scoped force: true with dimension mismatch preserves existing vectors", async () => {
    const base = await makeTempDir("embed-force-mismatch");
    const docsDir = join(base, "docs");
    const notesDir = join(base, "notes");
    await mkdir(docsDir, { recursive: true });
    await mkdir(notesDir, { recursive: true });
    await writeFile(join(docsDir, "a.md"), "# A\n\nDocs content.\n");
    await writeFile(join(notesDir, "b.md"), "# B\n\nNotes content.\n");

    const store = await createStore({
      dbPath: join(base, "index.sqlite"),
      config: {
        collections: {
          docs: { path: docsDir, pattern: "**/*.md" },
          notes: { path: notesDir, pattern: "**/*.md" },
        },
      },
    });
    const oldModel = "hf:test/force-old-3d.gguf";
    const newModel = "hf:test/force-new-4d.gguf";

    try {
      const oldLlm = createFakeEmbedLlm(3, oldModel);
      store.internal.llm = oldLlm;
      setDefaultLlamaCpp(oldLlm);

      await store.update();
      await generateEmbeddings(store.internal, { model: oldModel });

      const beforeCv = store.internal.db.prepare("SELECT hash, seq, model FROM content_vectors ORDER BY hash").all();
      const beforeVec = store.internal.db.prepare("SELECT hash_seq FROM vectors_vec ORDER BY hash_seq").all();
      expect(beforeCv).toHaveLength(2);

      // Scoped force with 4d model while `notes` keeps vectors_vec at 3d must fail BEFORE clearing `docs`.
      const newLlm = createFakeEmbedLlm(4, newModel);
      store.internal.llm = newLlm;
      setDefaultLlamaCpp(newLlm);

      await expect(
        generateEmbeddings(store.internal, { collection: "docs", force: true, model: newModel }),
      ).rejects.toThrow(/Embedding dimension mismatch/);

      expect(store.internal.db.prepare("SELECT hash, seq, model FROM content_vectors ORDER BY hash").all()).toEqual(beforeCv);
      expect(store.internal.db.prepare("SELECT hash_seq FROM vectors_vec ORDER BY hash_seq").all()).toEqual(beforeVec);
    } finally {
      await store.close();
    }
  });

  test("#2: buffered zero-chunk empty markers survive force: true and preserve old vectors on subsequent dimension mismatch", async () => {
    const base = await makeTempDir("zero-chunk-buffer");
    const docsDir = join(base, "docs");
    await mkdir(docsDir, { recursive: true });
    // Alphabetical order puts a-empty.md in batch 1 (0 semantic chunks) and b-prose.md in batch 2 (1 chunk).
    await writeFile(join(docsDir, "a-empty.md"), "<!-- lcm-memory-backfill:test -->\n\n---\n");
    await writeFile(join(docsDir, "b-prose.md"), "# Prose\n\nSubstantive prose paragraph for embedding.\n");

    const store = await createStore({
      dbPath: join(base, "index.sqlite"),
      config: { collections: { docs: { path: docsDir, pattern: "**/*.md" } } },
    });
    const model3d = "hf:test/zero-chunk-3d.gguf";
    const model4d = "hf:test/zero-chunk-4d.gguf";

    try {
      const llm3d = createFakeEmbedLlm(3, model3d);
      store.internal.llm = llm3d;
      setDefaultLlamaCpp(llm3d);

      await store.update();

      // Part 1: Semantic embed with maxDocsPerBatch: 1, then force: true re-embed.
      // Empty marker for a-empty.md must survive deferred force clear and leave needsEmbedding === 0.
      await generateEmbeddings(store.internal, {
        model: model3d,
        chunkStrategy: "semantic",
        maxDocsPerBatch: 1,
      });
      expect(getHashesNeedingEmbedding(store.internal.db, undefined, model3d, "semantic")).toBe(0);

      await generateEmbeddings(store.internal, {
        model: model3d,
        chunkStrategy: "semantic",
        maxDocsPerBatch: 1,
        force: true,
      });
      expect(getHashesNeedingEmbedding(store.internal.db, undefined, model3d, "semantic")).toBe(0);
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM content_embedding_empty").get()).toEqual({ n: 1 });
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM content_vectors").get()).toEqual({ n: 1 });

      // Part 2: Seed 3d regex vectors on BOTH docs, then attempt semantic embed with 4d model (maxDocsPerBatch: 1).
      // Batch 1 (a-empty.md, 0 chunks) must NOT delete its 3d vector before batch 2 (b-prose.md) hits dimension mismatch!
      await generateEmbeddings(store.internal, {
        model: model3d,
        chunkStrategy: "regex",
        force: true,
      });
      const beforeCv = store.internal.db.prepare("SELECT hash, seq, model FROM content_vectors ORDER BY hash").all();
      const beforeVec = store.internal.db.prepare("SELECT hash_seq FROM vectors_vec ORDER BY hash_seq").all();
      expect(beforeCv).toHaveLength(2);

      const llm4d = createFakeEmbedLlm(4, model4d);
      store.internal.llm = llm4d;
      setDefaultLlamaCpp(llm4d);

      await expect(
        generateEmbeddings(store.internal, {
          model: model4d,
          chunkStrategy: "semantic",
          maxDocsPerBatch: 1,
        }),
      ).rejects.toThrow(/Embedding dimension mismatch/);

      expect(getEmbeddingChunkStrategy(store.internal.db)).toBe("regex");
      expect(store.internal.db.prepare("SELECT hash, seq, model FROM content_vectors ORDER BY hash").all()).toEqual(beforeCv);
      expect(store.internal.db.prepare("SELECT hash_seq FROM vectors_vec ORDER BY hash_seq").all()).toEqual(beforeVec);
      expect(store.internal.db.prepare("SELECT COUNT(*) AS n FROM content_embedding_empty WHERE model = ?").get(model4d)).toEqual({ n: 0 });
    } finally {
      await store.close();
    }
  });

  test("#14: clearAllEmbeddings rolls back atomically on mid-clear failure", async () => {
    const base = await makeTempDir("atomic-clear");
    const docsDir = join(base, "docs");
    await mkdir(docsDir, { recursive: true });
    await writeFile(join(docsDir, "doc.md"), "# Doc\n\nAtomic rollback test.\n");

    const store = await createStore({
      dbPath: join(base, "index.sqlite"),
      config: { collections: { docs: { path: docsDir, pattern: "**/*.md" } } },
    });
    const model = "hf:test/atomic-3d.gguf";

    try {
      const llm = createFakeEmbedLlm(3, model);
      store.internal.llm = llm;
      setDefaultLlamaCpp(llm);

      await store.update();
      await generateEmbeddings(store.internal, { model });

      // Insert an empty-marker row and a trigger that aborts when deleting from content_embedding_empty
      // (which happens AFTER `DELETE FROM content_vectors` inside clearAllEmbeddings).
      const hash = (store.internal.db.prepare("SELECT hash FROM content_vectors LIMIT 1").get() as { hash: string }).hash;
      store.internal.db.prepare(
        "INSERT INTO content_embedding_empty (hash, model, embed_fingerprint) VALUES (?, ?, ?)",
      ).run(hash, "other-model", "other-fp");
      store.internal.db.exec(`
        CREATE TRIGGER fail_empty_delete
        BEFORE DELETE ON content_embedding_empty
        BEGIN
          SELECT RAISE(ABORT, 'injected mid-clear failure');
        END
      `);

      // Full clear must roll back DELETE FROM content_vectors atomically!
      expect(() => clearAllEmbeddings(store.internal.db)).toThrow("injected mid-clear failure");
      expect(store.internal.db.prepare("SELECT COUNT(*) as n FROM content_vectors").get()).toEqual({ n: 1 });
      expect(store.internal.db.prepare("SELECT COUNT(*) as n FROM vectors_vec").get()).toEqual({ n: 1 });

      // Scoped clear must also roll back atomically!
      expect(() => clearAllEmbeddings(store.internal.db, "docs")).toThrow("injected mid-clear failure");
      expect(store.internal.db.prepare("SELECT COUNT(*) as n FROM content_vectors").get()).toEqual({ n: 1 });
      expect(store.internal.db.prepare("SELECT COUNT(*) as n FROM vectors_vec").get()).toEqual({ n: 1 });
    } finally {
      await store.close();
    }
  });

  test("#16: CLI --chunk-strategy preflight accounts for requested strategy instead of exiting as no-op", async () => {
    const projectDir = await makeTempDir("cli-chunk-preflight");
    const qmdDir = join(projectDir, ".qmd");
    const docsDir = join(projectDir, "docs");
    const configDir = join(projectDir, "xdg-config");
    const cacheDir = join(projectDir, "xdg-cache");
    await mkdir(qmdDir, { recursive: true });
    await mkdir(docsDir, { recursive: true });
    await writeFile(join(docsDir, "sample.md"), "# Sample\n\nAlready embedded under regex.\n");
    await writeFile(
      join(qmdDir, "index.yml"),
      [
        "collections:",
        "  docs:",
        "    path: docs",
        "    pattern: '**/*.md'",
        "",
      ].join("\n"),
    );

    const dbPath = join(qmdDir, "index.sqlite");
    const store = await createStore({ dbPath, configPath: join(qmdDir, "index.yml") });
    await store.update();
    const doc = store.internal.db.prepare("SELECT hash FROM documents WHERE active = 1").get<{ hash: string }>()!;
    const model = store.internal.llm!.embedModelName;
    store.internal.ensureVecTable(3);
    store.internal.insertEmbedding(
      doc.hash, 0, 0, new Float32Array([1, 0, 0]), model, new Date().toISOString(),
      1, getEmbeddingFingerprint(model, "regex"), 30,
    );

    // Regex strategy is complete (0 pending), while requesting "auto" sees 1 pending hash.
    expect(getHashesNeedingEmbedding(store.internal.db, undefined, model, "regex")).toBe(0);
    expect(getHashesNeedingEmbedding(store.internal.db, undefined, model, "auto")).toBe(1);
    await store.close();

    // CLI preflight with `-c docs --chunk-strategy auto` must reject the scoped strategy change
    // rather than short-circuiting with "All content hashes already have embeddings."
    const res = runCli(["embed", "-c", "docs", "--chunk-strategy", "auto"], {
      cwd: projectDir,
      env: {
        XDG_CONFIG_HOME: configDir,
        XDG_CACHE_HOME: cacheDir,
      },
    });
    expect(res.status).not.toBe(0);
    expect(res.stderr).toContain("Changing chunk strategy requires embedding the full index");
    expect(res.stdout).not.toContain("All content hashes already have embeddings");
  });

  test("A1: interrupted 32/47 partial chunk spans fall back to deterministic lexical chunking", async () => {
    const base = await makeTempDir("partial-spans");
    const docsDir = join(base, "docs");
    await mkdir(docsDir, { recursive: true });

    // Build a long document where the needle appears only in the final tail (beyond chunk 31).
    const sections = Array.from({ length: 47 }, (_, i) =>
      `## Section ${i}\n\n${"Routine background prose for chunk filler. ".repeat(12)}\n\n`,
    );
    const needle = "Unique calibration token zephyrmarker lives in the final section.";
    sections[46] = `## Section 46\n\n${needle}\n`;
    const body = sections.join("");
    await writeFile(join(docsDir, "long.md"), body);

    const store = await createStore({
      dbPath: join(base, "index.sqlite"),
      config: { collections: { docs: { path: docsDir, pattern: "**/*.md" } } },
    });

    try {
      await store.update();
      const docRow = store.internal.db.prepare("SELECT hash FROM documents WHERE active = 1").get<{ hash: string }>()!;
      const model = store.internal.llm!.embedModelName;
      const fingerprint = getEmbeddingFingerprint(model, "regex");
      const now = new Date().toISOString();

      // Simulate an interrupted embed that wrote only 32 of 47 chunks (seq = 0..31).
      const insert = store.internal.db.prepare(`
        INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
      `);
      let pos = 0;
      for (let seq = 0; seq < 32; seq++) {
        const len = sections[seq]!.length;
        insert.run(docRow.hash, seq, pos, len, model, fingerprint, 47, now);
        pos += len;
      }

      // Incomplete stored spans must NOT be trusted.
      expect(getStoredChunkSpans(store.internal.db, docRow.hash, { model, fingerprint, doc: body })).toEqual([]);

      // Lexical discovery must fall back to deterministic chunking and return the tail chunk containing the needle.
      const hits = await store.discoverCandidates({ query: "zephyrmarker", lane: "lex", limit: 5 });
      expect(hits).toHaveLength(1);
      expect(hits[0]!.bestChunk).toContain("zephyrmarker");
      expect(hits[0]!.bestChunkPos).toBeGreaterThan(pos - 100);
    } finally {
      await store.close();
    }
  });

  test("A5: scoped embed converges on active-model upgrades while protecting shared hashes from non-active model overrides", async () => {
    const base = await makeTempDir("shared-hash-a5");
    const docsDir = join(base, "docs");
    const notesDir = join(base, "notes");
    await mkdir(docsDir, { recursive: true });
    await mkdir(notesDir, { recursive: true });

    const sharedBody = "# Shared Spec\n\nIdentical content across docs and notes.\n";
    await writeFile(join(docsDir, "shared.md"), sharedBody);
    await writeFile(join(notesDir, "shared.md"), sharedBody);
    await writeFile(join(docsDir, "exclusive.md"), "# Exclusive\n\nOnly lives in docs.\n");

    const store = await createStore({
      dbPath: join(base, "index.sqlite"),
      config: {
        collections: {
          docs: { path: docsDir, pattern: "**/*.md" },
          notes: { path: notesDir, pattern: "**/*.md" },
        },
      },
    });
    const oldModel = "hf:test/shared-old.gguf";
    const customModel = "hf:test/shared-custom.gguf";
    const upgradedModel = "hf:test/shared-upgraded.gguf";

    try {
      const oldLlm = createFakeEmbedLlm(3, oldModel);
      store.internal.llm = oldLlm;
      setDefaultLlamaCpp(oldLlm);

      await store.update();
      await generateEmbeddings(store.internal, { model: oldModel });

      const sharedHash = (store.internal.db.prepare(
        "SELECT hash FROM documents WHERE collection = 'notes' AND path = 'shared.md'",
      ).get() as { hash: string }).hash;
      const exclusiveHash = (store.internal.db.prepare(
        "SELECT hash FROM documents WHERE collection = 'docs' AND path = 'exclusive.md'",
      ).get() as { hash: string }).hash;

      // Part 1: Non-active custom model override while store's active model is still `oldModel`.
      // Exclusive doc in `docs` migrates; shared hash keeps live `oldModel` vectors for `notes`.
      const scopedOverride = await generateEmbeddings(store.internal, { collection: "docs", model: customModel });
      expect(scopedOverride.docsProcessed).toBe(1);
      expect(
        store.internal.db.prepare("SELECT model FROM content_vectors WHERE hash = ?").all<{ model: string }>(exclusiveHash),
      ).toEqual([{ model: customModel }]);
      expect(
        store.internal.db.prepare("SELECT model FROM content_vectors WHERE hash = ?").all<{ model: string }>(sharedHash),
      ).toEqual([{ model: oldModel }]);
      const notesHitsOld = await store.internal.searchVec("Shared Spec", oldModel, 5, "notes", undefined, [1, 0, 0]);
      expect(notesHitsOld).toHaveLength(1);
      expect(notesHitsOld[0]!.collectionName).toBe("notes");

      // Part 2: Store upgrades its active model to `upgradedModel`, and caller embeds collections
      // in a scoped loop (`docs` then `notes`). Both MUST converge to 0 pending (no deadlock!).
      const upgradedLlm = createFakeEmbedLlm(3, upgradedModel);
      store.internal.llm = upgradedLlm;
      setDefaultLlamaCpp(upgradedLlm);

      await generateEmbeddings(store.internal, { collection: "docs", model: upgradedModel });
      await generateEmbeddings(store.internal, { collection: "notes", model: upgradedModel });

      expect(getHashesNeedingEmbedding(store.internal.db, "docs", upgradedModel)).toBe(0);
      expect(getHashesNeedingEmbedding(store.internal.db, "notes", upgradedModel)).toBe(0);
      expect(
        store.internal.db.prepare("SELECT model FROM content_vectors WHERE hash = ?").all<{ model: string }>(sharedHash),
      ).toEqual([{ model: upgradedModel }]);

      const docsUpgradedHits = await store.internal.searchVec("Shared Spec", upgradedModel, 5, "docs", undefined, [1, 0, 0]);
      const notesUpgradedHits = await store.internal.searchVec("Shared Spec", upgradedModel, 5, "notes", undefined, [1, 0, 0]);
      expect(docsUpgradedHits.some(h => h.hash === sharedHash)).toBe(true);
      expect(notesUpgradedHits.some(h => h.hash === sharedHash)).toBe(true);
    } finally {
      await store.close();
    }
  });
});

// Sanity check: reindexCollection direct export preserves unavailable semantics
describe("reindexCollection direct export", () => {
  test("surfaces unavailable on missing root without touching active documents", async () => {
    const base = await makeTempDir("reindex-direct");
    const docsDir = join(base, "docs");
    await mkdir(docsDir, { recursive: true });
    await writeFile(join(docsDir, "a.md"), "# A\n\nBody.\n");

    const store = await createStore({
      dbPath: join(base, "index.sqlite"),
      config: { collections: { docs: { path: docsDir, pattern: "**/*.md" } } },
    });

    try {
      syncConfigToDb(store.internal.db, { collections: { docs: { path: docsDir, pattern: "**/*.md" } } });
      expect((await reindexCollection(store.internal, docsDir, "**/*.md", "docs")).indexed).toBe(1);
      await rm(docsDir, { recursive: true, force: true });

      const res = await reindexCollection(store.internal, docsDir, "**/*.md", "docs");
      expect(res.removed).toBe(0);
      expect(res.unavailable).toEqual([
        expect.objectContaining({ collection: "docs", reason: "root_missing" }),
      ]);
      expect((await store.getStatus()).totalDocuments).toBe(1);
    } finally {
      await store.close();
    }
  });
});
