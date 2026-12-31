import { existsSync, mkdtempSync, mkdirSync, readFileSync, writeFileSync, rmSync, realpathSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { afterEach, describe, expect, test } from "vitest";
import {
  addContext,
  findLocalConfigPath,
  getCollection,
  getLocalDbPath,
  listCollections,
  loadConfig,
  setConfigSource,
} from "../src/collections.js";

function cliCommandArgs(command: string): { bin: string; args: string[] } {
  const cliPath = join(process.cwd(), "src/cli/qmd.ts");
  if (process.versions.bun) {
    return { bin: process.execPath, args: [cliPath, command] };
  }
  return {
    bin: process.execPath,
    args: [join(process.cwd(), "node_modules/tsx/dist/cli.mjs"), cliPath, command],
  };
}

const roots: string[] = [];

function tempProject(): string {
  const root = mkdtempSync(join(tmpdir(), "qmd-local-config-"));
  roots.push(root);
  return root;
}

afterEach(() => {
  for (const root of roots.splice(0)) {
    rmSync(root, { recursive: true, force: true });
  }
});

describe("local .qmd project config", () => {
  test("finds .qmd/index.yaml from nested working directories", () => {
    const root = tempProject();
    const configPath = join(root, ".qmd", "index.yaml");
    mkdirSync(join(root, ".qmd"), { recursive: true });
    writeFileSync(configPath, "collections: {}\n");
    const nested = join(root, "wiki", "Shopify");
    mkdirSync(nested, { recursive: true });

    expect(findLocalConfigPath(nested)).toBe(configPath);
  });

  test("prefers index.yaml over index.yml when both exist", () => {
    const root = tempProject();
    mkdirSync(join(root, ".qmd"), { recursive: true });
    const yaml = join(root, ".qmd", "index.yaml");
    const yml = join(root, ".qmd", "index.yml");
    writeFileSync(yaml, "collections: {}\n");
    writeFileSync(yml, "collections: {}\n");

    expect(findLocalConfigPath(root)).toBe(yaml);
  });

  test("uses .qmd/index.sqlite next to the local config", () => {
    const root = tempProject();
    mkdirSync(join(root, ".qmd"), { recursive: true });
    const configPath = join(root, ".qmd", "index.yaml");
    writeFileSync(configPath, "collections: {}\n");

    expect(getLocalDbPath(configPath)).toBe(join(root, ".qmd", "index.sqlite"));
  });

  test("CLI uses local .qmd config and index instead of global cache", () => {
    const root = tempProject();
    mkdirSync(join(root, ".qmd"), { recursive: true });
    mkdirSync(join(root, "docs"), { recursive: true });
    writeFileSync(join(root, "docs", "a.md"), "# A\n\nLocal test document.\n");
    writeFileSync(join(root, ".qmd", "index.yaml"), `collections:\n  docs:\n    path: ${JSON.stringify(join(root, "docs"))}\n    pattern: "**/*.md"\n    context:\n      /: Local test docs\nmodels:\n  embed: local-embed-model\n  rerank: local-rerank-model\n  generate: local-generate-model\n`);

    const home = join(root, "home");
    const { bin, args } = cliCommandArgs("status");
    const output = execFileSync(bin, args, {
      cwd: root,
      encoding: "utf-8",
      env: {
        ...process.env,
        HOME: home,
        XDG_CONFIG_HOME: join(home, ".config"),
        XDG_CACHE_HOME: join(home, ".cache"),
        QMD_EMBED_MODEL: "env-embed-model",
        QMD_RERANK_MODEL: "env-rerank-model",
        QMD_GENERATE_MODEL: "env-generate-model",
      },
    });

    const localIndex = join(root, ".qmd", "index.sqlite");
    expect(output).toContain(`Index: ${realpathSync(localIndex)}`);
    expect(output).toContain("docs (qmd://docs/)");
    expect(output).toContain("Embedding:   local-embed-model");
    expect(output).toContain("Reranking:   local-rerank-model");
    expect(output).toContain("Generation:  local-generate-model");
    expect(output).not.toContain("env-embed-model");
    expect(existsSync(localIndex)).toBe(true);
    expect(existsSync(join(home, ".cache", "qmd", "index.sqlite"))).toBe(false);
  });

  test("resolves project-local relative collection paths against project root from nested cwd (A3)", () => {
    const root = tempProject();
    const nested = join(root, "packages", "app", "src");
    mkdirSync(join(root, ".qmd"), { recursive: true });
    mkdirSync(join(root, "docs"), { recursive: true });
    mkdirSync(nested, { recursive: true });

    const configPath = join(root, ".qmd", "index.yml");
    writeFileSync(
      configPath,
      [
        "collections:",
        "  docs:",
        "    path: ./docs",
        '    pattern: "**/*.md"',
        "  sessions:",
        "    projected: true",
        "",
      ].join("\n"),
      "utf-8",
    );

    const prevCwd = process.cwd();
    try {
      process.chdir(nested);
      setConfigSource({ configPath });

      const expectedDocsPath = join(root, "docs");
      const config = loadConfig();
      expect(config.collections.docs?.path).toBe(expectedDocsPath);
      expect(config.collections.sessions?.path).toBeUndefined();
      expect(getCollection("docs")?.path).toBe(expectedDocsPath);
      expect(listCollections().find(c => c.name === "docs")?.path).toBe(expectedDocsPath);
      expect(loadConfig(configPath).collections.docs?.path).toBe(expectedDocsPath);

      // Mutating metadata should not overwrite the checked-in relative path in YAML.
      expect(addContext("docs", "/", "Project docs")).toBe(true);
      expect(readFileSync(configPath, "utf-8")).toContain("path: ./docs");
    } finally {
      setConfigSource();
      process.chdir(prevCwd);
    }
  });

  test("resolves relative paths in explicit non-.qmd config files against config dir and keeps inline config intact", () => {
    const root = tempProject();
    const configDir = join(root, "workspace");
    const otherCwd = join(root, "elsewhere");
    mkdirSync(join(configDir, "notes"), { recursive: true });
    mkdirSync(otherCwd, { recursive: true });

    const configPath = join(configDir, "custom.yml");
    writeFileSync(
      configPath,
      [
        "collections:",
        "  notes:",
        "    path: ./notes",
        '    pattern: "**/*.md"',
        "",
      ].join("\n"),
      "utf-8",
    );

    const prevCwd = process.cwd();
    try {
      process.chdir(otherCwd);
      expect(loadConfig(configPath).collections.notes?.path).toBe(join(configDir, "notes"));

      setConfigSource({
        config: {
          collections: {
            inlineDocs: { path: "./inline-docs", pattern: "**/*.md" },
          },
        },
      });
      expect(loadConfig().collections.inlineDocs?.path).toBe("./inline-docs");
    } finally {
      setConfigSource();
      process.chdir(prevCwd);
    }
  });
});
