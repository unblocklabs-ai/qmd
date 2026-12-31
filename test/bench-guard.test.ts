/**
 * Bench collection guardrails (#716).
 *
 * `qmd bench` used to run every fixture query against a missing/empty
 * collection and print a wall of 0.00. These tests lock the fail-fast
 * checks and the all-zero stderr warning.
 */

import { describe, test, expect, beforeEach, afterEach } from "vitest";
import { spawnSync } from "node:child_process";
import { mkdtemp, writeFile, mkdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { writeFileSync } from "node:fs";
import {
  assertBenchCollectionReady,
  benchSummaryAllZero,
  allZeroBenchWarning,
  runBenchmark,
} from "../src/bench/bench.js";
import { createStore } from "../src/index.js";

describe("assertBenchCollectionReady", () => {
  test("throws when the named collection is missing", () => {
    expect(() => assertBenchCollectionReady([], "eval-docs")).toThrow(/Collection not found: eval-docs/);
    expect(() => assertBenchCollectionReady(
      [{ name: "notes", active_count: 3 }],
      "eval-docs",
    )).toThrow(/Available: notes/);
  });

  test("throws when the named collection has no indexed documents", () => {
    expect(() => assertBenchCollectionReady(
      [{ name: "eval-docs", active_count: 0 }],
      "eval-docs",
    )).toThrow(/has no indexed documents/);
  });

  test("throws when no collection is named and nothing is indexed", () => {
    expect(() => assertBenchCollectionReady([])).toThrow(/No indexed documents found/);
    expect(() => assertBenchCollectionReady(
      [{ name: "notes", active_count: 0 }],
    )).toThrow(/No indexed documents found/);
  });

  test("allows a named collection that has documents", () => {
    expect(() => assertBenchCollectionReady(
      [{ name: "eval-docs", active_count: 6 }],
      "eval-docs",
    )).not.toThrow();
  });

  test("allows an unnamed bench when any collection has documents", () => {
    expect(() => assertBenchCollectionReady(
      [{ name: "notes", active_count: 2 }],
    )).not.toThrow();
  });
});

describe("benchSummaryAllZero", () => {
  const zero = {
    avg_precision: 0,
    avg_recall: 0,
    avg_recall_at_1: 0,
    avg_recall_at_3: 0,
    avg_recall_at_5: 0,
    avg_mrr: 0,
    avg_f1: 0,
    avg_latency_ms: 12,
    ok_count: 1,
    error_count: 0,
    total_count: 1,
  };

  test("is true when every backend scored zero", () => {
    expect(benchSummaryAllZero({ bm25: zero, vector: { ...zero } })).toBe(true);
  });

  test("is false when any backend has a hit", () => {
    expect(benchSummaryAllZero({
      bm25: { ...zero, avg_recall: 0.5, avg_mrr: 1 },
      vector: zero,
    })).toBe(false);
  });

  test("is false when every backend failed with errors", () => {
    expect(benchSummaryAllZero({
      bm25: { ...zero, ok_count: 0, error_count: 1, total_count: 1 },
    })).toBe(false);
  });

  test("is false for an empty summary", () => {
    expect(benchSummaryAllZero({})).toBe(false);
  });
});

describe("allZeroBenchWarning", () => {
  test("points at qmd ls for the fixture collection", () => {
    expect(allZeroBenchWarning("eval-docs")).toContain("qmd ls eval-docs");
    expect(allZeroBenchWarning()).toContain("qmd ls");
  });
});

describe("runBenchmark collection guard", () => {
  let dir: string;

  beforeEach(async () => {
    dir = await mkdtemp(join(tmpdir(), "qmd-bench-guard-"));
  });

  afterEach(async () => {
    await rm(dir, { recursive: true, force: true });
  });

  function writeFixture(collection: string, query = "API versioning", expected = "api.md") {
    const fixturePath = join(dir, "fixture.json");
    writeFileSync(fixturePath, JSON.stringify({
      description: "guardrail fixture",
      version: 1,
      collection,
      queries: [{
        id: "exact-api",
        query,
        type: "exact",
        description: "keyword",
        expected_files: [expected],
        expected_in_top_k: 1,
      }],
    }));
    return fixturePath;
  }

  test("errors before searching when the fixture collection does not exist", async () => {
    const fixturePath = writeFixture("eval-docs");
    const dbPath = join(dir, "index.sqlite");
    await expect(runBenchmark(fixturePath, {
      json: true,
      dbPath,
      backends: ["bm25"],
      config: { collections: { notes: { path: dir, pattern: "**/*.md" } } },
    })).rejects.toThrow(/Collection not found: eval-docs/);
  });

  test("errors before searching when the collection exists but has no documents", async () => {
    const docs = join(dir, "docs");
    await mkdir(docs, { recursive: true });
    const fixturePath = writeFixture("docs");
    const dbPath = join(dir, "index.sqlite");
    await expect(runBenchmark(fixturePath, {
      json: true,
      dbPath,
      backends: ["bm25"],
      config: { collections: { docs: { path: docs, pattern: "**/*.md" } } },
    })).rejects.toThrow(/has no indexed documents/);
  });

  test("runs bm25 against an indexed collection", async () => {
    const docs = join(dir, "docs");
    await mkdir(docs, { recursive: true });
    await writeFile(join(docs, "api.md"), "# API versioning\n\nUse /v1 and /v2 endpoints.\n");
    const dbPath = join(dir, "index.sqlite");
    const config = { collections: { docs: { path: docs, pattern: "**/*.md" } } };
    const store = await createStore({ dbPath, config });
    await store.update();
    await store.close();

    const fixturePath = writeFixture("docs", "API versioning", "api.md");
    const stderr: string[] = [];
    const origWrite = process.stderr.write.bind(process.stderr);
    process.stderr.write = ((chunk: string | Uint8Array, ...rest: unknown[]) => {
      stderr.push(typeof chunk === "string" ? chunk : Buffer.from(chunk).toString());
      return origWrite(chunk as string, ...(rest as []));
    }) as typeof process.stderr.write;
    try {
      const result = await runBenchmark(fixturePath, {
        json: true,
        dbPath,
        backends: ["bm25"],
        config,
      });
      expect(result.summary.bm25?.avg_recall).toBeGreaterThan(0);
      expect(stderr.join("")).not.toContain("All benchmark scores were 0.00");
    } finally {
      process.stderr.write = origWrite;
    }
  });

  test("warns on stderr when every backend scores zero", async () => {
    const docs = join(dir, "docs");
    await mkdir(docs, { recursive: true });
    await writeFile(join(docs, "api.md"), "# API versioning\n\nUse /v1 and /v2 endpoints.\n");
    const dbPath = join(dir, "index.sqlite");
    const config = { collections: { docs: { path: docs, pattern: "**/*.md" } } };
    const store = await createStore({ dbPath, config });
    await store.update();
    await store.close();

    const fixturePath = writeFixture("docs", "zzzz-no-such-token-in-corpus", "missing.md");
    const stderr: string[] = [];
    const origWrite = process.stderr.write.bind(process.stderr);
    process.stderr.write = ((chunk: string | Uint8Array, ...rest: unknown[]) => {
      stderr.push(typeof chunk === "string" ? chunk : Buffer.from(chunk).toString());
      return origWrite(chunk as string, ...(rest as []));
    }) as typeof process.stderr.write;
    try {
      const result = await runBenchmark(fixturePath, {
        json: true,
        dbPath,
        backends: ["bm25"],
        config,
      });
      expect(result.summary.bm25?.avg_recall).toBe(0);
      expect(stderr.join("")).toContain("All benchmark scores were 0.00");
      expect(stderr.join("")).toContain("qmd ls docs");
    } finally {
      process.stderr.write = origWrite;
    }
  });

  test("records backend errors separately from ok averages and renders ERR", async () => {
    const docs = join(dir, "docs");
    await mkdir(docs, { recursive: true });
    await writeFile(join(docs, "api.md"), "# API versioning\n\nUse /v1 and /v2 endpoints.\n");
    const dbPath = join(dir, "index.sqlite");
    const config = { collections: { docs: { path: docs, pattern: "**/*.md" } } };
    const store = await createStore({ dbPath, config });
    await store.update();
    await store.close();

    const fixturePath = join(dir, "mixed-error-fixture.json");
    writeFileSync(fixturePath, JSON.stringify({
      description: "mixed ok + error fixture",
      version: 1,
      collection: "docs",
      queries: [
        {
          id: "ok-query",
          query: "API versioning",
          type: "exact",
          description: "succeeds",
          expected_files: ["api.md"],
          expected_in_top_k: 1,
        },
        {
          id: "err-query",
          query: "intent: standalone intent without search line",
          type: "exact",
          description: "triggers backend error",
          expected_files: ["api.md", "API.md"],
          expected_in_top_k: 1,
        },
      ],
    }));

    const stderr: string[] = [];
    const stdout: string[] = [];
    const origErr = process.stderr.write.bind(process.stderr);
    const origLog = console.log;
    process.stderr.write = ((chunk: string | Uint8Array, ...rest: unknown[]) => {
      stderr.push(typeof chunk === "string" ? chunk : Buffer.from(chunk).toString());
      return origErr(chunk as string, ...(rest as []));
    }) as typeof process.stderr.write;
    console.log = (...args: unknown[]) => {
      stdout.push(args.map(String).join(" "));
    };
    try {
      const result = await runBenchmark(fixturePath, {
        json: false,
        dbPath,
        backends: ["bm25"],
        config,
      });

      const okRes = result.results[0]?.backends.bm25;
      const errRes = result.results[1]?.backends.bm25;
      expect(okRes?.status).toBe("ok");
      expect(errRes?.status).toBe("error");
      expect(errRes?.error).toContain("intent: cannot appear alone");
      expect(errRes?.total_expected).toBe(1);
      expect(errRes?.unmatched_expected_files).toEqual(["api.md"]);

      // Error observation must be excluded from ok averages (1.0, not 0.5).
      expect(result.summary.bm25?.ok_count).toBe(1);
      expect(result.summary.bm25?.error_count).toBe(1);
      expect(result.summary.bm25?.total_count).toBe(2);
      expect(result.summary.bm25?.avg_precision).toBe(1);
      expect(result.summary.bm25?.avg_recall).toBe(1);

      expect(stdout.join("\n")).toContain("ERR");
      expect(stderr.join("")).toContain("Benchmark backend errors: bm25 (1/2 failed)");
      expect(stderr.join("")).not.toContain("All benchmark scores were 0.00");
    } finally {
      process.stderr.write = origErr;
      console.log = origLog;
    }
  });

  test("does not emit misleading unindexed warning when every backend query errors", async () => {
    const docs = join(dir, "docs");
    await mkdir(docs, { recursive: true });
    await writeFile(join(docs, "api.md"), "# API versioning\n\nUse /v1 and /v2 endpoints.\n");
    const dbPath = join(dir, "index.sqlite");
    const config = { collections: { docs: { path: docs, pattern: "**/*.md" } } };
    const store = await createStore({ dbPath, config });
    await store.update();
    await store.close();

    const fixturePath = writeFixture("docs", "intent: only", "api.md");
    const stderr: string[] = [];
    const origErr = process.stderr.write.bind(process.stderr);
    const origLog = console.log;
    process.stderr.write = ((chunk: string | Uint8Array, ...rest: unknown[]) => {
      stderr.push(typeof chunk === "string" ? chunk : Buffer.from(chunk).toString());
      return origErr(chunk as string, ...(rest as []));
    }) as typeof process.stderr.write;
    console.log = () => {};
    try {
      const result = await runBenchmark(fixturePath, {
        json: true,
        dbPath,
        backends: ["bm25"],
        config,
      });
      expect(result.summary.bm25?.ok_count).toBe(0);
      expect(result.summary.bm25?.error_count).toBe(1);
      expect(result.summary.bm25?.total_count).toBe(1);
      expect(result.summary.bm25?.avg_precision).toBe(0);
      expect(stderr.join("")).toContain("Benchmark backend errors: bm25 (1/1 failed)");
      expect(stderr.join("")).not.toContain("All benchmark scores were 0.00");
    } finally {
      process.stderr.write = origErr;
      console.log = origLog;
    }
  });

  test("CLI bench command exits with code 1 when any backend errors", async () => {
    const docs = join(dir, "docs");
    await mkdir(docs, { recursive: true });
    await writeFile(join(docs, "api.md"), "# API versioning\n\nUse /v1 and /v2 endpoints.\n");
    await mkdir(join(dir, ".qmd"), { recursive: true });
    writeFileSync(
      join(dir, ".qmd", "index.yaml"),
      `collections:\n  docs:\n    path: ${JSON.stringify(docs)}\n    pattern: "**/*.md"\n`,
    );
    const dbPath = join(dir, ".qmd", "index.sqlite");
    const store = await createStore({
      dbPath,
      configPath: join(dir, ".qmd", "index.yaml"),
    });
    await store.update();
    await store.close();

    const fixturePath = writeFixture("docs", "intent: only", "api.md");
    const cliPath = join(process.cwd(), "src/cli/qmd.ts");
    const { bin, args } = process.versions.bun
      ? { bin: process.execPath, args: [cliPath, "bench", fixturePath, "--json"] }
      : { bin: process.execPath, args: [join(process.cwd(), "node_modules/tsx/dist/cli.mjs"), cliPath, "bench", fixturePath, "--json"] };
    const home = join(dir, "home");
    const proc = spawnSync(bin, args, {
      cwd: dir,
      encoding: "utf8",
      env: {
        ...process.env,
        HOME: home,
        XDG_CONFIG_HOME: join(home, ".config"),
        XDG_CACHE_HOME: join(home, ".cache"),
      },
    });

    expect(proc.status).toBe(1);
    expect(proc.stderr).toContain("Benchmark backend errors:");
    const parsed = JSON.parse(proc.stdout) as { summary: Record<string, { error_count: number; ok_count: number }> };
    expect(parsed.summary.bm25?.error_count).toBe(1);
    expect(parsed.summary.bm25?.ok_count).toBe(0);
  });
});
