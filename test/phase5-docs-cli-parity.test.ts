import { afterAll, beforeAll, describe, expect, test } from "vitest";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { spawn } from "node:child_process";
import { createStore } from "../src/index.js";
import { startMcpHttpServer } from "../src/mcp/server.js";

const thisDir = dirname(fileURLToPath(import.meta.url));
const projectRoot = join(thisDir, "..");
const qmdScript = join(projectRoot, "src", "cli", "qmd.ts");
const isBunRuntime = typeof (globalThis as { Bun?: unknown }).Bun !== "undefined";
const tsxCli = join(projectRoot, "node_modules", "tsx", "dist", "cli.mjs");

let tempDir: string;
let tempDbPath: string;
let tempConfigDir: string;

function runQmd(
  args: string[],
): Promise<{ stdout: string; stderr: string; exitCode: number }> {
  const command = process.execPath;
  const runnerArgs = isBunRuntime ? [qmdScript, ...args] : [tsxCli, qmdScript, ...args];
  return new Promise((resolve, reject) => {
    const proc = spawn(command, runnerArgs, {
      cwd: tempDir,
      env: {
        ...process.env,
        INDEX_PATH: tempDbPath,
        QMD_CONFIG_DIR: tempConfigDir,
        PWD: tempDir,
        QMD_DOCTOR_DEVICE_PROBE: "0",
      },
      stdio: ["ignore", "pipe", "pipe"],
    });
    let stdout = "";
    let stderr = "";
    proc.stdout?.on("data", (chunk: Buffer) => { stdout += chunk.toString(); });
    proc.stderr?.on("data", (chunk: Buffer) => { stderr += chunk.toString(); });
    proc.once("error", reject);
    proc.on("close", (code) => resolve({ stdout, stderr, exitCode: code ?? 1 }));
  });
}

function extractShellBlocks(markdown: string): string[] {
  const blocks: string[] = [];
  const fenceRe = /```(?:sh|bash)\n([\s\S]*?)```/g;
  let match: RegExpExecArray | null;
  while ((match = fenceRe.exec(markdown)) !== null) {
    blocks.push(match[1] ?? "");
  }
  return blocks;
}

function extractQmdInvocations(text: string): Array<{ command: string; subcommand?: string }> {
  const invocations: Array<{ command: string; subcommand?: string }> = [];
  const multiWordParents = new Set(["collection", "context", "skill", "skills", "mcp"]);
  for (const rawLine of text.split(/\r?\n/)) {
    const line = rawLine.replace(/#.*$/, "").trim();
    const match = line.match(/^qmd\s+([a-z][a-z0-9-]*)(?:\s+([a-z][a-z0-9/-]*))?/);
    if (!match) continue;
    const command = match[1]!;
    if (command === "command") continue; // placeholder "<command>"
    const second = match[2];
    if (multiWordParents.has(command) && second && !second.startsWith("-") && !second.startsWith("[") && !second.startsWith("<")) {
      for (const part of second.split("/")) {
        if (/^[a-z][a-z0-9-]*$/.test(part)) {
          invocations.push({ command, subcommand: part });
        }
      }
    } else {
      invocations.push({ command });
    }
  }
  return invocations;
}

function extractTopLevelSwitchCommands(cliSource: string): Set<string> {
  const switchStart = cliSource.indexOf("switch (cli.command)");
  expect(switchStart).toBeGreaterThan(-1);
  const switchSection = cliSource.slice(switchStart);
  const commands = new Set<string>();
  const caseRe = /^ {4}case "([a-z0-9-]+)":/gm;
  let match: RegExpExecArray | null;
  while ((match = caseRe.exec(switchSection)) !== null) {
    commands.add(match[1]!);
  }
  return commands;
}

function extractParsedCliFlags(cliSource: string): {
  declaredLong: Set<string>;
  declaredShort: Set<string>;
  parseArgsStart: number;
  parseArgsEnd: number;
} {
  const parseArgsStart = cliSource.indexOf("const { values, positionals } = parseArgs({");
  const parseArgsEnd = cliSource.indexOf("allowPositionals: true", parseArgsStart);
  expect(parseArgsStart).toBeGreaterThan(-1);
  expect(parseArgsEnd).toBeGreaterThan(parseArgsStart);
  const block = cliSource.slice(parseArgsStart, parseArgsEnd);

  const declaredLong = new Set<string>();
  const declaredShort = new Set<string>();
  const keyRe = /^\s*(?:"([a-z0-9-]+)"|([a-z0-9-]+))\s*:\s*\{/gm;
  let match: RegExpExecArray | null;
  while ((match = keyRe.exec(block)) !== null) {
    const name = match[1] ?? match[2]!;
    if (name === "options") continue;
    if (name.length === 1) declaredShort.add(name);
    else declaredLong.add(name);
  }
  const shortRe = /short:\s*"([A-Za-z])"/g;
  while ((match = shortRe.exec(block)) !== null) {
    declaredShort.add(match[1]!);
  }
  return { declaredLong, declaredShort, parseArgsStart, parseArgsEnd };
}

beforeAll(() => {
  tempDir = mkdtempSync(join(tmpdir(), "qmd-phase5-parity-"));
  tempDbPath = join(tempDir, "index.sqlite");
  tempConfigDir = join(tempDir, "config");
});

afterAll(() => {
  rmSync(tempDir, { recursive: true, force: true });
});

describe("Phase 5: Docs, CLI help, and MCP contract parity", () => {
  test("every qmd command documented in CLAUDE.md and live --help exists in the CLI", async () => {
    const claudeMd = readFileSync(join(projectRoot, "CLAUDE.md"), "utf-8");
    const syntaxMd = readFileSync(join(projectRoot, "docs", "SYNTAX.md"), "utf-8");
    const cliSource = readFileSync(qmdScript, "utf-8");

    const helpRes = await runQmd(["--help"]);
    expect(helpRes.exitCode).toBe(0);

    const registeredCommands = extractTopLevelSwitchCommands(cliSource);
    const claudeInvocations = extractShellBlocks(claudeMd).flatMap(extractQmdInvocations);
    const syntaxInvocations = extractShellBlocks(syntaxMd).flatMap(extractQmdInvocations);
    const helpInvocations = extractQmdInvocations(helpRes.stdout);

    expect(claudeInvocations.length).toBeGreaterThan(10);
    expect(helpInvocations.length).toBeGreaterThan(10);

    for (const inv of [...claudeInvocations, ...syntaxInvocations, ...helpInvocations]) {
      expect(registeredCommands.has(inv.command)).toBe(true);
    }

    // Removed commands must not be advertised as runnable CLI commands.
    for (const removed of ["search", "query", "deep-search"]) {
      expect(claudeInvocations.some((inv) => inv.command === removed)).toBe(false);
      expect(syntaxInvocations.some((inv) => inv.command === removed)).toBe(false);
      expect(helpInvocations.some((inv) => inv.command === removed)).toBe(false);
    }
    expect(claudeInvocations.some((inv) => inv.command === "context" && inv.subcommand === "check")).toBe(false);

    // Live behavioral verification: documented subcommands are dispatched, removed `context check` fails.
    const [contextCheck, contextList, collectionList, skillsList] = await Promise.all([
      runQmd(["context", "check"]),
      runQmd(["context", "list"]),
      runQmd(["collection", "list"]),
      runQmd(["skills", "list"]),
    ]);
    expect(contextCheck.exitCode).toBe(1);
    expect(contextCheck.stderr).toContain("Unknown subcommand");
    expect(contextList.exitCode).toBe(0);
    expect(collectionList.exitCode).toBe(0);
    expect(skillsList.exitCode).toBe(0);
  });

  test("every CLI flag documented in live --help is parsed by parseArgs with zero ghost flags", async () => {
    const cliSource = readFileSync(qmdScript, "utf-8");
    const helpRes = await runQmd(["--help"]);
    expect(helpRes.exitCode).toBe(0);

    const { declaredLong, declaredShort } = extractParsedCliFlags(cliSource);

    // Collect every long (`--foo`) and short (`-c`) flag mentioned in live `--help`.
    const documentedLong = new Set<string>();
    const documentedShort = new Set<string>();
    for (const line of helpRes.stdout.split(/\r?\n/)) {
      for (const m of line.matchAll(/(?:^|[\s\[,`(])--([a-z][a-z0-9-]*)/g)) {
        documentedLong.add(m[1]!);
      }
      for (const m of line.matchAll(/(?:^|[\s\[,`(])-([A-Za-z])(?=$|[\s\],`])/g)) {
        documentedShort.add(m[1]!);
      }
    }

    expect(documentedLong.size).toBeGreaterThan(10);
    expect(documentedShort.size).toBeGreaterThan(2);

    for (const flag of documentedLong) {
      expect(declaredLong.has(flag)).toBe(true);
    }
    for (const flag of documentedShort) {
      expect(declaredShort.has(flag)).toBe(true);
    }

    // Previously stale ghost flags must not appear in live `--help`, and passing
    // them must fail fast instead of leaking string values into query positionals (F3).
    for (const ghostLong of ["pull", "no-rerank", "candidate-limit", "context"]) {
      expect(documentedLong.has(ghostLong)).toBe(false);
    }
    expect(documentedShort.has("C")).toBe(false);

    // Every flag documented in CLAUDE.md's Options section must also be declared in parseArgs.
    const claudeMd = readFileSync(join(projectRoot, "CLAUDE.md"), "utf-8");
    const claudeOptionsIdx = claudeMd.indexOf("## Options");
    const claudeDevIdx = claudeMd.indexOf("## Development", claudeOptionsIdx);
    expect(claudeOptionsIdx).toBeGreaterThan(-1);
    const claudeOptionsBlock = claudeMd.slice(claudeOptionsIdx, claudeDevIdx);
    for (const line of claudeOptionsBlock.split(/\r?\n/)) {
      const codeOnly = line.replace(/#.*$/, "");
      for (const m of codeOnly.matchAll(/(?:^|[\s,`(])--([a-z][a-z0-9-]*)/g)) {
        expect(declaredLong.has(m[1]!)).toBe(true);
      }
      for (const m of codeOnly.matchAll(/(?:^|[\s,`(])-([A-Za-z])(?=$|[\s,])/g)) {
        expect(declaredShort.has(m[1]!)).toBe(true);
      }
    }

    const [removedShortC, removedContext, removedNoRerank, removedPull] = await Promise.all([
      runQmd(["vsearch", "-C", "50", "auth flow"]),
      runQmd(["vsearch", "--context", "billing", "auth flow"]),
      runQmd(["vsearch", "--no-rerank", "auth flow"]),
      runQmd(["update", "--pull"]),
    ]);
    expect(removedShortC.exitCode).toBe(1);
    expect(removedShortC.stderr).toContain("--candidate-limit (-C) was removed");
    expect(removedContext.exitCode).toBe(1);
    expect(removedContext.stderr).toContain("--context was removed");
    expect(removedNoRerank.exitCode).toBe(1);
    expect(removedNoRerank.stderr).toContain("--no-rerank was removed");
    expect(removedPull.exitCode).toBe(1);
    expect(removedPull.stderr).toContain("qmd collection update-cmd");
  });

  test("MCP server instructions, tool schemas, and multi_get hints match registered tools", async () => {
    const mcpDbPath = join(tempDir, "mcp-parity.sqlite");
    const store = await createStore({
      dbPath: mcpDbPath,
      config: {
        collections: {
          docs: { projected: true },
        },
      },
    });
    await store.upsertDocument("docs", "small.md", "# Small\n\nShort body.");
    await store.upsertDocument("docs", "large.md", `# Large\n\n${"x".repeat(400)}`);
    await store.close();

    const handle = await startMcpHttpServer(0, { dbPath: mcpDbPath, quiet: true });
    const url = `http://localhost:${handle.port}/mcp`;
    const headers = {
      "Content-Type": "application/json",
      Accept: "application/json, text/event-stream",
    };

    const parseMcpResponse = async <T,>(resp: Response): Promise<T> => {
      const contentType = resp.headers.get("content-type") ?? "";
      const bodyText = await resp.text();
      if (contentType.includes("text/event-stream")) {
        const dataLine = bodyText.split(/\r?\n/).find((line) => line.startsWith("data: "));
        if (!dataLine) throw new Error(`Missing SSE data line in response: ${bodyText}`);
        return JSON.parse(dataLine.slice("data: ".length)) as T;
      }
      return JSON.parse(bodyText) as T;
    };

    try {
      // 1. Initialize (2025-era) returns live instructions built by buildInstructions().
      const initResp = await fetch(url, {
        method: "POST",
        headers,
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 1,
          method: "initialize",
          params: {
            protocolVersion: "2025-03-26",
            capabilities: {},
            clientInfo: { name: "phase5-parity-test", version: "1.0.0" },
          },
        }),
      });
      expect(initResp.status).toBe(200);
      const initJson = await parseMcpResponse<{ result: { instructions?: string } }>(initResp);
      const instructions = initJson.result.instructions ?? "";
      expect(instructions).toContain("Collections: docs");
      // Must NOT advertise removed `collections` parameter or removed `query` tool.
      expect(instructions).not.toContain("scope with `collections`");
      expect(instructions).not.toContain("`query`");

      // 2. tools/list returns the exact registered tool names and schemas.
      const mcpMeta = {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientInfo": { name: "phase5-parity-test", version: "1.0.0" },
        "io.modelcontextprotocol/clientCapabilities": {},
      };
      const listResp = await fetch(url, {
        method: "POST",
        headers: {
          ...headers,
          "Mcp-Protocol-Version": "2026-07-28",
          "Mcp-Method": "tools/list",
        },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 2,
          method: "tools/list",
          params: { _meta: mcpMeta },
        }),
      });
      expect(listResp.status).toBe(200);
      const listJson = await listResp.json() as {
        result: { tools: Array<{ name: string; inputSchema?: { properties?: Record<string, unknown> } }> };
      };
      const toolsByName = new Map(listJson.result.tools.map((t) => [t.name, t]));
      expect([...toolsByName.keys()].sort()).toEqual(["get", "multi_get", "status"]);

      // Every QMD tool backtick-referenced in instructions must exist in tools/list.
      for (const toolName of ["get", "multi_get", "status"]) {
        expect(instructions).toContain(`\`${toolName}\``);
        expect(toolsByName.has(toolName)).toBe(true);
      }

      // None of the registered tools accept a `collections` parameter.
      for (const tool of toolsByName.values()) {
        const props = Object.keys(tool.inputSchema?.properties ?? {});
        expect(props).not.toContain("collections");
      }
      expect(Object.keys(toolsByName.get("get")?.inputSchema?.properties ?? {}).sort()).toEqual([
        "file",
        "fromLine",
        "lineNumbers",
        "maxLines",
      ]);
      expect(Object.keys(toolsByName.get("multi_get")?.inputSchema?.properties ?? {}).sort()).toEqual([
        "lineNumbers",
        "maxBytes",
        "maxLines",
        "pattern",
      ]);
      expect(Object.keys(toolsByName.get("status")?.inputSchema?.properties ?? {})).toEqual([]);

      // 3. multi_get skip hint references the real `get` tool, not stale `qmd_get`.
      const mgResp = await fetch(url, {
        method: "POST",
        headers: {
          ...headers,
          "Mcp-Protocol-Version": "2026-07-28",
          "Mcp-Method": "tools/call",
          "Mcp-Name": "multi_get",
        },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id: 3,
          method: "tools/call",
          params: {
            name: "multi_get",
            arguments: { pattern: "docs/*.md", maxBytes: 100 },
            _meta: mcpMeta,
          },
        }),
      });
      expect(mgResp.status).toBe(200);
      const mgJson = await mgResp.json() as {
        result: { content: Array<{ type: string; text?: string }> };
      };
      const skippedItem = mgJson.result.content.find((c) => c.type === "text" && c.text?.includes("SKIPPED"));
      expect(skippedItem?.text).toContain("Use 'get' with file=");
      expect(skippedItem?.text).not.toContain("qmd_get");
    } finally {
      await handle.stop();
    }
  });

  test("qmd doctor does not recommend `qmd embed --force` when embedding backend is unavailable (CI=true)", async () => {
    const docDbPath = join(tempDir, "doctor-backend-unavailable.sqlite");
    const store = await createStore({
      dbPath: docDbPath,
      config: { collections: { docs: { projected: true } } },
    });
    try {
      const content = "# Note\n\nDoctor backend unavailable check.";
      await store.upsertDocument("docs", "note.md", content);
      const db = store.internal.db;
      const hash = (db.prepare("SELECT hash FROM documents WHERE path = 'note.md'").get() as { hash: string }).hash;
      const model = store.internal.llm?.embedModelName ?? "hf:ggml-org/embeddinggemma-300M-GGUF/embeddinggemma-300M-Q8_0.gguf";
      const { getEmbeddingFingerprint } = await import("../src/store.js");
      const { computeEmbeddingSpaceFingerprint } = await import("../src/embedding/input-cache.js");
      const { commitDocumentManifest, ensureEmbedSpace } = await import("../src/embedding/ledger.js");
      const fp = getEmbeddingFingerprint(model, "regex");
      const space = ensureEmbedSpace(db, {
        modelId: model,
        formatFp: computeEmbeddingSpaceFingerprint(model),
        dimensions: 3,
      });
      commitDocumentManifest(db, {
        docHash: hash,
        spaceId: space.id,
        chunkerFp: fp,
        state: "complete",
        chunks: [{ seq: 0, pos: 0, len: content.length, inputHash: "doctor-test-input", embedding: new Float32Array([1, 0, 0]) }],
        mirrorLegacy: {
          model,
          embedFingerprint: fp,
          ensureLegacyVecTable: (dims) => store.internal.ensureVecTable(dims),
        },
      });
    } finally {
      await store.close();
    }

    const prevDbPath = tempDbPath;
    tempDbPath = docDbPath;
    try {
      const doctorRes = await runQmd(["doctor"]);
      expect(doctorRes.exitCode).toBe(0);
      expect(doctorRes.stdout).toContain("embedding backend unavailable");
      expect(doctorRes.stdout).not.toContain("qmd embed --force");

      // Astra R3 P2: Legacy sample with chunk_len = 0 (triggers chunkDocumentByTokens)
      // must also report backend unavailable rather than recommending `qmd embed --force`.
      const legacyStore = await createStore({
        dbPath: docDbPath,
        config: { collections: { docs: { projected: true } } },
      });
      try {
        legacyStore.internal.db.exec("UPDATE content_vectors SET chunk_len = 0");
      } finally {
        await legacyStore.close();
      }
      const legacyDoctorRes = await runQmd(["doctor"]);
      expect(legacyDoctorRes.exitCode).toBe(0);
      expect(legacyDoctorRes.stdout).toContain("embedding vector sample: embedding backend unavailable");
      expect(legacyDoctorRes.stdout).toContain("disable CI/QMD_DISABLE_LLM");
      expect(legacyDoctorRes.stdout).not.toContain("rebuild existing vectors");

      // Fable R3 #1: `qmd vsearch` against a vector index when embed backend is unavailable
      // must print a clear error on stderr and exit non-zero instead of printing "No results found." with exit 0.
      const { mkdirSync, writeFileSync } = await import("node:fs");
      const vsearchConfigDir = join(tempDir, "vsearch-config");
      mkdirSync(vsearchConfigDir, { recursive: true });
      writeFileSync(
        join(vsearchConfigDir, "index.yml"),
        `collections:\n  docs:\n    path: ${JSON.stringify(tempDir)}\n    pattern: "**/*.md"\n`,
      );
      const prevConfigDir = tempConfigDir;
      tempConfigDir = vsearchConfigDir;
      try {
        const vsearchRes = await runQmd(["vsearch", "--no-expand", "Doctor backend"]);
        expect(vsearchRes.exitCode).toBe(1);
        expect(vsearchRes.stderr).toContain("Vector search failed");
        expect(vsearchRes.stdout).not.toContain("No results found");
      } finally {
        tempConfigDir = prevConfigDir;
      }
    } finally {
      tempDbPath = prevDbPath;
    }
  });
});
