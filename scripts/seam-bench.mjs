#!/usr/bin/env node
/**
 * Offline Seam Baseline Harness (Phase 0)
 *
 * Measures deterministic local baselines for core indexing and vector-scan seams
 * using temp directories and an offline deterministic fake embedder (zero real
 * GGUF/native model loads):
 *   1. Transcript append: 300-message projected session + 1 appended message
 *   2. Unchanged tree update(): 200-file filesystem collection, 2nd unchanged update()
 *   3. Dense allowlist vs unfiltered vector scan: 22,000-doc corpus (default), 95%-dense allowedPaths
 *   4. Missing root update(): collection root removed before update()
 *
 * Usage:
 *   node scripts/seam-bench.mjs [--allowlist-docs=22000]
 *   bun scripts/seam-bench.mjs [--allowlist-docs=22000]
 */

import { createHash } from "node:crypto";
import { existsSync } from "node:fs";
import { mkdir, mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

const ROOT = fileURLToPath(new URL("..", import.meta.url));
const DIST_INDEX = resolve(ROOT, "dist/index.js");
const DIST_LLM = resolve(ROOT, "dist/llm.js");
const DIST_STORE = resolve(ROOT, "dist/store.js");

if (!existsSync(DIST_INDEX) || !existsSync(DIST_LLM) || !existsSync(DIST_STORE)) {
  console.error("Missing dist/ build artifacts — run `bun run build` (or `npm run build`) first.");
  process.exit(1);
}

const { createStore, openReadOnlyVectorScanner } = await import(DIST_INDEX);
const { setDefaultLlamaCpp } = await import(DIST_LLM);
const { getEmbeddingFingerprint } = await import(DIST_STORE);

const FAKE_MODEL = "fake-deterministic-embed-v1";
const EMBED_DIMS = 256;

function parseAllowlistDocsArg(argv) {
  const arg = argv.find(a => a.startsWith("--allowlist-docs="));
  if (!arg) return 22000;
  const parsed = Number.parseInt(arg.slice("--allowlist-docs=".length), 10);
  if (!Number.isFinite(parsed) || parsed < 20) {
    console.error(`Invalid --allowlist-docs value: ${arg}`);
    process.exit(2);
  }
  return parsed;
}

function deterministicVector(text, dims = EMBED_DIMS) {
  const vec = new Float32Array(dims);
  // Deterministic FNV-1a-derived projection into `dims` coordinates
  let h1 = 0x811c9dc5;
  let h2 = 0x9e3779b9;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ (c + i), 0x85ebca6b) >>> 0;
    vec[(h1 + i) & (dims - 1)] += ((h2 & 0xff) / 127.5) - 1;
  }
  let norm = 0;
  for (let i = 0; i < dims; i++) norm += vec[i] * vec[i];
  const inv = norm > 0 ? 1 / Math.sqrt(norm) : 1 / Math.sqrt(dims);
  for (let i = 0; i < dims; i++) vec[i] = norm > 0 ? vec[i] * inv : inv;
  return vec;
}

function createOfflineFakeLlm() {
  const stats = { embedCalls: 0, embedBatchInvocations: 0 };
  const llm = {
    embedModelName: FAKE_MODEL,
    async tokenize(text) {
      // ~4 chars/token approximation for deterministic offline chunking
      return new Array(Math.max(1, Math.ceil(text.length / 4))).fill(1);
    },
    async embed(text) {
      stats.embedCalls += 1;
      return { embedding: Array.from(deterministicVector(text)), model: FAKE_MODEL };
    },
    async embedBatch(texts) {
      stats.embedBatchInvocations += 1;
      stats.embedCalls += texts.length;
      return texts.map(text => ({
        embedding: Array.from(deterministicVector(text)),
        model: FAKE_MODEL,
      }));
    },
    async withEmbeddingPool(operation) {
      return await operation();
    },
    async dispose() {},
  };
  return { llm, stats };
}

function roundMs(ms) {
  return Math.round(ms * 100) / 100;
}

function median(values) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0
    ? (sorted[mid - 1] + sorted[mid]) / 2
    : sorted[mid];
}

function buildTranscript(messageCount) {
  const lines = ["# Projected Session Transcript", ""];
  for (let i = 1; i <= messageCount; i++) {
    const speaker = i % 2 === 1 ? "User" : "Assistant";
    lines.push(`## Turn ${i} — ${speaker}`);
    lines.push(
      `Message ${i}: discussing milestone ${i % 17}, deployment checklist item ${i}, ` +
      `and verification trace token-session-${String(i).padStart(4, "0")} across services.`,
    );
    lines.push("");
  }
  return lines.join("\n");
}

async function benchTranscriptAppend(workDir, fakeLlm, stats) {
  const dbPath = join(workDir, "transcript-append.sqlite");
  const store = await createStore({
    dbPath,
    config: {
      models: { embed: FAKE_MODEL },
      collections: { sessions: { projected: true } },
    },
  });
  store.internal.llm = fakeLlm;
  try {
    stats.embedCalls = 0;
    stats.embedBatchInvocations = 0;
    const initialContent = buildTranscript(300);
    const t0 = performance.now();
    await store.syncProjectedCollection(
      "sessions",
      [{ path: "session-001.md", content: initialContent }],
      { embed: false },
    );
    await store.embed({ chunkStrategy: "semantic" });
    const initialDurationMs = roundMs(performance.now() - t0);
    const initialEmbedCalls = stats.embedCalls;

    stats.embedCalls = 0;
    stats.embedBatchInvocations = 0;

    // Exercise unblock-memory's real sequence: sync(embed: false) -> purge -> embed().
    const appendedContent = buildTranscript(301);
    const t1 = performance.now();
    await store.syncProjectedCollection(
      "sessions",
      [{ path: "session-001.md", content: appendedContent }],
      { embed: false },
    );
    store.internal.cleanupOrphanedVectors();
    store.internal.cleanupOrphanedContent();
    await store.embed({ chunkStrategy: "semantic" });
    const appendDurationMs = roundMs(performance.now() - t1);
    const appendEmbedCalls = stats.embedCalls;

    return {
      messagesInitial: 300,
      messagesAfterAppend: 301,
      initialEmbedCalls,
      appendEmbedCalls,
      initialDurationMs,
      appendDurationMs,
    };
  } finally {
    await store.close();
  }
}

async function benchUnchangedTreeUpdate(workDir) {
  const treeDir = join(workDir, "tree-200");
  const fileCount = 200;
  const subdirs = 10;
  for (let d = 0; d < subdirs; d++) {
    await mkdir(join(treeDir, `dir-${String(d).padStart(2, "0")}`), { recursive: true });
  }
  for (let i = 0; i < fileCount; i++) {
    const dir = join(treeDir, `dir-${String(i % subdirs).padStart(2, "0")}`);
    const body = [
      `# Document ${i}`,
      "",
      `Overview for document ${i} in bucket ${i % subdirs}.`,
      "",
      "Lorem ipsum detail line for realistic file hashing overhead. ".repeat(20),
    ].join("\n");
    await writeFile(join(dir, `doc-${String(i).padStart(3, "0")}.md`), body, "utf8");
  }

  const dbPath = join(workDir, "unchanged-tree.sqlite");
  const store = await createStore({
    dbPath,
    config: {
      collections: {
        docs: { path: treeDir, pattern: "**/*.md" },
      },
    },
  });
  try {
    const first = await store.update();
    const t0 = performance.now();
    const second = await store.update();
    const durationMs = roundMs(performance.now() - t0);
    return {
      files: fileCount,
      initialIndexed: first.indexed,
      unchanged: second.unchanged,
      updated: second.updated,
      removed: second.removed,
      durationMs,
    };
  } finally {
    await store.close();
  }
}

async function benchDenseAllowlistVectorScan(workDir, docCount) {
  const allowedCount = Math.floor(docCount * 0.95);
  const iterations = 10;
  const dbPath = join(workDir, "vector-scan.sqlite");

  const store = await createStore({
    dbPath,
    config: {
      models: { embed: FAKE_MODEL },
      collections: { corpus: { projected: true } },
    },
  });

  const allPaths = new Array(docCount);
  const buildStart = performance.now();
  try {
    const db = store.internal.db;
    store.internal.ensureVecTable(EMBED_DIMS);
    const fingerprint = getEmbeddingFingerprint(FAKE_MODEL, "regex");
    const now = new Date().toISOString();

    const insertContent = db.prepare(
      "INSERT OR IGNORE INTO content (hash, doc, created_at) VALUES (?, ?, ?)",
    );
    const insertDoc = db.prepare(
      "INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active) VALUES (?, ?, ?, ?, ?, ?, 1)",
    );
    const insertMeta = db.prepare(
      "INSERT INTO content_vectors (hash, seq, pos, chunk_len, model, embed_fingerprint, total_chunks, embedded_at) VALUES (?, 0, 0, ?, ?, ?, 1, ?)",
    );
    const insertVec = db.prepare(
      "INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)",
    );

    const seed = db.transaction(() => {
      for (let i = 0; i < docCount; i++) {
        const path = `bucket-${String(i % 40).padStart(2, "0")}/doc-${String(i).padStart(5, "0")}.md`;
        allPaths[i] = path;
        const title = `Synthetic Note ${i}`;
        const body = `# ${title}\n\nTopic ${i % 80} architecture decision record for service-${i % 23} revision ${i}.`;
        const hash = createHash("sha256").update(body).digest("hex");
        const vec = deterministicVector(body, EMBED_DIMS);

        insertContent.run(hash, body, now);
        insertDoc.run("corpus", path, title, hash, now, now);
        insertMeta.run(hash, body.length, FAKE_MODEL, fingerprint, now);
        insertVec.run(`${hash}_0`, vec);
      }
    });
    seed();
  } finally {
    await store.close();
  }
  const setupDurationMs = roundMs(performance.now() - buildStart);

  const allowedPaths = { corpus: allPaths.slice(0, allowedCount) };
  const queryVec = Array.from(deterministicVector("architecture decision record for service-5", EMBED_DIMS));

  const scanner = openReadOnlyVectorScanner(dbPath);
  try {
    // Warmup
    for (let i = 0; i < 2; i++) {
      scanner.scanVector({ embedding: queryVec, model: FAKE_MODEL, limit: 20, collections: ["corpus"] });
      scanner.scanVector({ embedding: queryVec, model: FAKE_MODEL, limit: 20, collections: ["corpus"], allowedPaths });
    }

    const unfilteredSamples = [];
    const denseAllowlistSamples = [];
    const unfilteredKnnSamples = [];
    const denseAllowlistKnnSamples = [];
    let unfilteredHits = 0;
    let denseAllowlistHits = 0;

    for (let i = 0; i < iterations; i++) {
      let uKnnMs = 0;
      const u0 = performance.now();
      const uRes = scanner.scanVector({
        embedding: queryVec,
        model: FAKE_MODEL,
        limit: 20,
        collections: ["corpus"],
        trace: (t) => {
          if (t.stage === "vector_scan_knn") uKnnMs += t.durationMs;
        },
      });
      unfilteredSamples.push(performance.now() - u0);
      unfilteredKnnSamples.push(uKnnMs);
      unfilteredHits = uRes.length;

      let aKnnMs = 0;
      const a0 = performance.now();
      const aRes = scanner.scanVector({
        embedding: queryVec,
        model: FAKE_MODEL,
        limit: 20,
        collections: ["corpus"],
        allowedPaths,
        trace: (t) => {
          if (t.stage === "vector_scan_knn") aKnnMs += t.durationMs;
        },
      });
      denseAllowlistSamples.push(performance.now() - a0);
      denseAllowlistKnnSamples.push(aKnnMs);
      denseAllowlistHits = aRes.length;
    }

    const unfilteredMedianMs = roundMs(median(unfilteredSamples));
    const denseAllowlistMedianMs = roundMs(median(denseAllowlistSamples));
    const unfilteredMeanMs = roundMs(unfilteredSamples.reduce((a, b) => a + b, 0) / iterations);
    const denseAllowlistMeanMs = roundMs(denseAllowlistSamples.reduce((a, b) => a + b, 0) / iterations);
    const unfilteredKnnMedianMs = roundMs(median(unfilteredKnnSamples));
    const denseAllowlistKnnMedianMs = roundMs(median(denseAllowlistKnnSamples));

    return {
      docs: docCount,
      dims: EMBED_DIMS,
      allowedCount,
      density: allowedCount / docCount,
      iterations,
      setupDurationMs,
      unfilteredMedianMs,
      unfilteredMeanMs,
      denseAllowlistMedianMs,
      denseAllowlistMeanMs,
      slowdownRatio: unfilteredMedianMs > 0
        ? Math.round((denseAllowlistMedianMs / unfilteredMedianMs) * 100) / 100
        : null,
      unfilteredKnnMedianMs,
      denseAllowlistKnnMedianMs,
      knnSlowdownRatio: unfilteredKnnMedianMs > 0
        ? Math.round((denseAllowlistKnnMedianMs / unfilteredKnnMedianMs) * 100) / 100
        : null,
      unfilteredHits,
      denseAllowlistHits,
    };
  } finally {
    scanner.close();
  }
}

async function benchMissingRootUpdate(workDir) {
  const rootDir = join(workDir, "ephemeral-root");
  await mkdir(rootDir, { recursive: true });
  const fileCount = 10;
  for (let i = 0; i < fileCount; i++) {
    await writeFile(join(rootDir, `note-${i}.md`), `# Note ${i}\n\nBody ${i}.\n`, "utf8");
  }

  const dbPath = join(workDir, "missing-root.sqlite");
  const store = await createStore({
    dbPath,
    config: {
      collections: {
        ephemeral: { path: rootDir, pattern: "**/*.md" },
      },
    },
  });
  try {
    await store.update();
    const beforeCols = await store.listCollections();
    const activeBefore = beforeCols.find(c => c.name === "ephemeral")?.active_count ?? 0;

    await rm(rootDir, { recursive: true, force: true });

    let removed = 0;
    let threw = false;
    let error = null;
    try {
      const updateResult = await store.update();
      removed = updateResult.removed;
    } catch (err) {
      threw = true;
      error = err instanceof Error ? err.message : String(err);
    }

    const afterCols = await store.listCollections();
    const activeAfter = afterCols.find(c => c.name === "ephemeral")?.active_count ?? 0;

    return {
      activeBefore,
      activeAfter,
      removed,
      threw,
      error,
    };
  } finally {
    await store.close();
  }
}

const allowlistDocs = parseAllowlistDocsArg(process.argv.slice(2));
const workDir = await mkdtemp(join(tmpdir(), "qmd-seam-bench-"));
const { llm: fakeLlm, stats: fakeStats } = createOfflineFakeLlm();
setDefaultLlamaCpp(fakeLlm);
try {
  const report = {
    runtime: typeof Bun !== "undefined" ? `bun ${Bun.version}` : `node ${process.version}`,
    timestamp: new Date().toISOString(),
    baselines: {
      transcriptAppend: await benchTranscriptAppend(workDir, fakeLlm, fakeStats),
      unchangedTreeUpdate: await benchUnchangedTreeUpdate(workDir),
      denseAllowlistVectorScan: await benchDenseAllowlistVectorScan(workDir, allowlistDocs),
      missingRootUpdate: await benchMissingRootUpdate(workDir),
    },
  };
  console.log(JSON.stringify(report, null, 2));
} finally {
  setDefaultLlamaCpp(null);
  await rm(workDir, { recursive: true, force: true });
}
