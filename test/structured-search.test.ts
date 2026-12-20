/**
 * structured-search.test.ts - Tests for structured search functionality
 *
 * Tests cover:
 * - ExpandedQuery type validation
 * - Basic structuredSearch function behavior
 *
 * Run with: bun test structured-search.test.ts
 */

import { describe, test, expect, beforeAll, afterAll, vi } from "vitest";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
  createStore,
  getEmbeddingFingerprint,
  hashContent,
  insertContent,
  insertDocument,
  structuredSearch,
  validateSemanticQuery,
  validateLexQuery,
  type Store,
} from "../src/store.js";
import { disposeDefaultLlamaCpp } from "../src/llm.js";

// =============================================================================
// structuredSearch Function Tests
// =============================================================================

describe("structuredSearch", () => {
  let testDir: string;
  let store: Store;
  const origConfigDir = process.env.QMD_CONFIG_DIR;

  beforeAll(async () => {
    testDir = await mkdtemp(join(tmpdir(), "qmd-structured-test-"));
    const testDbPath = join(testDir, "test.sqlite");
    const testConfigDir = await mkdtemp(join(testDir, "config-"));
    process.env.QMD_CONFIG_DIR = testConfigDir;
    store = createStore(testDbPath);
    const model = "test-structured-model";
    const fingerprint = getEmbeddingFingerprint(model);
    store.llm = {
      embedModelName: model,
      embed: vi.fn(async (text: string) => ({
        embedding: text.includes("semantic-only") ? [0, 1, 0] : [1, 0, 0],
        model,
      })),
    } as any;
    store.ensureVecTable(3);
    const now = "2026-06-01T00:00:00.000Z";
    for (let i = 0; i < 7; i++) {
      const body = `test structured document ${i} with matching evidence`;
      const hash = await hashContent(body);
      insertContent(store.db, hash, body, now);
      insertDocument(store.db, "docs", `doc-${i}.md`, `Doc ${i}`, hash, now, now);
      store.db.prepare(`INSERT INTO content_vectors
        (hash, seq, pos, chunk_len, model, embed_fingerprint, embedded_at) VALUES (?, 0, 0, ?, ?, ?, ?)`)
        .run(hash, body.length, model, fingerprint, now);
      store.db.prepare("INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)")
        .run(`${hash}_0`, new Float32Array([1 - i * 0.05, i * 0.05, 0]));
    }
    const hydeBody = "hypothetical passage about distributed consensus";
    const hydeHash = await hashContent(hydeBody);
    insertContent(store.db, hydeHash, hydeBody, now);
    insertDocument(store.db, "docs", "consensus.md", "Consensus", hydeHash, now, now);
    store.db.prepare(`INSERT INTO content_vectors
      (hash, seq, pos, chunk_len, model, embed_fingerprint, embedded_at) VALUES (?, 0, 0, ?, ?, ?, ?)`)
      .run(hydeHash, hydeBody.length, model, fingerprint, now);
    store.db.prepare("INSERT INTO vectors_vec (hash_seq, embedding) VALUES (?, ?)")
      .run(`${hydeHash}_0`, new Float32Array([0, 1, 0]));
  });

  afterAll(async () => {
    vi.restoreAllMocks();
    store.close();
    await disposeDefaultLlamaCpp();
    if (origConfigDir !== undefined) process.env.QMD_CONFIG_DIR = origConfigDir;
    else delete process.env.QMD_CONFIG_DIR;
    if (testDir) {
      await rm(testDir, { recursive: true, force: true });
    }
  });

  test("returns empty array for empty searches", async () => {
    const results = await structuredSearch(store, []);
    expect(results).toEqual([]);
  });

  test("returns empty array when no documents match", async () => {
    const results = await structuredSearch(store, [
      { type: "lex", query: "nonexistent-term-xyz123" }
    ], { skipRerank: true });
    expect(results).toEqual([]);
  });

  test("routes lex, vec, and hyde search types against populated documents", async () => {
    const lex = await structuredSearch(store, [{ type: "lex", query: "structured" }], { limit: 10, skipRerank: true, explain: true });
    expect(lex).toHaveLength(7);
    expect(lex[0]?.explain?.methods).toEqual(["bm25"]);

    const vec = await structuredSearch(store, [{ type: "vec", query: "structured evidence" }], { limit: 3, skipRerank: true, explain: true });
    expect(vec).toHaveLength(3);
    expect(vec[0]?.explain?.methods).toEqual(["vector"]);

    const hyde = await structuredSearch(store, [{ type: "hyde", query: "semantic-only consensus explanation" }], { limit: 1, skipRerank: true, explain: true });
    expect(hyde).toHaveLength(1);
    expect(hyde[0]?.file).toBe("qmd://docs/consensus.md");
    expect(hyde[0]?.explain?.methods).toEqual(["vector"]);
  });

  test("respects limit option on populated results", async () => {
    const all = await structuredSearch(store, [{ type: "lex", query: "test" }], { limit: 10, skipRerank: true });
    expect(all).toHaveLength(7);
    const limited = await structuredSearch(store, [{ type: "lex", query: "test" }], { limit: 5, skipRerank: true });
    expect(limited).toHaveLength(5);
  });

  test("respects minScore option on populated results", async () => {
    const all = await structuredSearch(store, [{ type: "lex", query: "test" }], { limit: 10, skipRerank: true });
    expect(all).toHaveLength(7);
    const filtered = await structuredSearch(store, [{ type: "lex", query: "test" }], { limit: 10, minScore: 0.5, skipRerank: true });
    // Rank 0 = 1/(0+1) = 1.0, rank 1 = 1/(1+1) = 0.5 (inclusive boundary), rank 2 = 0.333... (excluded).
    expect(filtered.map(r => r.score)).toEqual([1, 0.5]);
  });

  test("throws when lex query contains newline characters", async () => {
    await expect(structuredSearch(store, [
      { type: "lex", query: "foo\nbar", line: 3 }
    ])).rejects.toThrow(/Line 3 \(lex\):/);
  });

  test("throws when lex query has unmatched quote", async () => {
    await expect(structuredSearch(store, [
      { type: "lex", query: "\"unfinished phrase", line: 2 }
    ])).rejects.toThrow(/unmatched double quote/);
  });
});

// =============================================================================
// FTS Query Syntax Tests
// =============================================================================

describe("lex query syntax", () => {
  // Note: These test via CLI behavior since buildFTS5Query is not exported

  describe("validateSemanticQuery", () => {

    test("accepts plain natural language", () => {
      expect(validateSemanticQuery("how does error handling work")).toBeNull();
      expect(validateSemanticQuery("what is the CAP theorem")).toBeNull();
    });

    test("rejects negation at start of query", () => {
      expect(validateSemanticQuery("-redis connection pooling")).toContain("Negation");
    });

    test("rejects negation after space", () => {
      expect(validateSemanticQuery("performance -sports")).toContain("Negation");
    });

    test("rejects negated quoted phrase", () => {
      expect(validateSemanticQuery('-"exact phrase"')).toContain("Negation");
    });

    test("rejects multiple negations", () => {
      expect(validateSemanticQuery("error handling -java -python")).toContain("Negation");
    });

    test("rejects negation after leading whitespace", () => {
      expect(validateSemanticQuery("  -term at start")).toContain("Negation");
    });

    test("rejects negation after tab", () => {
      expect(validateSemanticQuery("foo\t-bar")).toContain("Negation");
    });

    test("accepts hyphenated compound words", () => {
      expect(validateSemanticQuery("long-lived server shared across clients")).toBeNull();
      expect(validateSemanticQuery("real-time voice processing pipeline")).toBeNull();
      expect(validateSemanticQuery("how does the rate-limiter handle burst traffic")).toBeNull();
      expect(validateSemanticQuery("self-hosted deployment options")).toBeNull();
      expect(validateSemanticQuery("multi-client session architecture")).toBeNull();
      expect(validateSemanticQuery("cross-platform compatibility")).toBeNull();
      expect(validateSemanticQuery("non-blocking I/O model")).toBeNull();
      expect(validateSemanticQuery("in-memory caching strategy")).toBeNull();
      expect(validateSemanticQuery("write-ahead log for crash recovery")).toBeNull();
      expect(validateSemanticQuery("copy-on-write semantics")).toBeNull();
    });

    test("accepts multiple hyphens in a phrase", () => {
      expect(validateSemanticQuery("state-of-the-art embedding models")).toBeNull();
      expect(validateSemanticQuery("end-to-end testing")).toBeNull();
      expect(validateSemanticQuery("man-in-the-middle attack prevention")).toBeNull();
    });

    test("accepts multiple hyphenated words in one query", () => {
      expect(validateSemanticQuery("built-in vs add-on features")).toBeNull();
    });

    test("accepts short hyphenated terms", () => {
      expect(validateSemanticQuery("A-B testing for ML models")).toBeNull();
      expect(validateSemanticQuery("e-commerce platform")).toBeNull();
    });

    test("accepts bare hyphen without word character", () => {
      expect(validateSemanticQuery("-")).toBeNull();
    });

    test("accepts hyde-style hypothetical answers", () => {
      expect(validateSemanticQuery(
        "The CAP theorem states that a distributed system cannot simultaneously provide consistency, availability, and partition tolerance."
      )).toBeNull();
    });

    test("accepts hyde with hyphenated words", () => {
      expect(validateSemanticQuery(
        "HTTP transport runs a single long-lived daemon shared across all clients, avoiding per-session model re-loading."
      )).toBeNull();
    });
  });

  describe("validateLexQuery", () => {
    test("accepts basic lex query", () => {
      expect(validateLexQuery("auth token")).toBeNull();
    });

    test("rejects newline", () => {
      expect(validateLexQuery("foo\nbar")).toContain("single line");
    });

    test("rejects unmatched quote", () => {
      expect(validateLexQuery("\"unfinished")).toContain("unmatched");
    });
  });
});
