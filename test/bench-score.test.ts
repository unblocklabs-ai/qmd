/**
 * Tests for the benchmark scoring functions.
 */

import { describe, test, expect } from "vitest";
import { normalizePath, pathsMatch, scoreResults } from "../src/bench/score.js";

describe("normalizePath", () => {
  test("lowercases path", () => {
    expect(normalizePath("Resources/Concepts/Context Engineering.md"))
      .toBe("resources/concepts/context engineering.md");
  });

  test("strips qmd:// prefix", () => {
    expect(normalizePath("qmd://collection/docs/readme.md"))
      .toBe("docs/readme.md");
  });

  test("strips leading/trailing slashes", () => {
    expect(normalizePath("/docs/readme.md/")).toBe("docs/readme.md");
  });

  test("handles plain filename", () => {
    expect(normalizePath("readme.md")).toBe("readme.md");
  });

  test("normalizes backslashes", () => {
    expect(normalizePath("Docs\\Nested\\Readme.md")).toBe("docs/nested/readme.md");
  });
});

describe("pathsMatch", () => {
  test("exact match", () => {
    expect(pathsMatch("docs/readme.md", "docs/readme.md")).toBe(true);
  });

  test("case-insensitive match", () => {
    expect(pathsMatch("Docs/README.md", "docs/readme.md")).toBe(true);
  });

  test("suffix match (result is longer)", () => {
    expect(pathsMatch("/full/path/docs/readme.md", "docs/readme.md")).toBe(true);
  });

  test("suffix match (expected is longer)", () => {
    expect(pathsMatch("readme.md", "docs/readme.md")).toBe(true);
  });

  test("qmd:// prefix handled", () => {
    expect(pathsMatch("qmd://col/docs/readme.md", "docs/readme.md")).toBe(true);
  });

  test("different files don't match", () => {
    expect(pathsMatch("docs/readme.md", "docs/other.md")).toBe(false);
  });

  test("requires path-component boundary on suffix matches", () => {
    expect(pathsMatch("meeting-notes.md", "notes.md")).toBe(false);
    expect(pathsMatch("docs/meeting-notes.md", "notes.md")).toBe(false);
    expect(pathsMatch("notes.md", "docs/meeting-notes.md")).toBe(false);
    expect(pathsMatch("docs/notes.md", "notes.md")).toBe(true);
    expect(pathsMatch("", "notes.md")).toBe(false);
  });
});

describe("scoreResults", () => {
  test("perfect score: all expected in top-k", () => {
    const result = scoreResults(
      ["a.md", "b.md", "c.md"],
      ["a.md", "b.md"],
      2,
    );
    expect(result.precision_at_k).toBe(1);
    expect(result.recall).toBe(1);
    expect(result.mrr).toBe(1);
    expect(result.f1).toBe(1);
    expect(result.hits_at_k).toBe(2);
  });

  test("zero score: none found", () => {
    const result = scoreResults(
      ["x.md", "y.md", "z.md"],
      ["a.md", "b.md"],
      2,
    );
    expect(result.precision_at_k).toBe(0);
    expect(result.recall).toBe(0);
    expect(result.mrr).toBe(0);
    expect(result.f1).toBe(0);
    expect(result.hits_at_k).toBe(0);
  });

  test("partial: found outside top-k", () => {
    const result = scoreResults(
      ["x.md", "y.md", "a.md"],
      ["a.md"],
      1,
    );
    expect(result.precision_at_k).toBe(0); // not in top-1
    expect(result.recall).toBe(1); // found somewhere
    expect(result.mrr).toBeCloseTo(1 / 3); // rank 3
    expect(result.hits_at_k).toBe(0);
  });

  test("MRR: first relevant at rank 2", () => {
    const result = scoreResults(
      ["x.md", "a.md", "b.md"],
      ["a.md", "b.md"],
      3,
    );
    expect(result.mrr).toBeCloseTo(0.5); // 1/2
  });

  test("reports recall@1/3/5 and matched documents", () => {
    const result = scoreResults(
      ["x.md", "qmd://concepts/a.md", "docs/b.md", "docs/c.md", "docs/d.md"],
      ["concepts/a.md", "b.md", "missing.md"],
      3,
    );

    expect(result.recall_at_1).toBe(0);
    expect(result.recall_at_3).toBeCloseTo(2 / 3);
    expect(result.recall_at_5).toBeCloseTo(2 / 3);
    expect(result.matched_files).toEqual(["concepts/a.md", "b.md"]);
    expect(result.unmatched_expected_files).toEqual(["missing.md"]);
  });

  test("empty results", () => {
    const result = scoreResults([], ["a.md"], 1);
    expect(result.precision_at_k).toBe(0);
    expect(result.recall).toBe(0);
    expect(result.mrr).toBe(0);
  });

  test("empty expected", () => {
    const result = scoreResults(["a.md"], [], 1);
    expect(result.precision_at_k).toBe(0);
    expect(result.recall).toBe(0);
  });

  test("does not match partial filename suffix and keeps metrics in [0, 1]", () => {
    const result = scoreResults(
      ["meeting-notes.md"],
      ["notes.md", "docs/notes.md"],
      1,
    );
    expect(result.hits_at_k).toBe(0);
    expect(result.precision_at_k).toBe(0);
    expect(result.recall).toBe(0);
    expect(result.f1).toBe(0);
  });

  test("matches 1-to-1 so one result cannot inflate P@1 or F1 above 1.0", () => {
    const result = scoreResults(
      ["notes.md"],
      ["a/notes.md", "b/notes.md"],
      1,
    );
    expect(result.hits_at_k).toBe(1);
    expect(result.precision_at_k).toBe(1);
    expect(result.recall_at_k).toBe(0.5);
    expect(result.recall).toBe(0.5);
    expect(result.recall_at_1).toBe(0.5);
    expect(result.f1).toBeLessThanOrEqual(1);
    expect(result.matched_files).toEqual(["a/notes.md"]);
    expect(result.unmatched_expected_files).toEqual(["b/notes.md"]);
  });

  test("prefers exact matches over suffix matches during 1-to-1 pairing", () => {
    const result = scoreResults(
      ["notes.md", "b/notes.md"],
      ["b/notes.md", "a/notes.md"],
      2,
    );
    expect(result.hits_at_k).toBe(2);
    expect(result.precision_at_k).toBe(1);
    expect(result.recall).toBe(1);
    expect(result.matched_files).toEqual(["b/notes.md", "a/notes.md"]);
  });

  test("deduplicates repeated results and expected entries", () => {
    const dupResults = scoreResults(
      ["notes.md", "qmd://col/notes.md"],
      ["a/notes.md", "b/notes.md"],
      2,
    );
    expect(dupResults.hits_at_k).toBe(1);
    expect(dupResults.precision_at_k).toBe(0.5);
    expect(dupResults.recall).toBe(0.5);

    const dupExpected = scoreResults(
      ["docs/notes.md"],
      ["docs/notes.md", "Docs/NOTES.md"],
      1,
    );
    expect(dupExpected.hits_at_k).toBe(1);
    expect(dupExpected.precision_at_k).toBe(1);
    expect(dupExpected.recall).toBe(1);
    expect(dupExpected.matched_files).toEqual(["docs/notes.md"]);
    expect(dupExpected.unmatched_expected_files).toEqual([]);
  });

  test("computes true Precision@k as hitsAtK / topK and F1 from Precision@k and Recall@k", () => {
    const top5 = scoreResults(
      ["x.md", "a.md", "y.md", "z.md", "w.md"],
      ["a.md"],
      5,
    );
    expect(top5.hits_at_k).toBe(1);
    expect(top5.precision_at_k).toBeCloseTo(0.2);
    expect(top5.recall_at_k).toBe(1);
    expect(top5.recall_at_5).toBe(1);
    expect(top5.recall).toBe(1);
    expect(top5.f1).toBeCloseTo(1 / 3);

    const top1 = scoreResults(
      ["a.md", "b.md"],
      ["a.md", "b.md"],
      1,
    );
    expect(top1.precision_at_k).toBe(1);
    expect(top1.recall_at_k).toBe(0.5);
    expect(top1.recall).toBe(1);
    expect(top1.f1).toBeCloseTo(2 / 3);
  });
});
