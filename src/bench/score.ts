/**
 * Scoring functions for the QMD benchmark harness.
 *
 * Computes precision@k, recall, MRR, and F1 for search results
 * against ground-truth expected files.
 */

/**
 * Normalize a file path for comparison.
 * Normalizes backslashes, strips qmd:// prefix, lowercases, and trims slashes.
 */
export function normalizePath(p: string): string {
  let normalized = p.replace(/\\/g, "/");
  if (normalized.startsWith("qmd://")) {
    // qmd://collection/docs/readme.md → docs/readme.md
    const withoutScheme = normalized.slice("qmd://".length);
    const slashIdx = withoutScheme.indexOf("/");
    normalized = slashIdx >= 0 ? withoutScheme.slice(slashIdx + 1) : withoutScheme;
  }
  return normalized.toLowerCase().replace(/^\/+|\/+$/g, "");
}

function normalizedPathsMatch(nr: string, ne: string): boolean {
  if (!nr || !ne) return false;
  return nr === ne || nr.endsWith(`/${ne}`) || ne.endsWith(`/${nr}`);
}

/**
 * Check if two paths refer to the same file.
 * Handles different path formats by comparing normalized path-component suffixes.
 */
export function pathsMatch(result: string, expected: string): boolean {
  return normalizedPathsMatch(normalizePath(result), normalizePath(expected));
}

type NormalizedEntry = {
  original: string;
  normalized: string;
};

function deduplicatePaths(paths: readonly string[]): NormalizedEntry[] {
  const seen = new Set<string>();
  const out: NormalizedEntry[] = [];
  for (const original of paths) {
    const normalized = normalizePath(original);
    if (!normalized || seen.has(normalized)) continue;
    seen.add(normalized);
    out.push({ original, normalized });
  }
  return out;
}

/**
 * Match deduplicated results against deduplicated expected files 1-to-1.
 * Exact normalized path matches are locked in first; remaining entries are
 * paired with maximum bipartite matching over component-boundary suffixes so
 * a single returned document can never count as more than one hit.
 */
function matchExpectedIndices(
  results: readonly NormalizedEntry[],
  expected: readonly NormalizedEntry[],
): Set<number> {
  const matchedResult = new Set<number>();
  const matchedExpected = new Set<number>();

  // Pass 1: exact normalized path matches take priority
  const expectedByNormalized = new Map<string, number>();
  for (let ei = 0; ei < expected.length; ei++) {
    expectedByNormalized.set(expected[ei]!.normalized, ei);
  }
  for (let ri = 0; ri < results.length; ri++) {
    const ei = expectedByNormalized.get(results[ri]!.normalized);
    if (ei !== undefined) {
      matchedResult.add(ri);
      matchedExpected.add(ei);
    }
  }

  // Pass 2: maximum 1-to-1 suffix matching for remaining entries
  const unmatchedResults: number[] = [];
  for (let ri = 0; ri < results.length; ri++) {
    if (!matchedResult.has(ri)) unmatchedResults.push(ri);
  }
  const unmatchedExpected: number[] = [];
  for (let ei = 0; ei < expected.length; ei++) {
    if (!matchedExpected.has(ei)) unmatchedExpected.push(ei);
  }

  if (unmatchedResults.length > 0 && unmatchedExpected.length > 0) {
    const matchedByExpected = new Map<number, number>(); // expectedIdx -> resultIdx

    const tryAugment = (ri: number, visitedExpected: Set<number>): boolean => {
      const nr = results[ri]!.normalized;
      for (const ei of unmatchedExpected) {
        if (visitedExpected.has(ei)) continue;
        if (!normalizedPathsMatch(nr, expected[ei]!.normalized)) continue;
        visitedExpected.add(ei);
        const currentRi = matchedByExpected.get(ei);
        if (currentRi === undefined || tryAugment(currentRi, visitedExpected)) {
          matchedByExpected.set(ei, ri);
          return true;
        }
      }
      return false;
    };

    for (const ri of unmatchedResults) {
      tryAugment(ri, new Set<number>());
    }
    for (const ei of matchedByExpected.keys()) {
      matchedExpected.add(ei);
    }
  }

  return matchedExpected;
}

type ScoreMetrics = {
  precision_at_k: number;
  recall: number;
  recall_at_k: number;
  recall_at_1: number;
  recall_at_3: number;
  recall_at_5: number;
  mrr: number;
  f1: number;
  hits_at_k: number;
  matched_files: string[];
  unmatched_expected_files: string[];
};

function hitsWithin(
  uniqueResults: readonly NormalizedEntry[],
  uniqueExpected: readonly NormalizedEntry[],
  k: number,
): number {
  const cutoff = Math.max(0, Math.floor(k));
  if (cutoff === 0 || uniqueResults.length === 0 || uniqueExpected.length === 0) {
    return 0;
  }
  return matchExpectedIndices(uniqueResults.slice(0, cutoff), uniqueExpected).size;
}

/**
 * Score a set of search results against expected files.
 */
export function scoreResults(
  resultFiles: string[],
  expectedFiles: string[],
  topK: number,
): ScoreMetrics {
  const uniqueResults = deduplicatePaths(resultFiles);
  const uniqueExpected = deduplicatePaths(expectedFiles);
  const k = Math.max(0, Math.floor(topK));
  const expectedCount = uniqueExpected.length;

  // Count unique 1-to-1 hits in top-k
  const hitsAtK = hitsWithin(uniqueResults, uniqueExpected, k);

  // Full-depth 1-to-1 matches across all returned results
  const matchedAll = matchExpectedIndices(uniqueResults, uniqueExpected);
  const matchedFiles: string[] = [];
  const unmatchedExpectedFiles: string[] = [];

  for (let ei = 0; ei < uniqueExpected.length; ei++) {
    if (matchedAll.has(ei)) {
      matchedFiles.push(uniqueExpected[ei]!.original);
    } else {
      unmatchedExpectedFiles.push(uniqueExpected[ei]!.original);
    }
  }

  // MRR: reciprocal rank of first relevant deduplicated result
  let mrr = 0;
  for (let i = 0; i < uniqueResults.length; i++) {
    const nr = uniqueResults[i]!.normalized;
    if (uniqueExpected.some(e => normalizedPathsMatch(nr, e.normalized))) {
      mrr = 1 / (i + 1);
      break;
    }
  }

  const precision_at_k = k > 0 && expectedCount > 0 ? hitsAtK / k : 0;
  const recall_at_k = expectedCount > 0 ? hitsAtK / expectedCount : 0;
  const recall = expectedCount > 0 ? matchedFiles.length / expectedCount : 0;
  const recall_at_1 = expectedCount > 0 ? hitsWithin(uniqueResults, uniqueExpected, 1) / expectedCount : 0;
  const recall_at_3 = expectedCount > 0 ? hitsWithin(uniqueResults, uniqueExpected, 3) / expectedCount : 0;
  const recall_at_5 = expectedCount > 0 ? hitsWithin(uniqueResults, uniqueExpected, 5) / expectedCount : 0;
  const f1 = precision_at_k + recall_at_k > 0
    ? 2 * (precision_at_k * recall_at_k) / (precision_at_k + recall_at_k)
    : 0;

  return {
    precision_at_k,
    recall,
    recall_at_k,
    recall_at_1,
    recall_at_3,
    recall_at_5,
    mrr,
    f1,
    hits_at_k: hitsAtK,
    matched_files: matchedFiles,
    unmatched_expected_files: unmatchedExpectedFiles,
  };
}
