import { expect, test } from "vitest";
import { selectLexicalChunk } from "../src/query.js";

type Chunk = { pos: number; text: string };

// The original quadratic implementation, kept verbatim as the equivalence oracle.
const stopWords = new Set("a an and are as at be by can did do does for from how i in is it of on or that the their this to was were what when where which who why will with you".split(" "));
function queryTerms(query: string): string[] {
  const words = [...new Set(query.toLowerCase().match(/[\p{L}\p{N}_]+/gu) ?? [])];
  const meaningful = words.filter(word => !stopWords.has(word));
  return (meaningful.length ? meaningful : words).slice(0, 64);
}
function referenceSelectLexicalChunk(chunks: Chunk[], body: string,
  highlighted: string, marker: string, intent?: string): Chunk | undefined {
  const compactLength = (text: string) => text.replace(/\s/gu, "").length;
  const ranges: { start: number; end: number }[] = [];
  let offset = 0;
  for (const [i, part] of highlighted.split(marker).entries()) {
    const end = offset + compactLength(part);
    if (i % 2 === 1) ranges.push({ start: offset, end });
    offset = end;
  }
  const intentTerms = queryTerms(intent ?? "");
  let sourcePos = 0, compactPos = 0;
  return chunks.map(chunk => {
    compactPos += compactLength(body.slice(sourcePos, chunk.pos));
    sourcePos = chunk.pos;
    const end = compactPos + compactLength(chunk.text);
    const matches = ranges.reduce((sum, range) => sum + Math.max(0,
      Math.min(end, range.end) - Math.max(compactPos, range.start)) / Math.max(1, range.end - range.start), 0);
    const lower = chunk.text.toLowerCase();
    const intentMatches = intentTerms.filter(term => lower.includes(term)).length;
    return { chunk, matches, intentMatches };
  }).sort((a, b) => b.matches - a.matches || b.intentMatches - a.intentMatches || a.chunk.pos - b.chunk.pos)[0]?.chunk;
}

test("selectLexicalChunk matches the original selection on randomized inputs", () => {
  let seed = 0x5eed;
  const random = () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const int = (max: number) => Math.floor(random() * max);
  const pick = <T>(items: readonly T[]): T => items[int(items.length)]!;
  // Every JS `\s` code unit, near-miss neighbours (NEL, ZWSP, U+180E), CJK, astral pairs and lone surrogates.
  const whitespace = "\t\n\v\f\r                  　﻿";
  const other = ["\u0008", "\u000e", "\u001f", "!", "\u0085", "\u009f", "¡", "ᙿ", "ᚁ", "᠎",
    "῿", "​", "‧", "‪", "‮", "‰", "⁞", "⁠", "⿿", "、", "﻾", "￿",
    "日本", "検索", "😀", "\ud800", "\udfff"];
  const words = ["alpha", "beta", "Gamma", "delta", "the", "and"];
  const token = () => {
    const roll = random();
    return roll < 0.35 ? pick(words) : roll < 0.7 ? pick([...whitespace]) : pick(other);
  };
  const text = (count: number) => Array.from({ length: count }, token).join("");
  const marker = "qmd-match-marker";

  for (let iteration = 0; iteration < 3000; iteration++) {
    const body = text(int(80));
    // Chunks are mostly ascending and overlapping; some text diverges from the body, repeats or moves backward.
    const chunks: Chunk[] = [];
    let pos = 0;
    for (let count = int(8); count > 0; count--) {
      pos = random() < 0.1 ? int(body.length + 5) : pos + int(25);
      const length = int(40);
      const chunkText = random() < 0.2 ? text(int(10)) : body.slice(pos, pos + length);
      chunks.push({ pos, text: chunkText });
      if (random() < 0.15) chunks.push({ pos, text: chunkText });
      pos = Math.max(0, pos - int(10));
    }
    const highlighted = Array.from({ length: int(10) }, () => text(int(12))).join(marker);
    const intent = random() < 0.5 ? undefined : Array.from({ length: int(4) }, () => pick(words)).join(" ");
    expect(selectLexicalChunk(chunks, body, highlighted, marker, intent))
      .toBe(referenceSelectLexicalChunk(chunks, body, highlighted, marker, intent));
  }
});

test("selectLexicalChunk treats an empty marker as no matches instead of looping", () => {
  const chunks: Chunk[] = [{ pos: 0, text: "alpha beta" }, { pos: 11, text: "gamma delta" }];
  const body = "alpha beta gamma delta";
  expect(selectLexicalChunk(chunks, body, body, "")).toBe(chunks[0]);
  expect(selectLexicalChunk(chunks, body, body, "", "delta")).toBe(chunks[1]);
});
