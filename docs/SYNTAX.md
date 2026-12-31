# QMD Query Syntax

QMD queries are structured documents with typed sub-queries. Each line specifies a search type and query text.

## Grammar

```ebnf
query          = plain_query | query_document ;
plain_query    = text ;
query_document = [ intent_line ] { typed_line } ;
intent_line    = "intent:" text newline ;
typed_line     = type ":" text newline ;
type           = "lex" | "vec" | "hyde" ;
text           = quoted_phrase | plain_text ;
quoted_phrase  = '"' { character } '"' ;
plain_text     = { character } ;
newline        = "\n" ;
```

## Query Types

| Type | Method | Description |
|------|--------|-------------|
| `lex` | BM25 | Keyword search with exact matching |
| `vec` | Vector | Semantic similarity search |
| `hyde` | Vector | Hypothetical document embedding |

## Default Behavior

A plain natural-language query retrieves vector and BM25 candidates directly, then ranks deduplicated excerpts with the decision model. It does not call a local expansion model.

```
how does authentication work
```

## Lex Query Syntax

Lex queries support special syntax for precise keyword matching:

```ebnf
lex_query   = { lex_term } ;
lex_term    = negation | phrase | word ;
negation    = "-" ( phrase | word ) ;
phrase      = '"' { character } '"' ;
word        = { letter | digit | "'" } ;
```

| Syntax | Meaning | Example |
|--------|---------|---------|
| `word` | Prefix match | `perf` matches "performance" |
| `"phrase"` | Exact phrase | `"rate limiter"` |
| `-word` | Exclude term | `-sports` |
| `-"phrase"` | Exclude phrase | `-"test data"` |

### Examples

```
lex: CAP theorem consistency
lex: "machine learning" -"deep learning"
lex: auth -oauth -saml
```

## Vec Query Syntax

Vec queries are natural language questions. No special syntax — just write what you're looking for.

```
vec: how does the rate limiter handle burst traffic
vec: what is the tradeoff between consistency and availability
```

## Hyde Query Syntax

Hyde queries are hypothetical answer passages (50-100 words). Write what you expect the answer to look like.

```
hyde: The rate limiter uses a sliding window algorithm with a 60-second window. When a client exceeds 100 requests per minute, subsequent requests return 429 Too Many Requests.
```

## Multi-Line Queries

Combine multiple query types in benchmark fixture query documents for best recall:

```
lex: rate limiter algorithm
vec: how does rate limiting work in the API
hyde: The API implements rate limiting using a token bucket algorithm...
```

## Intent

An optional `intent:` line provides background context to disambiguate queries. In SDK `store.search()` and `qmd bench`, intent steers decision-model scoring and snippet/chunk selection without searching on its own; in CLI `qmd vsearch --intent`, it steers snippet selection.

- At most one `intent:` line per query document
- `intent:` cannot appear alone — at least one `lex:`, `vec:`, or `hyde:` line is required
- Intent is also available via the SDK `intent` option (`store.search({ ..., intent })`) or CLI `qmd vsearch --intent` flag

```
intent: web page load times and Core Web Vitals
lex: performance
vec: how to improve performance
```

Without intent, "performance" is ambiguous (web-perf? team health? fitness?). With intent, the search pipeline preferentially selects and ranks web-performance content.

## Constraints

- A benchmark fixture query is either a plain query string or a multi-line query document
- Query documents allow only `lex`, `vec`, `hyde`, and `intent` typed lines
- `lex` syntax (`-term`, `"phrase"`) only works in lex queries
- At most one `intent:` line per query document; cannot appear alone
- Empty lines are ignored
- Leading/trailing whitespace is trimmed

## Scoping

Restrict queries to specific collections by name (see `qmd collection list`):

```ts
// SDK — single collection or OR-combined collections array
await store.search({ query: "how does auth work", collection: "docs" });
await store.search({
  queries: [
    { type: "lex", query: "auth" },
    { type: "vec", query: "authentication flow" },
  ],
  collections: ["docs", "notes"],
});
```

```bash
# CLI vector-only search (repeatable -c is OR-combined)
qmd vsearch -c docs -c notes "how does auth work"

# Benchmark scoping (single -c collection filter)
qmd bench fixture.json -c docs
```

- **CLI `qmd vsearch`:** Repeatable `-c` values are OR-combined. Without `-c`, only default-included collections are searched; collections marked excluded (`qmd collection exclude <name>`) are skipped unless explicitly named.
- **SDK `store.search()`:** `collections` values are OR-combined. Without `collection`/`collections`, all registered collections in the store are searched (`include_by_default` filtering is applied by the CLI, not unscoped SDK calls). Passing an explicit empty `collections: []` returns no results instead of widening to all collections.
- **CLI `qmd bench`:** Accepts a single `-c <name>` collection filter (if `-c` is repeated, only the first collection is used).

## Where Structured Queries Are Used

1. **SDK (`store.search()`):** Accepts typed `queries` objects (`{ type: "lex" | "vec" | "hyde", query: string }`) plus an optional `intent` option. Passing a plain `query` string runs literal hybrid retrieval without parsing `lex:`/`vec:`/`hyde:` prefixes.
   ```ts
   await store.search({
     queries: [
       { type: "lex", query: "CAP theorem" },
       { type: "vec", query: "consistency vs availability" },
     ],
     collections: ["docs"],
     intent: "distributed systems tradeoffs",
     limit: 10,
   });
   ```
2. **Benchmark fixtures (`qmd bench <fixture.json>`):** Parses multi-line `query` strings containing `intent:`, `lex:`, `vec:`, and `hyde:` lines.

> **Note:** The standalone CLI `qmd query` / `qmd search` commands, the MCP `query` tool, and HTTP `/query` / `/search` routes have been removed. The MCP server exposes read-only `get`, `multi_get`, and `status` tools; `qmd vsearch` provides local vector-only search.
