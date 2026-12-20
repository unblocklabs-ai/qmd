// Compile-only consumer contract: checked by test:types, never executed.
import { createStore, type CollectionConfig, type ExpandedQuery, type PassageRef, type StoreOptions,
  type VSearchOptions, type VectorSearchResult } from "../src/index.js";

const config: CollectionConfig = {
  global_context: "Project notes",
  collections: { memory: { path: "/tmp/notes", pattern: "**/*.md" } },
};
const options: StoreOptions = { dbPath: "/tmp/index.sqlite", config };
const search: VSearchOptions = { expand: false, collection: "memory", limit: 5 };
const queries: ExpandedQuery[] = [
  { type: "lex", query: "project notes" },
  { type: "vec", query: "project notes" },
  { type: "hyde", query: "hypothetical project notes passage" },
];

async function consumer() {
  const store = await createStore(options);
  const results: VectorSearchResult[] = await store.vsearch("project notes", search);
  const ref: PassageRef | undefined = results[0]?.ref;
  const modifiedAt: string | undefined = results[0]?.modifiedAt;
  const structured = await store.search({ queries, rerank: false });
  await store.close();
  return { results, ref, modifiedAt, structured };
}
void consumer;
