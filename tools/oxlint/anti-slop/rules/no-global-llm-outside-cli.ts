import { isAbsolute, relative } from "node:path";
import { defineRule } from "@oxlint/plugins";
import type { ESTree } from "@oxlint/plugins";

const GLOBAL_LLM_HELPERS = new Set(["getDefaultLlamaCpp", "withLLMSession"]);

const ALLOWED_FILE_PATTERNS = [
  /^src\/cli\//u,
  /^src\/llm\.ts$/u,
  /^src\/store\.ts$/u,
  /^(?:test|scripts)\//u,
  /\.(?:test|spec)\.[cm]?[jt]sx?$/u,
];

function normalizeRelativeFilename(filename: string, cwd: string): string {
  const normalized = filename.replaceAll("\\", "/");
  if (!isAbsolute(filename)) {
    return normalized.replace(/^\.\//u, "");
  }
  const rel = relative(cwd, filename).replaceAll("\\", "/");
  // If the file is outside cwd (e.g., synthetic absolute test path like `/home/ci/test/qmd/src/query.ts`),
  // extract from the last `/src/` segment when present so ancestor directories named `test`/`scripts`
  // never falsely match the repo-relative allowlist.
  if (rel.startsWith("../") || rel === "..") {
    const srcIdx = normalized.lastIndexOf("/src/");
    if (srcIdx !== -1) {
      return normalized.slice(srcIdx + 1);
    }
    return normalized;
  }
  return rel.replace(/^\.\//u, "");
}

function isAllowedFile(filename: string, cwd: string): boolean {
  const rel = normalizeRelativeFilename(filename, cwd);
  return ALLOWED_FILE_PATTERNS.some((pattern) => pattern.test(rel));
}

function getImportedName(specifier: ESTree.ImportSpecifier): string {
  return specifier.imported.type === "Identifier"
    ? specifier.imported.name
    : specifier.imported.value;
}

function getExportLocalName(specifier: ESTree.ExportSpecifier): string {
  return specifier.local.type === "Identifier"
    ? specifier.local.name
    : specifier.local.value;
}

function getMemberPropertyGlobalHelperName(node: ESTree.MemberExpression): string | null {
  if (!node.computed && node.property.type === "Identifier") {
    return GLOBAL_LLM_HELPERS.has(node.property.name) ? node.property.name : null;
  }
  if (
    node.computed &&
    node.property.type === "Literal" &&
    typeof node.property.value === "string"
  ) {
    return GLOBAL_LLM_HELPERS.has(node.property.value) ? node.property.value : null;
  }
  return null;
}

function getPatternPropertyGlobalHelperName(node: ESTree.Property): string | null {
  if (!node.computed && node.key.type === "Identifier") {
    return GLOBAL_LLM_HELPERS.has(node.key.name) ? node.key.name : null;
  }
  if (node.key.type === "Literal" && typeof node.key.value === "string") {
    return GLOBAL_LLM_HELPERS.has(node.key.value) ? node.key.value : null;
  }
  return null;
}

/**
 * Prevent non-CLI modules from introducing fresh process-global LlamaCpp singleton lookups.
 * Store-owned LLM instances (`store.llm`, `withLLMSessionForLlm`) must be threaded explicitly.
 */
export const noGlobalLlmOutsideCliRule = defineRule({
  meta: {
    type: "problem",
    docs: {
      description:
        "Disallow calling, referencing, or importing process-global LLM singleton helpers (getDefaultLlamaCpp, withLLMSession) outside src/cli/, src/llm.ts, and the legacy src/store.ts bridge.",
    },
    messages: {
      globalLlmOutsideCli:
        "Do not use global LLM singleton `{{name}}` outside `src/cli/`, `src/llm.ts`, or `src/store.ts`. Thread the store-owned `LlamaCpp` instance (`store.llm` / `withLLMSessionForLlm`) instead.",
    },
  },
  create(context) {
    if (isAllowedFile(context.filename, context.cwd)) {
      return {};
    }

    return {
      ImportSpecifier(node) {
        const imported = getImportedName(node);
        if (!GLOBAL_LLM_HELPERS.has(imported)) return;
        context.report({
          node,
          messageId: "globalLlmOutsideCli",
          data: { name: imported },
        });
      },
      ExportNamedDeclaration(node) {
        if (!node.source) return;
        for (const specifier of node.specifiers) {
          const local = getExportLocalName(specifier);
          if (!GLOBAL_LLM_HELPERS.has(local)) continue;
          context.report({
            node: specifier,
            messageId: "globalLlmOutsideCli",
            data: { name: local },
          });
        }
      },
      MemberExpression(node) {
        const name = getMemberPropertyGlobalHelperName(node);
        if (!name) return;
        context.report({
          node,
          messageId: "globalLlmOutsideCli",
          data: { name },
        });
      },
      "ObjectPattern > Property"(node: ESTree.Property) {
        const name = getPatternPropertyGlobalHelperName(node);
        if (!name) return;
        context.report({
          node,
          messageId: "globalLlmOutsideCli",
          data: { name },
        });
      },
      CallExpression(node) {
        if (node.callee.type !== "Identifier") return;
        if (!GLOBAL_LLM_HELPERS.has(node.callee.name)) return;
        context.report({
          node,
          messageId: "globalLlmOutsideCli",
          data: { name: node.callee.name },
        });
      },
    };
  },
});
