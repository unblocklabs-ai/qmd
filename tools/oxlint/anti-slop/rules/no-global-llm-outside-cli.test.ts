import { RuleTester } from "oxlint/plugins-dev";

import { noGlobalLlmOutsideCliRule } from "./no-global-llm-outside-cli.ts";

const tester = new RuleTester({ languageOptions: { parserOptions: { lang: "ts" } } });

tester.run("anti-slop/no-global-llm-outside-cli", noGlobalLlmOutsideCliRule, {
  valid: [
    {
      filename: "src/cli/qmd.ts",
      code: 'import { getDefaultLlamaCpp, withLLMSession } from "../llm.js";\nconst llm = getDefaultLlamaCpp();\nwithLLMSession(async () => {});',
    },
    {
      filename: "src/llm.ts",
      code: "export function withLLMSession() { return getDefaultLlamaCpp(); }",
    },
    {
      filename: "src/store.ts",
      code: 'import { getDefaultLlamaCpp } from "./llm.js";\nconst llm = getDefaultLlamaCpp();',
    },
    {
      filename: "test/llm.test.ts",
      code: 'import { getDefaultLlamaCpp } from "../src/llm.js";\nconst llm = getDefaultLlamaCpp();',
    },
    {
      filename: "src/query.ts",
      code: 'import { withLLMSessionForLlm } from "./llm.js";\nwithLLMSessionForLlm(store.llm, async () => {});',
    },
    {
      filename: "src/mcp/server.ts",
      code: "const model = store.llm.embedModelName;",
    },
  ],
  invalid: [
    {
      name: "import getDefaultLlamaCpp in src/query.ts",
      filename: "src/query.ts",
      code: 'import { getDefaultLlamaCpp } from "./llm.js";',
      errors: [{ messageId: "globalLlmOutsideCli", data: { name: "getDefaultLlamaCpp" } }],
    },
    {
      name: "aliased import getDefaultLlamaCpp in src/index.ts",
      filename: "src/index.ts",
      code: 'import { getDefaultLlamaCpp as getLlm } from "./llm.js";',
      errors: [{ messageId: "globalLlmOutsideCli", data: { name: "getDefaultLlamaCpp" } }],
    },
    {
      name: "direct getDefaultLlamaCpp call in src/embedding/job.ts",
      filename: "src/embedding/job.ts",
      code: "const llm = getDefaultLlamaCpp();",
      errors: [{ messageId: "globalLlmOutsideCli", data: { name: "getDefaultLlamaCpp" } }],
    },
    {
      name: "member getDefaultLlamaCpp call in src/mcp/server.ts",
      filename: "src/mcp/server.ts",
      code: "const llm = llmModule.getDefaultLlamaCpp();",
      errors: [{ messageId: "globalLlmOutsideCli", data: { name: "getDefaultLlamaCpp" } }],
    },
    {
      name: "withLLMSession call in src/retrieval/scope.ts",
      filename: "src/retrieval/scope.ts",
      code: "await withLLMSession(async () => {});",
      errors: [{ messageId: "globalLlmOutsideCli", data: { name: "withLLMSession" } }],
    },
    {
      name: "re-exporting getDefaultLlamaCpp from src/index.ts",
      filename: "src/index.ts",
      code: 'export { getDefaultLlamaCpp } from "./llm.js";',
      errors: [{ messageId: "globalLlmOutsideCli", data: { name: "getDefaultLlamaCpp" } }],
    },
    {
      name: "destructured alias from namespace import",
      filename: "src/query.ts",
      code: 'import * as llm from "./llm.js";\nconst { getDefaultLlamaCpp: getLlm } = llm;\nconst instance = getLlm();',
      errors: [{ messageId: "globalLlmOutsideCli", data: { name: "getDefaultLlamaCpp" } }],
    },
    {
      name: "extracted member reference without immediate call",
      filename: "src/mcp/server.ts",
      code: 'import * as llm from "../llm.js";\nconst getLlm = llm.getDefaultLlamaCpp;\nconst instance = getLlm();',
      errors: [{ messageId: "globalLlmOutsideCli", data: { name: "getDefaultLlamaCpp" } }],
    },
    {
      name: "absolute checkout path with /test/ ancestor does not disable rule",
      filename: "/home/ci/test/qmd/src/query.ts",
      code: "const llm = getDefaultLlamaCpp();",
      errors: [{ messageId: "globalLlmOutsideCli", data: { name: "getDefaultLlamaCpp" } }],
    },
    {
      name: "absolute checkout path with /scripts/ ancestor does not disable rule",
      filename: "/opt/scripts/qmd/src/mcp/server.ts",
      code: "await withLLMSession(async () => {});",
      errors: [{ messageId: "globalLlmOutsideCli", data: { name: "withLLMSession" } }],
    },
  ],
});
