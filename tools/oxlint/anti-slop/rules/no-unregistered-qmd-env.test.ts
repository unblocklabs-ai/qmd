import { RuleTester } from "oxlint/plugins-dev";

import { noUnregisteredQmdEnvRule } from "./no-unregistered-qmd-env.ts";

const tester = new RuleTester({ languageOptions: { parserOptions: { lang: "ts" } } });

tester.run("anti-slop/no-unregistered-qmd-env", noUnregisteredQmdEnvRule, {
  valid: [
    "const duration = process.env.QMD_EMBED_MAX_DURATION_MS;",
    "const model = process.env['QMD_EMBED_MODEL'];",
    "const host = env.QMD_HOST;",
    "const ci = process.env.CI;",
    "const other = config.QMD_UNKNOWN_FIELD;",
  ],
  invalid: [
    {
      name: "unregistered static process.env access",
      code: "const ghost = process.env.QMD_GHOST_SETTING;",
      errors: [{ messageId: "unregisteredQmdEnv", data: { name: "QMD_GHOST_SETTING" } }],
    },
    {
      name: "unregistered computed process.env access",
      code: "const ghost = process.env['QMD_TYPO_TIMEOUT'];",
      errors: [{ messageId: "unregisteredQmdEnv", data: { name: "QMD_TYPO_TIMEOUT" } }],
    },
    {
      name: "unregistered env parameter access",
      code: "function read(env: Record<string, string | undefined>) { return env.QMD_FAKE_FLAG; }",
      errors: [{ messageId: "unregisteredQmdEnv", data: { name: "QMD_FAKE_FLAG" } }],
    },
  ],
});
