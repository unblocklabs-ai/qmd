import { defineRule } from "@oxlint/plugins";
import type { ESTree } from "@oxlint/plugins";

import { REGISTERED_QMD_ENV_VARS } from "../../../../src/settings.ts";

const QMD_ENV_PATTERN = /^QMD_[A-Z0-9_]+$/;

function isEnvObject(node: ESTree.Expression | ESTree.Super): boolean {
  if (node.type === "Identifier" && node.name === "env") {
    return true;
  }
  if (
    node.type === "MemberExpression" &&
    !node.computed &&
    node.object.type === "Identifier" &&
    node.object.name === "process" &&
    node.property.type === "Identifier" &&
    node.property.name === "env"
  ) {
    return true;
  }
  return false;
}

function getMemberPropertyName(node: ESTree.MemberExpression): string | null {
  if (!node.computed) {
    return node.property.type === "Identifier" ? node.property.name : null;
  }
  if (node.property.type === "Literal" && typeof node.property.value === "string") {
    return node.property.value;
  }
  return null;
}

/** Reject ghost or typoed QMD_* environment variable accesses not registered in src/settings.ts. */
export const noUnregisteredQmdEnvRule = defineRule({
  meta: {
    type: "problem",
    docs: {
      description:
        "Disallow reading or writing unregistered QMD_* environment variables; register every QMD_* variable in src/settings.ts.",
    },
    messages: {
      unregisteredQmdEnv:
        "Environment variable `{{name}}` is not registered in `src/settings.ts`. Add it to `SETTINGS_REGISTRY` or fix the variable name.",
    },
  },
  createOnce(context) {
    return {
      MemberExpression(node) {
        if (!isEnvObject(node.object)) return;
        const name = getMemberPropertyName(node);
        if (name === null || !QMD_ENV_PATTERN.test(name)) return;
        if (!REGISTERED_QMD_ENV_VARS.has(name)) {
          context.report({
            node,
            messageId: "unregisteredQmdEnv",
            data: { name },
          });
        }
      },
    };
  },
});
