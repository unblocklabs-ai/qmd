#!/usr/bin/env node
import { readFile } from "node:fs/promises";

const hasArg = process.argv.length > 2;
const hasEnv = Object.hasOwn(process.env, "RELEASE_TAG");
const releaseTag = hasArg ? process.argv[2] : hasEnv ? process.env.RELEASE_TAG : undefined;

const [packageJson, marketplace] = await Promise.all([
  readJson("package.json"),
  readJson(".claude-plugin/marketplace.json"),
]);

if (packageJson.name !== "@unblocklabs/qmd") {
  throw new Error(`Unexpected package name: ${String(packageJson.name)}`);
}

let expectedVersion;
if (releaseTag !== undefined) {
  const match = /^v(\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?)$/u.exec(releaseTag);
  if (match === null) {
    throw new Error(`Release tag must match vX.Y.Z or vX.Y.Z-prerelease, got: ${JSON.stringify(releaseTag)}`);
  }
  expectedVersion = match[1];
} else {
  if (typeof packageJson.version !== "string" || !/^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$/u.test(packageJson.version)) {
    throw new Error(`package.json version must be valid semver, got: ${String(packageJson.version)}`);
  }
  expectedVersion = packageJson.version;
}

const plugins = Array.isArray(marketplace.plugins) ? marketplace.plugins : [];
if (plugins.length === 0) {
  throw new Error(".claude-plugin/marketplace.json must declare at least one plugin entry");
}

const targets = [
  ["package.json", packageJson.version],
  ...plugins.map((plugin, idx) => [`.claude-plugin/marketplace.json (plugins[${idx}].version)`, plugin?.version]),
];

for (const [label, version] of targets) {
  if (version !== expectedVersion) {
    throw new Error(`${label} is ${String(version)}, expected ${expectedVersion}`);
  }
}

console.log(`Release versions match (${releaseTag !== undefined ? `tag ${releaseTag}` : "workspace"}): ${expectedVersion}`);

async function readJson(path) {
  return JSON.parse(await readFile(new URL(`../${path}`, import.meta.url), "utf8"));
}
