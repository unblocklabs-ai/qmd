#!/usr/bin/env bash
set -euo pipefail

# QMD Release Script
#
# Renames the [Unreleased] section in CHANGELOG.md to the new version,
# bumps package.json, commits, and creates a tag. The actual publish
# happens via GitHub Actions when the GitHub Release is published.
#
# Usage: ./scripts/release.sh [patch|minor|major|<version>] [--yes] [--dry-run] [--no-tag]
# Examples:
#   ./scripts/release.sh patch              # 0.9.0 -> 0.9.1
#   ./scripts/release.sh patch --dry-run    # preview changes without writing/committing
#   ./scripts/release.sh patch --yes        # non-interactive (for scripts/agents)
#   ./scripts/release.sh 1.0.0 --no-tag     # bump + commit without tagging

BUMP=""
AUTO_YES=0
DRY_RUN=0
NO_TAG=0

for arg in "$@"; do
  case "$arg" in
    -y|--yes) AUTO_YES=1 ;;
    --dry-run) DRY_RUN=1 ;;
    --no-tag) NO_TAG=1 ;;
    -h|--help)
      echo "Usage: release.sh [patch|minor|major|<version>] [--yes] [--dry-run] [--no-tag]"
      exit 0
      ;;
    -*)
      echo "Error: unknown option $arg" >&2
      exit 1
      ;;
    *)
      if [[ -n "$BUMP" ]]; then
        echo "Error: unexpected extra argument $arg" >&2
        exit 1
      fi
      BUMP="$arg"
      ;;
  esac
done

: "${BUMP:?Usage: release.sh [patch|minor|major|<version>] [--yes] [--dry-run] [--no-tag]}"

# Ensure we're on main and clean
BRANCH=$(git branch --show-current)
if [[ "$BRANCH" != "main" ]]; then
  echo "Error: must be on main branch (currently on $BRANCH)" >&2
  exit 1
fi

if [[ "$DRY_RUN" -eq 0 && -n "$(git status --porcelain)" ]]; then
  echo "Error: working directory not clean" >&2
  git status --short
  exit 1
fi

# Verify bun.lock is in sync with package.json
if ! bun install --frozen-lockfile &>/dev/null; then
  echo "Error: bun.lock is out of sync with package.json" >&2
  echo "Run 'bun install' and commit the updated lockfile." >&2
  exit 1
fi
echo "bun.lock: in sync ✓"

# Read current version
CURRENT=$(jq -r .version package.json)
echo "Current version: $CURRENT"

# Calculate new version
bump_version() {
  local current="$1" type="$2"
  IFS='.' read -r major minor patch <<< "$current"
  case "$type" in
    major) echo "$((major + 1)).0.0" ;;
    minor) echo "$major.$((minor + 1)).0" ;;
    patch) echo "$major.$minor.$((patch + 1))" ;;
    *)     echo "$type" ;; # explicit version
  esac
}

NEW=$(bump_version "$CURRENT" "$BUMP")
if ! [[ "$NEW" =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$ ]]; then
  echo "Error: computed version '$NEW' is not valid semver" >&2
  exit 1
fi
if git rev-parse -q --verify "refs/tags/v$NEW" >/dev/null; then
  echo "Error: tag v$NEW already exists" >&2
  exit 1
fi
DATE=$(date +%Y-%m-%d)
echo "New version:     $NEW"
echo ""

# --- Validate CHANGELOG.md ---

if [[ ! -f CHANGELOG.md ]]; then
  echo "Error: CHANGELOG.md not found" >&2
  exit 1
fi

# The [Unreleased] section must exist and have non-empty content
if ! grep -q "^## \[Unreleased\]" CHANGELOG.md; then
  echo "Error: no [Unreleased] section in CHANGELOG.md" >&2
  echo "" >&2
  echo "Add your changes under an [Unreleased] heading first:" >&2
  echo "" >&2
  echo "  ## [Unreleased]" >&2
  echo "" >&2
  echo "  ### Changes" >&2
  echo "  - Your change here" >&2
  exit 1
fi

UNRELEASED_BODY=$(awk '
  /^## \[Unreleased\]/ { in_section=1; next }
  /^## \[/ && in_section { exit }
  in_section && NF { print }
' CHANGELOG.md)
if [[ -z "$UNRELEASED_BODY" ]]; then
  echo "Error: [Unreleased] section in CHANGELOG.md is empty" >&2
  exit 1
fi

# --- Pre-release static checks ---

npm run release:check
npm run lint
npm run test:types

# --- Preview release notes ---

echo "--- Release notes (will appear on GitHub) ---"
./scripts/extract-changelog.sh "$NEW"
echo "--- End ---"
echo ""

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "[dry-run] Would update CHANGELOG.md, package.json, .claude-plugin/marketplace.json to $NEW, commit, and tag v$NEW."
  exit 0
fi

# --- Confirm ---

if [[ "$AUTO_YES" -eq 0 ]]; then
  read -p "Release v$NEW? [y/N] " -n 1 -r
  echo ""
  [[ $REPLY =~ ^[Yy]$ ]] || { echo "Aborted."; exit 1; }
fi

# --- Rename [Unreleased] -> [X.Y.Z] - date, add fresh [Unreleased] ---

perl -0pi -e 's/^## \[Unreleased\].*/## ['"$NEW"'] - '"$DATE"'/m' CHANGELOG.md

# Insert a new empty [Unreleased] section after the header
awk '
  /^## \['"$NEW"'\]/ && !done {
    print "## [Unreleased]\n"
    done = 1
  }
  { print }
' CHANGELOG.md > CHANGELOG.md.tmp && mv CHANGELOG.md.tmp CHANGELOG.md

# --- Bump version and verify sync ---

jq --arg v "$NEW" '.version = $v' package.json > package.json.tmp && mv package.json.tmp package.json

# Keep the Claude Code plugin version in lockstep with the package version.
# The plugin cache is keyed on this version: if it never changes, installed
# plugins never pick up skill updates shipped in this release. (sed, not jq,
# to preserve the file's formatting; the file has a single "version" key.)
# The grep guard fails the release if the stamp didn't land (a non-matching
# sed exits 0, which set -e would never catch).
sed 's/"version": "[^"]*"/"version": "'"$NEW"'"/' \
  .claude-plugin/marketplace.json > .claude-plugin/marketplace.json.tmp
grep -qF "\"version\": \"$NEW\"" .claude-plugin/marketplace.json.tmp
mv .claude-plugin/marketplace.json.tmp .claude-plugin/marketplace.json

npm run release:check -- "v$NEW"
npm run build

git add package.json CHANGELOG.md .claude-plugin/marketplace.json
git commit -m "release: v$NEW"
if [[ "$NO_TAG" -eq 0 ]]; then
  git tag -a "v$NEW" -m "v$NEW"
fi

echo ""
if [[ "$NO_TAG" -eq 0 ]]; then
  echo "Created commit and tag v$NEW"
else
  echo "Created commit for v$NEW (--no-tag)"
fi
echo ""
echo "Next: push, then publish the GitHub Release to trigger npm publishing"
echo ""
echo "  git push origin main --tags"
echo "  gh release create v$NEW --title v$NEW --notes-file <release-notes-file>"
