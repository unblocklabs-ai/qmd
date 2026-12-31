/**
 * docref.ts — canonical document reference parsing and path-boundary matching.
 *
 * Keeps single-document lookup, comma-list multi-get, and hierarchical context
 * resolution on one strict, path-boundary-aware rule set (#4, #25).
 */

/**
 * Escape a user-supplied string so it is matched literally by SQLite LIKE.
 * Uses '#' as the ESCAPE character (avoids quote-escaping pitfalls with '\\').
 */
export function escapeLikePattern(value: string): string {
  return value.replace(/#/g, "##").replace(/%/g, "#%").replace(/_/g, "#_");
}

/**
 * Normalize a docid input by stripping surrounding quotes and leading #.
 * Handles: "#abc123", 'abc123', "abc123", #abc123, abc123
 * Returns the bare hex string.
 */
export function normalizeDocid(docid: string): string {
  let normalized = docid.trim();

  // Strip surrounding quotes (single or double)
  if ((normalized.startsWith('"') && normalized.endsWith('"')) ||
      (normalized.startsWith("'") && normalized.endsWith("'"))) {
    normalized = normalized.slice(1, -1);
  }

  // Strip leading # if present
  if (normalized.startsWith('#')) {
    normalized = normalized.slice(1);
  }

  return normalized;
}

/**
 * Check if a string looks like a docid reference.
 * Accepts: #abc123, abc123, "#abc123", "abc123", '#abc123', 'abc123'
 * Returns true if the normalized form is a valid hex string of 6+ chars.
 */
export function isDocid(input: string): boolean {
  const normalized = normalizeDocid(input);
  // Must be at least 6 hex characters
  return normalized.length >= 6 && /^[a-f0-9]+$/i.test(normalized);
}

export type ParsedDocRef =
  | { kind: "docid"; docid: string; raw: string; fromLine?: number }
  | { kind: "virtual"; collection: string; path: string; raw: string; fromLine?: number }
  | { kind: "invalid_virtual"; raw: string; fromLine?: number }
  | { kind: "absolute"; path: string; raw: string; fromLine?: number }
  | { kind: "relative"; path: string; raw: string; fromLine?: number };

function isAbsoluteLookupPath(path: string): boolean {
  // POSIX absolute (/...), Windows drive-letter (C:/... or C:\...), or UNC (\\...)
  return path.startsWith("/") || /^[A-Za-z]:[\\/]/.test(path) || path.startsWith("\\\\");
}

/**
 * Parse a document lookup string into a structured DocRef.
 *
 * Strips a trailing `:fromLine` suffix (if present), expands leading `~/` using
 * `homeDir`, and preserves literal path characters in `qmd://` URIs without
 * URL decoding or query stripping.
 */
export function parseDocRef(input: string, homeDir: string): ParsedDocRef {
  let raw = input;
  let fromLine: number | undefined;
  const colonMatch = raw.match(/:(\d+)$/);
  if (colonMatch) {
    fromLine = parseInt(colonMatch[1]!, 10);
    raw = raw.slice(0, -colonMatch[0].length);
  }

  if (isDocid(raw)) {
    return {
      kind: "docid",
      docid: normalizeDocid(raw),
      raw,
      ...(fromLine !== undefined ? { fromLine } : {}),
    };
  }

  if (raw.startsWith("qmd://")) {
    const rest = raw.slice("qmd://".length);
    const slash = rest.indexOf("/");
    // Reject empty collection names (e.g. qmd:////col/path) or missing path separator.
    if (slash <= 0 || rest.startsWith("/")) {
      return {
        kind: "invalid_virtual",
        raw,
        ...(fromLine !== undefined ? { fromLine } : {}),
      };
    }
    const collection = rest.slice(0, slash);
    const path = rest.slice(slash + 1);
    return {
      kind: "virtual",
      collection,
      path,
      raw,
      ...(fromLine !== undefined ? { fromLine } : {}),
    };
  }

  const expanded = raw.startsWith("~/") ? homeDir + raw.slice(1) : raw;
  if (isAbsoluteLookupPath(expanded)) {
    return {
      kind: "absolute",
      path: expanded,
      raw: expanded,
      ...(fromLine !== undefined ? { fromLine } : {}),
    };
  }

  return {
    kind: "relative",
    path: expanded.replace(/\\/g, "/"),
    raw: expanded,
    ...(fromLine !== undefined ? { fromLine } : {}),
  };
}

/**
 * Normalize a context path prefix to canonical leading-slash form without
 * trailing slashes (except root "/").
 */
export function normalizeContextPrefix(prefix: string): string {
  const withSlash = prefix.startsWith("/") ? prefix : `/${prefix}`;
  if (withSlash.length <= 1) return "/";
  const trimmed = withSlash.replace(/\/+$/, "");
  return trimmed.length === 0 ? "/" : trimmed;
}

/**
 * Check whether `path` falls under `prefix` on a directory boundary (#25).
 *
 * Root `"/"` matches every path. Non-root prefixes require either an exact
 * match or a `/` separator immediately following the prefix, so `"/talk"`
 * matches `"/talk/2024.md"` and `"/talk"`, never `"/talks/2024.md"`.
 */
export function matchesContextPathPrefix(path: string, prefix: string): boolean {
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  const normalizedPrefix = normalizeContextPrefix(prefix);
  if (normalizedPrefix === "/") return true;
  return normalizedPath === normalizedPrefix || normalizedPath.startsWith(`${normalizedPrefix}/`);
}
