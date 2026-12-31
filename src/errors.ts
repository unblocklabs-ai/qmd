/**
 * errors.ts - Typed error primitives for QMD (P7 Outcome Discipline).
 */

export class QmdError extends Error {
  readonly code: string;
  override readonly cause?: unknown;

  constructor(code: string, message: string, options?: { cause?: unknown }) {
    super(message, options?.cause !== undefined ? { cause: options.cause } : undefined);
    this.name = new.target.name;
    this.code = code;
    if (options?.cause !== undefined) {
      this.cause = options.cause;
    }
  }
}

export type EmbedErrorCode =
  | "backend_unavailable"
  | "input_rejected"
  | "input_too_long"
  | "model_mismatch"
  | "aborted";

export class EmbedError extends QmdError {
  override readonly code: EmbedErrorCode;

  constructor(code: EmbedErrorCode, message: string, options?: { cause?: unknown }) {
    super(code, message, options);
    this.name = "EmbedError";
    this.code = code;
  }
}

export function isEmbedError(err: unknown): err is EmbedError {
  return err instanceof EmbedError;
}
