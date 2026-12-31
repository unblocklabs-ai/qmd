/**
 * embedding/pool.ts - Budgeted embedding context pool and work-stealing batch runner (P2).
 *
 * Guarantees:
 * - Solo contexts created with all CPU cores are cleanly retired (once idle, zero active
 *   leases) before scaling up to a homogeneous multi-context pool with `floor(cores/target)`
 *   threads each, preventing CPU thread oversubscription (`12 + 4 + 4`).
 * - Context leases are acquired atomically before returning to callers, and retiring entries
 *   stay tracked in `draining` until `inUse === 0`, preventing use-after-dispose races.
 * - Batch execution uses a work-stealing shared cursor queue so faster contexts pick up
 *   remaining items while preserving exact output index ordering.
 */

import { EmbedError } from "../errors.js";

export interface EmbedPoolContext {
  dispose(): Promise<void>;
}

export interface EmbedPoolEntry<TContext extends EmbedPoolContext = EmbedPoolContext> {
  readonly context: TContext;
  readonly threads: number;
  inUse: number;
  disposed: boolean;
  idleWaiters: Array<() => void>;
}

export interface EnsurePoolOptions<TContext extends EmbedPoolContext> {
  target: number;
  desiredThreads: number;
  create: (threads: number) => Promise<TContext>;
  disposeContext: (context: TContext) => Promise<void>;
}

function isThreadBudgetMismatched(entryThreads: number, desiredThreads: number): boolean {
  // GPU contexts use threads = 0 (library-managed). Only enforce thread equality
  // when CPU thread budgeting is active (desiredThreads > 0).
  if (desiredThreads <= 0) {
    return entryThreads > 0;
  }
  return entryThreads !== desiredThreads;
}

export class EmbeddingContextPool<TContext extends EmbedPoolContext = EmbedPoolContext> {
  private entries: EmbedPoolEntry<TContext>[] = [];
  private readonly draining = new Set<EmbedPoolEntry<TContext>>();
  private scalePromise: Promise<TContext[]> | null = null;
  private poolGeneration = 0;

  get size(): number {
    return this.entries.length;
  }

  get contexts(): readonly TContext[] {
    return this.entries.map((entry) => entry.context);
  }

  getEntries(): ReadonlyArray<{ readonly context: TContext; readonly threads: number; readonly inUse: number }> {
    return this.entries.map((entry) => ({
      context: entry.context,
      threads: entry.threads,
      inUse: entry.inUse,
    }));
  }

  hasActiveLeases(): boolean {
    return this.entries.some((entry) => entry.inUse > 0) || this.draining.size > 0;
  }

  private findEntry(context: TContext): EmbedPoolEntry<TContext> | undefined {
    const active = this.entries.find((candidate) => candidate.context === context);
    if (active) return active;
    for (const entry of this.draining) {
      if (entry.context === context) return entry;
    }
    return undefined;
  }

  private acquireEntryLease(entry: EmbedPoolEntry<TContext>): () => void {
    entry.inUse++;
    let released = false;
    return () => {
      if (released) return;
      released = true;
      entry.inUse = Math.max(0, entry.inUse - 1);
      if (entry.inUse === 0 && entry.idleWaiters.length > 0) {
        const waiters = entry.idleWaiters.splice(0, entry.idleWaiters.length);
        for (const notify of waiters) {
          notify();
        }
      }
    };
  }

  /**
   * Execute `fn` while holding an active lease on `context`, preventing pool
   * scaling or idle trimming from disposing it mid-evaluation.
   * Tolerates externally stubbed contexts in unit tests by running `fn` directly.
   */
  async withContextLease<T>(context: TContext, fn: () => Promise<T>): Promise<T> {
    const entry = this.findEntry(context);
    if (!entry) {
      return await fn();
    }
    const release = this.acquireEntryLease(entry);
    try {
      return await fn();
    } finally {
      release();
    }
  }

  private async waitForEntryIdle(entry: EmbedPoolEntry<TContext>): Promise<void> {
    if (entry.inUse === 0) return;
    await new Promise<void>((resolve) => {
      entry.idleWaiters.push(resolve);
    });
  }

  private async disposeEntryOnce(
    entry: EmbedPoolEntry<TContext>,
    disposeContext: (context: TContext) => Promise<void>,
  ): Promise<void> {
    if (entry.disposed) return;
    entry.disposed = true;
    await disposeContext(entry.context);
  }

  /**
   * Atomically acquire a leased solo context and execute `fn`.
   *
   * Increments `entry.inUse` synchronously BEFORE `scalePromise` resolves or control
   * yields, guaranteeing that a concurrent `ensurePool()` scaling up on CPU cannot
   * dispose the solo context until `fn` completes and releases its lease.
   */
  async withSoloContextLease<T>(
    create: (threads: number) => Promise<TContext>,
    soloThreads: number,
    fn: (context: TContext) => Promise<T>,
    disposeContext: (context: TContext) => Promise<void> = (ctx) => ctx.dispose(),
  ): Promise<T> {
    let leased: { entry: EmbedPoolEntry<TContext>; release: () => void } | null = null;

    while (!leased) {
      if (this.entries.length > 0) {
        const entry = this.entries[0]!;
        leased = { entry, release: this.acquireEntryLease(entry) };
        break;
      }

      if (this.scalePromise) {
        const inflight = this.scalePromise;
        try {
          await inflight;
        } finally {
          if (this.scalePromise === inflight) {
            this.scalePromise = null;
          }
        }
        continue;
      }

      const gen = this.poolGeneration;
      const scale = (async () => {
        if (this.entries.length === 0) {
          const context = await create(soloThreads);
          if (this.poolGeneration !== gen) {
            await disposeContext(context);
            throw new EmbedError("backend_unavailable", "Embedding context pool was disposed during scaling");
          }
          const entry: EmbedPoolEntry<TContext> = {
            context,
            threads: soloThreads,
            inUse: 0,
            disposed: false,
            idleWaiters: [],
          };
          this.entries.push(entry);
          // Acquire lease synchronously BEFORE this promise resolves to any waiting ensurePool().
          leased = { entry, release: this.acquireEntryLease(entry) };
        } else {
          const entry = this.entries[0]!;
          leased = { entry, release: this.acquireEntryLease(entry) };
        }
        return this.entries.map((entry) => entry.context);
      })();

      this.scalePromise = scale;
      try {
        await scale;
      } finally {
        if (this.scalePromise === scale) {
          this.scalePromise = null;
        }
      }
    }

    const { entry, release } = leased;
    try {
      return await fn(entry.context);
    } finally {
      release();
    }
  }

  /**
   * Ensure at least one embedding context exists for single-item embedding.
   * Reuses the first pooled context if any already exist; otherwise allocates a
   * single context with `soloThreads`.
   */
  async ensureSolo(
    create: (threads: number) => Promise<TContext>,
    soloThreads: number,
    disposeContext: (context: TContext) => Promise<void> = (ctx) => ctx.dispose(),
  ): Promise<TContext> {
    if (this.entries.length > 0) {
      return this.entries[0]!.context;
    }

    if (this.scalePromise) {
      const contexts = await this.scalePromise;
      if (contexts.length > 0) return contexts[0]!;
    }

    if (!this.scalePromise) {
      const gen = this.poolGeneration;
      this.scalePromise = (async () => {
        if (this.entries.length === 0) {
          const context = await create(soloThreads);
          if (this.poolGeneration !== gen) {
            await disposeContext(context);
            throw new EmbedError("backend_unavailable", "Embedding context pool was disposed during scaling");
          }
          this.entries.push({ context, threads: soloThreads, inUse: 0, disposed: false, idleWaiters: [] });
        }
        return this.entries.map((entry) => entry.context);
      })();
    }

    const current = this.scalePromise;
    try {
      const contexts = await current;
      return contexts[0]!;
    } finally {
      if (this.scalePromise === current) {
        this.scalePromise = null;
      }
    }
  }

  private async ensurePoolInternal(
    options: EnsurePoolOptions<TContext>,
    acquireLeases: boolean,
  ): Promise<{ contexts: TContext[]; releaseAll: () => void }> {
    const target = Math.max(1, options.target);
    const desiredThreads = Math.max(0, options.desiredThreads);

    const isReady = (): boolean =>
      this.entries.length >= target &&
      this.entries.every((entry) => !isThreadBudgetMismatched(entry.threads, desiredThreads));

    const leaseActiveEntries = (): { contexts: TContext[]; releaseAll: () => void } => {
      const snapshot = [...this.entries];
      if (!acquireLeases) {
        return { contexts: snapshot.map((entry) => entry.context), releaseAll: () => {} };
      }
      const releases = snapshot.map((entry) => this.acquireEntryLease(entry));
      return {
        contexts: snapshot.map((entry) => entry.context),
        releaseAll: () => {
          for (const release of releases) {
            release();
          }
        },
      };
    };

    while (true) {
      if (isReady()) {
        return leaseActiveEntries();
      }

      if (this.scalePromise) {
        const inflight = this.scalePromise;
        try {
          await inflight;
        } finally {
          if (this.scalePromise === inflight) {
            this.scalePromise = null;
          }
        }
        continue;
      }

      const gen = this.poolGeneration;
      let leasedResult: { contexts: TContext[]; releaseAll: () => void } | null = null;
      const scale = (async () => {
        // Retire any contexts whose thread budget does not match the target pool
        // (for example, a solo all-core context created by an earlier `embed()`).
        const mismatched = this.entries.filter((entry) =>
          isThreadBudgetMismatched(entry.threads, desiredThreads),
        );
        if (mismatched.length > 0) {
          // Move mismatched entries to `draining` so no new callers acquire them
          // and any in-flight lease completes before disposal.
          this.entries = this.entries.filter((entry) => !mismatched.includes(entry));
          for (const entry of mismatched) {
            this.draining.add(entry);
          }
          for (const entry of mismatched) {
            try {
              await this.waitForEntryIdle(entry);
              await this.disposeEntryOnce(entry, options.disposeContext);
            } finally {
              this.draining.delete(entry);
            }
          }
        }

        if (this.poolGeneration !== gen) {
          throw new EmbedError("backend_unavailable", "Embedding context pool was disposed during scaling");
        }

        while (this.entries.length < target) {
          try {
            const context = await options.create(desiredThreads);
            if (this.poolGeneration !== gen) {
              await options.disposeContext(context);
              throw new EmbedError("backend_unavailable", "Embedding context pool was disposed during scaling");
            }
            this.entries.push({ context, threads: desiredThreads, inUse: 0, disposed: false, idleWaiters: [] });
          } catch (error) {
            if (this.poolGeneration !== gen) {
              throw error;
            }
            if (this.entries.length === 0) {
              throw new EmbedError(
                "backend_unavailable",
                "Failed to create any embedding context",
                { cause: error },
              );
            }
            break;
          }
        }

        // Acquire leases synchronously before resolving `scale` so another concurrent
        // caller cannot retire these contexts before `fn` runs.
        leasedResult = leaseActiveEntries();
        return leasedResult.contexts;
      })();

      this.scalePromise = scale;
      try {
        await scale;
      } finally {
        if (this.scalePromise === scale) {
          this.scalePromise = null;
        }
      }

      if (leasedResult) {
        return leasedResult;
      }
    }
  }

  /**
   * Ensure a homogeneous pool of `target` contexts each budgeted with `desiredThreads`.
   */
  async ensurePool(options: EnsurePoolOptions<TContext>): Promise<TContext[]> {
    const { contexts } = await this.ensurePoolInternal(options, false);
    return contexts;
  }

  /**
   * Atomically ensure a homogeneous pool and execute `fn` while holding leases on
   * all returned contexts so none can be retired or trimmed mid-batch.
   */
  async withPoolLease<T>(
    options: EnsurePoolOptions<TContext>,
    fn: (contexts: readonly TContext[]) => Promise<T>,
  ): Promise<T> {
    const { contexts, releaseAll } = await this.ensurePoolInternal(options, true);
    try {
      return await fn(contexts);
    } finally {
      releaseAll();
    }
  }

  /**
   * Trim idle contexts beyond `maxIdle`. Never disposes a context with active leases.
   */
  async trimTo(
    maxIdle: number,
    disposeContext: (context: TContext) => Promise<void>,
  ): Promise<void> {
    if (this.entries.length <= maxIdle) return;

    const toDispose: EmbedPoolEntry<TContext>[] = [];
    for (let i = this.entries.length - 1; i >= 0 && this.entries.length > maxIdle; i--) {
      const entry = this.entries[i]!;
      if (entry.inUse === 0) {
        this.entries.splice(i, 1);
        toDispose.push(entry);
      }
    }

    for (const entry of toDispose) {
      await this.disposeEntryOnce(entry, disposeContext);
    }
  }

  /**
   * Dispose all active and draining contexts and advance the pool generation so
   * any in-flight scale disposes newly created contexts instead of storing them.
   */
  async disposeAll(disposeContext: (context: TContext) => Promise<void>): Promise<void> {
    this.poolGeneration++;
    const existing = this.entries.splice(0, this.entries.length);
    const drainingSnapshot = [...this.draining];
    this.draining.clear();
    this.scalePromise = null;
    for (const entry of existing) {
      await this.disposeEntryOnce(entry, disposeContext);
    }
    for (const entry of drainingSnapshot) {
      await this.waitForEntryIdle(entry);
      await this.disposeEntryOnce(entry, disposeContext);
    }
  }
}

/**
 * Work-stealing shared cursor queue (B1).
 *
 * Workers pull the next unprocessed item index as soon as they finish their
 * current item, keeping all contexts busy even when document lengths vary
 * while preserving exact output ordering.
 */
export async function runWorkStealingQueue<TItem, TWorker, TResult>(
  items: readonly TItem[],
  workers: readonly TWorker[],
  processItem: (worker: TWorker, item: TItem, index: number) => Promise<TResult>,
): Promise<TResult[]> {
  if (items.length === 0) return [];
  if (workers.length === 0) {
    throw new EmbedError("backend_unavailable", "No embedding contexts available for batch work");
  }

  const results = new Array<TResult>(items.length);
  let nextIdx = 0;
  const workerCount = Math.min(workers.length, items.length);

  await Promise.all(
    Array.from({ length: workerCount }, async (_, workerIndex) => {
      const worker = workers[workerIndex]!;
      while (nextIdx < items.length) {
        const index = nextIdx++;
        results[index] = await processItem(worker, items[index]!, index);
      }
    }),
  );

  return results;
}
