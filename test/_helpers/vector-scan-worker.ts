import { parentPort, workerData } from "node:worker_threads";
import { openReadOnlyVectorScanner, type VectorScanOptions, type VectorSearchTiming } from "../../src/index.js";

const { dbPath, options, gate }: { dbPath: string; options: VectorScanOptions; gate: Int32Array } = workerData;
const scanner = openReadOnlyVectorScanner(dbPath);
const trace: Omit<VectorSearchTiming, "durationMs">[] = [];
const hits = scanner.scanVector({ ...options, trace: ({ durationMs, ...event }) => {
  trace.push(event);
  if (event.stage === "vector_scan_knn" && event.attempt === 1) {
    parentPort!.postMessage("after-knn");
    if (Atomics.wait(gate, 0, 0, 5000) === "timed-out") throw new Error("writer did not commit");
  }
} });
const fresh = scanner.scanVector(options);
const empty = scanner.scanVector({ ...options, allowedPaths: { docs: [], private: [] } });
parentPort!.once("message", () => scanner.close());
parentPort!.postMessage({ hits, trace, fresh, empty });
