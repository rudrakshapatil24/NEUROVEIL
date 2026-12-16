import type {
  BenchInjectorInfo,
  BenchJobStatus,
  BenchSummary,
  BuiltinDatasetInfo,
  DemoModelInfo,
  ExplainRowResponse,
  HealthResponse,
  JobStatus,
  RunConfig,
  RunResult,
} from "../types/api";

const API_BASE = "/api";

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.status = status;
  }
}

async function requestJson<T>(
  path: string,
  options?: RequestInit & { timeoutMs?: number }
): Promise<T> {
  const controller = new AbortController();
  const timeoutMs = options?.timeoutMs ?? 60_000;
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);

  try {
    const res = await fetch(`${API_BASE}${path}`, {
      ...options,
      signal: options?.signal ?? controller.signal,
      headers: {
        "Content-Type": "application/json",
        ...(options?.headers ?? {}),
      },
    });
    if (!res.ok) {
      let detail = `Request failed (${res.status})`;
      try {
        const body = await res.json();
        if (typeof body?.detail === "string") detail = body.detail;
      } catch {
        // Ignore non-JSON error body
      }
      throw new ApiError(detail, res.status);
    }
    return (await res.json()) as T;
  } catch (err) {
    if (err instanceof ApiError) throw err;
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiError("Request timed out or was cancelled.", 408);
    }
    throw new ApiError(
      "Cannot reach the NEUROVEIL backend. Make sure FastAPI is running on port 8000.",
      0
    );
  } finally {
    window.clearTimeout(timer);
  }
}

export const api = {
  health: () => requestJson<HealthResponse>("/health", { timeoutMs: 8_000 }),
  datasets: () => requestJson<BuiltinDatasetInfo[]>("/datasets"),
  models: () => requestJson<DemoModelInfo[]>("/models"),
  startAsyncRun: (config: RunConfig) =>
    requestJson<{ run_id: string; status: string }>("/runs/async", {
      method: "POST",
      body: JSON.stringify(config),
    }),
  getRunStatus: (runId: string) => requestJson<JobStatus>(`/runs/${runId}/status`),
  getRunResult: (runId: string) => requestJson<RunResult>(`/runs/${runId}`),
  explainRow: (runId: string, rowIndex: number, topK = 5, signal?: AbortSignal) =>
    requestJson<ExplainRowResponse>(`/runs/${runId}/explain-row`, {
      method: "POST",
      body: JSON.stringify({ row_index: rowIndex, top_k: topK }),
      timeoutMs: 90_000,
      signal,
    }),
  listBenchInjectors: () => requestJson<BenchInjectorInfo[]>("/bench/injectors"),
  runBench: (payload: {
    dataset_id: string;
    model_type: string;
    seeds: number[];
    severity: number;
    fault_ids?: string[] | null;
  }) =>
    requestJson<BenchSummary>("/bench/run", {
      method: "POST",
      body: JSON.stringify(payload),
      timeoutMs: 300_000,
    }),
  startAsyncBench: (payload: {
    dataset_id: string;
    model_type: string;
    seeds: number[];
    severity: number;
    fault_ids?: string[] | null;
  }) =>
    requestJson<{ bench_id: string; status: string; total_trials: number }>("/bench/run/async", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  getBenchStatus: (benchId: string) => requestJson<BenchJobStatus>(`/bench/${benchId}/status`),
  getBenchResult: (benchId: string) => requestJson<BenchSummary>(`/bench/${benchId}`),
  reportHtmlUrl: (runId: string) => `${API_BASE}/runs/${runId}/report.html`,
  reportJsonUrl: (runId: string) => `${API_BASE}/runs/${runId}/report.json`,
};
