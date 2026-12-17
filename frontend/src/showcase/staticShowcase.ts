import type {
  BenchInjectorInfo,
  BenchSummary,
  ExplainRowResponse,
  RunResult,
} from "../types/api";

export function parseStaticDemoFlag(value: unknown): boolean {
  return typeof value === "string" && value.trim().toLowerCase() === "true";
}

export const IS_STATIC_DEMO: boolean = parseStaticDemoFlag(import.meta.env.VITE_STATIC_DEMO);

export const STATIC_SHOWCASE_NOTICE =
  "Static Showcase Mode — Exploring precomputed NEUROVEIL diagnostic results. Run locally for live model execution, custom CSV and BYOM analysis.";

export const REPO_URL = "https://github.com/rudrakshapatil24/NEUROVEIL";
export const RELEASE_V101_URL =
  "https://github.com/rudrakshapatil24/NEUROVEIL/releases/tag/v1.0.1";

export interface SampleProvenance {
  neuroveil_version: string;
  dataset_id: string;
  model_type: string;
  random_state?: number;
  seeds?: number[];
  severity?: number;
  generated_at: string;
  source: string;
  precomputed_row_indices?: number[];
}

export interface ShowcaseSampleEntry {
  sample_id: string;
  label: string;
  dataset_id: string;
  display_name: string;
  model_type: string;
  model_name: string;
  summary: string;
  run_url: string;
  report_html_url: string;
  report_json_url: string;
  n_findings: number;
  roc_auc?: number | null;
  provenance: SampleProvenance;
}

export interface ShowcaseManifest {
  schema_version: number;
  neuroveil_version: string;
  generated_at: string;
  default_sample_id: string;
  bench_url: string;
  samples: ShowcaseSampleEntry[];
}

export interface ShowcaseRunBundle {
  sample_id: string;
  label: string;
  provenance: SampleProvenance;
  run: RunResult;
  precomputed_row_explanations: Record<string, ExplainRowResponse>;
}

export interface ShowcaseBenchBundle {
  provenance: SampleProvenance;
  injectors: BenchInjectorInfo[];
  summary: BenchSummary;
}

const sampleBundleCache = new Map<string, ShowcaseRunBundle>();
let manifestCache: ShowcaseManifest | null = null;
let benchCache: ShowcaseBenchBundle | null = null;

export function clearShowcaseCache(): void {
  sampleBundleCache.clear();
  manifestCache = null;
  benchCache = null;
}

async function fetchStaticJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to load precomputed sample asset (${res.status}): ${url}`);
  }
  return (await res.json()) as T;
}

export async function loadShowcaseManifest(): Promise<ShowcaseManifest> {
  if (manifestCache) return manifestCache;
  const manifest = await fetchStaticJson<ShowcaseManifest>("/samples/manifest.json");
  manifestCache = manifest;
  return manifest;
}

export async function loadShowcaseSample(
  entry: ShowcaseSampleEntry
): Promise<ShowcaseRunBundle> {
  const cached = sampleBundleCache.get(entry.sample_id);
  if (cached) return cached;
  const bundle = await fetchStaticJson<ShowcaseRunBundle>(entry.run_url);
  sampleBundleCache.set(entry.sample_id, bundle);
  return bundle;
}

export async function loadShowcaseBench(benchUrl: string): Promise<ShowcaseBenchBundle> {
  if (benchCache) return benchCache;
  const bundle = await fetchStaticJson<ShowcaseBenchBundle>(benchUrl);
  benchCache = bundle;
  return bundle;
}
