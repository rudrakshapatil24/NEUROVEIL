import { useEffect, useRef, useState } from "react";
import { Loader2, Search } from "lucide-react";
import { api } from "../api/client";
import type { ExplainRowResponse, RunResult, TrustLevel, ViewMode } from "../types/api";
import {
  DisclaimerBanner,
  KPICard,
  PageHeader,
  TrustBadge,
  fmtNum,
  fmtPct,
} from "../components/Common";
import { PlotlyChart, useChartPalette } from "../components/PlotlyChart";

export function RowInspectorPage({
  run,
  viewMode,
  initialRowIndex,
  staticDemo = false,
  precomputedExplanations,
}: {
  run: RunResult;
  viewMode: ViewMode;
  initialRowIndex: number | null;
  staticDemo?: boolean;
  precomputedExplanations?: Record<string, ExplainRowResponse>;
}) {
  const palette = useChartPalette();
  const localMeta = run.sections.local_investigator ?? {};
  const suggested: number[] = localMeta.suggested_row_indices ?? [0];
  const maxRow = Math.max(0, (localMeta.n_test_rows ?? run.dataset.n_test) - 1);

  const [rowIndex, setRowIndex] = useState<number>(initialRowIndex ?? suggested[0] ?? 0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<ExplainRowResponse | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const cacheRef = useRef<Map<string, ExplainRowResponse>>(new Map());

  const loadExplanation = async (idx: number) => {
    if (staticDemo) {
      abortRef.current?.abort();
      setLoading(false);
      const pre = precomputedExplanations?.[String(idx)];
      if (pre) {
        setError(null);
        setData(pre);
      } else {
        setData(null);
        const available = Object.keys(precomputedExplanations ?? {}).join(", ");
        setError(
          `Row #${idx} is not precomputed in Static Showcase Mode (available sample rows: ${available || "none"}). Run NEUROVEIL locally for on-demand explanations of any test row.`
        );
      }
      return;
    }

    const cacheKey = `${run.metadata.run_id}:${idx}`;
    const cached = cacheRef.current.get(cacheKey);
    if (cached) {
      abortRef.current?.abort();
      setError(null);
      setLoading(false);
      setData(cached);
      return;
    }

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setLoading(true);
    setError(null);
    try {
      const resp = await api.explainRow(run.metadata.run_id, idx, 5, controller.signal);
      if (!controller.signal.aborted) {
        cacheRef.current.set(cacheKey, resp);
        setData(resp);
      }
    } catch (err: any) {
      if (!controller.signal.aborted) {
        setError(err?.message ?? "Failed to compute local explanation.");
      }
    } finally {
      if (!controller.signal.aborted) {
        setLoading(false);
      }
    }
  };

  useEffect(() => {
    const target = initialRowIndex ?? suggested[0] ?? 0;
    setRowIndex(target);
    void loadExplanation(target);
    return () => abortRef.current?.abort();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [run.metadata.run_id, initialRowIndex]);

  const exp = data?.explanation ?? null;
  const trust = exp?.trust_indicator ?? null;
  const shapRows: Array<Record<string, any>> = (exp?.shap_waterfall?.contributions ?? []).slice(
    0,
    10
  );
  const limeRows: Array<Record<string, any>> = (exp?.lime_explanation?.contributions ?? []).slice(
    0,
    10
  );
  const featAgree = trust?.agreement?.feature_agreement;
  const signAgree = trust?.agreement?.sign_agreement;
  const limeStab = trust?.lime_stability?.stability_score;
  const oodPct = trust?.ood?.ood_percentile;
  const isOod = Boolean(trust?.ood?.is_ood);
  const corrTop: string[] = trust?.correlated_top_features ?? [];

  return (
    <div className="space-y-8">
      <PageHeader
        eyebrow="M5 · Individual Prediction Investigator"
        title="Local SHAP, Multi-Seed LIME & Explanation Trust Indicator"
        subtitle="Investigate why the model made a specific prediction on any held-out test row, computed on demand off the blocking event loop."
      />

      <div className="editorial-card p-5 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs text-muted">Suggested rows (worst errors):</span>
          {suggested.map((idx) => (
            <button
              key={idx}
              type="button"
              onClick={() => {
                setRowIndex(idx);
                void loadExplanation(idx);
              }}
              className={`px-3 py-1 rounded-xl text-xs font-mono border transition ${
                rowIndex === idx
                  ? "bg-surface border-accent text-accent font-medium shadow-sm"
                  : "bg-subtle border-hairline text-muted hover:text-ink"
              }`}
            >
              Row #{idx}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-2">
          <input
            type="number"
            min={0}
            max={maxRow}
            value={rowIndex}
            onChange={(e) => setRowIndex(Math.max(0, Math.min(maxRow, Number(e.target.value))))}
            aria-label="Test row index"
            className="w-24 px-3 py-1.5 rounded-xl bg-subtle border border-hairline font-mono text-xs text-ink"
          />
          <button
            type="button"
            disabled={loading}
            onClick={() => void loadExplanation(rowIndex)}
            className="inline-flex items-center gap-1.5 px-4 py-1.5 rounded-xl text-xs font-medium bg-ink text-canvas hover:opacity-90 disabled:opacity-50 transition"
          >
            {loading ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Search className="w-3.5 h-3.5" />
            )}
            Explain Row
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-xl bg-critical/10 border border-critical/30 p-4 text-sm text-critical">
          {error}
        </div>
      )}

      {loading && (
        <div className="editorial-card p-10 flex items-center justify-center gap-3 text-sm text-muted">
          <Loader2 className="w-5 h-5 animate-spin text-accent" />
          Computing local SHAP, 5-seed LIME stability, and k-NN OOD distance for Row #{rowIndex}...
        </div>
      )}

      {!loading && exp && (
        <>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <KPICard
              label={`Row #${exp.row_index} Prediction`}
              value={
                exp.predicted_class === 1
                  ? run.dataset.positive_label
                  : run.dataset.negative_label
              }
              sublabel={`True: ${exp.true_label === 1 ? run.dataset.positive_label : run.dataset.negative_label} (${exp.is_error ? "Error" : "Correct"})`}
              tone={exp.is_error ? "critical" : "positive"}
            />
            <KPICard
              label="Predicted Probability"
              value={fmtPct(exp.predicted_proba)}
              sublabel={`Threshold ${fmtNum(run.config.decision_threshold ?? 0.5, 2)}`}
              tone="accent"
            />
            <KPICard
              label="SHAP–LIME Agreement"
              value={fmtPct(featAgree)}
              sublabel={`Sign agreement ${fmtPct(signAgree)}`}
            />
            <KPICard
              label="k-NN OOD Percentile"
              value={
                oodPct !== null && oodPct !== undefined ? `${Number(oodPct).toFixed(1)}th` : "n/a"
              }
              sublabel={isOod ? "Flagged unusual (OOD)" : "In-distribution"}
              tone={isOod ? "critical" : "positive"}
            />
          </div>

          {trust && (
            <div className="editorial-card p-6 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-[15px] font-medium tracking-tight text-ink">
                  Explanation Trust Indicator
                </h3>
                <TrustBadge level={trust.trust_level as TrustLevel} />
              </div>
              <DisclaimerBanner
                title="Epistemic Guardrail — Consistency Signal, Not Proof"
                text={trust.disclaimer ?? localMeta.disclaimer}
              />
              {viewMode === "advanced" && (
                <div className="grid grid-cols-2 lg:grid-cols-4 gap-3 text-xs font-mono">
                  <div className="p-3 rounded-xl bg-subtle border border-hairline">
                    <div className="text-faint font-sans">5-Seed LIME Stability</div>
                    <div className="text-ink mt-1">{fmtPct(limeStab)}</div>
                  </div>
                  <div className="p-3 rounded-xl bg-subtle border border-hairline">
                    <div className="text-faint font-sans">Feature Agreement</div>
                    <div className="text-ink mt-1">{fmtPct(featAgree)}</div>
                  </div>
                  <div className="p-3 rounded-xl bg-subtle border border-hairline">
                    <div className="text-faint font-sans">Sign Agreement</div>
                    <div className="text-ink mt-1">{fmtPct(signAgree)}</div>
                  </div>
                  <div className="p-3 rounded-xl bg-subtle border border-hairline">
                    <div className="text-faint font-sans">Collinear Top-k Flag</div>
                    <div className="text-ink mt-1">
                      {corrTop.length > 0 ? `YES (${corrTop.length})` : "No"}
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="editorial-card p-6">
              <h3 className="text-[15px] font-medium tracking-tight text-ink mb-1">
                Local SHAP Contributions
              </h3>
              <p className="text-xs text-muted mb-3">
                Teal pushes toward {run.dataset.positive_label}; Crimson pushes toward{" "}
                {run.dataset.negative_label}.
              </p>
              <PlotlyChart
                height={310}
                data={[
                  {
                    type: "bar",
                    orientation: "h",
                    y: shapRows.map((r) => `${r.feature} (${r.value})`).reverse(),
                    x: shapRows.map((r) => r.shap_value ?? 0).reverse(),
                    marker: {
                      color: shapRows
                        .map((r) => ((r.shap_value ?? 0) >= 0 ? palette.positive : palette.critical))
                        .reverse(),
                    },
                  },
                ]}
                layout={{
                  margin: { t: 10, r: 20, b: 42, l: 175 },
                  xaxis: { title: { text: "SHAP Value" } },
                }}
              />
            </div>

            <div className="editorial-card p-6">
              <h3 className="text-[15px] font-medium tracking-tight text-ink mb-1">
                LIME Local Surrogate Weights
              </h3>
              <p className="text-xs text-muted mb-3">
                Local linear weights fit on perturbed neighbors around Row #{exp.row_index}.
              </p>
              <PlotlyChart
                height={310}
                data={[
                  {
                    type: "bar",
                    orientation: "h",
                    y: limeRows.map((r) => `${r.feature} (${r.value})`).reverse(),
                    x: limeRows.map((r) => r.lime_weight ?? 0).reverse(),
                    marker: {
                      color: limeRows
                        .map((r) => ((r.lime_weight ?? 0) >= 0 ? palette.positive : palette.critical))
                        .reverse(),
                    },
                  },
                ]}
                layout={{
                  margin: { t: 10, r: 20, b: 42, l: 175 },
                  xaxis: { title: { text: "LIME Weight" } },
                }}
              />
            </div>
          </div>
        </>
      )}
    </div>
  );
}
