import { useMemo, useState } from "react";
import type { RunResult, ViewMode } from "../types/api";
import { DisclaimerBanner, FindingCard, KPICard, PageHeader, fmtNum } from "../components/Common";
import { PlotlyChart, useChartPalette } from "../components/PlotlyChart";

export function ExplainabilityPage({ run, viewMode }: { run: RunResult; viewMode: ViewMode }) {
  const palette = useChartPalette();
  const fi = run.sections.feature_importance ?? {};
  const shapGlobal = fi.shap_global ?? {};
  const shapFeatures: Array<Record<string, any>> = (shapGlobal.features ?? []).slice(0, 12);
  const permBlock = fi.permutation_importance ?? {};
  const permFeatures: Array<Record<string, any>> = (permBlock.features ?? []).slice(0, 12);
  const pdpList: Array<Record<string, any>> = fi.pdp_ice ?? [];
  const clusters: Array<Record<string, any>> = fi.correlation_clusters?.clusters ?? [];
  const rawBeeswarm: Array<Record<string, any>> = shapGlobal.beeswarm_sample ?? [];
  const beeswarmPoints = useMemo(
    () =>
      rawBeeswarm.flatMap((entry) => {
        if (Array.isArray(entry.shap_values)) {
          return entry.shap_values.map((sv: number, idx: number) => ({
            feature: entry.feature,
            shap_value: sv,
            feature_value: entry.feature_values?.[idx] ?? "",
          }));
        }
        return [entry];
      }),
    [rawBeeswarm]
  );
  const xaiFindings = run.findings.filter((f) => f.module === "feature_importance");

  const [pdpIdx, setPdpIdx] = useState(0);
  const activePdp = pdpList[pdpIdx] ?? null;

  return (
    <div className="space-y-8">
      <PageHeader
        eyebrow="M4 · Global Explainability"
        title="Feature Importance, SHAP, PDP/ICE & Collinearity"
        subtitle="Understand which features drive predictions globally, how feature values bend model probabilities, and where correlated features may split attribution credit."
      />

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <KPICard
          label="SHAP Explainer"
          value={String(shapGlobal.explainer_type ?? "n/a")}
          sublabel={`Space: ${shapGlobal.output_space ?? "n/a"}`}
          tone="accent"
        />
        <KPICard
          label="SHAP Additivity Err"
          value={
            shapGlobal.additivity_max_error !== null && shapGlobal.additivity_max_error !== undefined
              ? Number(shapGlobal.additivity_max_error).toExponential(1)
              : "n/a"
          }
          sublabel={`${shapGlobal.n_eval_rows ?? 0} eval rows`}
          tone="positive"
        />
        <KPICard
          label="Correlation Clusters"
          value={String(clusters.length)}
          sublabel="Pairwise |r| ≥ 0.80"
          tone={clusters.length > 0 ? "warning" : "positive"}
        />
        <KPICard
          label="Top Feature"
          value={String(shapFeatures[0]?.feature ?? permFeatures[0]?.feature ?? "n/a").slice(0, 16)}
          sublabel="By global SHAP"
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="editorial-card p-6">
          <h3 className="text-[15px] font-medium tracking-tight text-ink mb-1">
            Global Mean |SHAP| Importance
          </h3>
          <p className="text-xs text-muted mb-3">
            Average magnitude of each feature's contribution across evaluated test rows.
          </p>
          <PlotlyChart
            height={320}
            data={[
              {
                type: "bar",
                orientation: "h",
                y: shapFeatures.map((f) => f.feature).reverse(),
                x: shapFeatures.map((f) => f.mean_abs_shap ?? 0).reverse(),
                marker: { color: palette.accent },
              },
            ]}
            layout={{
              margin: { t: 10, r: 20, b: 42, l: 155 },
              xaxis: { title: { text: "Mean |SHAP Value|" } },
            }}
          />
        </div>

        <div className="editorial-card p-6">
          <h3 className="text-[15px] font-medium tracking-tight text-ink mb-1">
            Permutation Importance (Test Split)
          </h3>
          <p className="text-xs text-muted mb-3">
            Score drop when each feature is randomly shuffled (whiskers show ±1 SD across repeats).
          </p>
          <PlotlyChart
            height={320}
            data={[
              {
                type: "bar",
                orientation: "h",
                y: permFeatures.map((f) => f.feature).reverse(),
                x: permFeatures.map((f) => f.importance_mean ?? f.mean_importance ?? 0).reverse(),
                error_x: {
                  type: "data",
                  array: permFeatures.map((f) => f.importance_std ?? f.std_importance ?? 0).reverse(),
                  color: palette.warning,
                },
                marker: { color: palette.positive },
              },
            ]}
            layout={{
              margin: { t: 10, r: 20, b: 42, l: 155 },
              xaxis: { title: { text: "Importance Drop" } },
            }}
          />
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {viewMode === "advanced" && beeswarmPoints.length > 0 && (
          <div className="editorial-card p-6">
            <h3 className="text-[15px] font-medium tracking-tight text-ink mb-1">
              Interactive SHAP Beeswarm
            </h3>
            <p className="text-xs text-muted mb-3">
              Each point is a test row; Teal pushes toward positive, Crimson pushes toward negative.
            </p>
            <PlotlyChart
              height={320}
              data={[
                {
                  type: "scatter",
                  mode: "markers",
                  x: beeswarmPoints.map((b) => b.shap_value),
                  y: beeswarmPoints.map((b) => b.feature),
                  text: beeswarmPoints.map(
                    (b) => `${b.feature}=${b.feature_value} | SHAP=${fmtNum(b.shap_value, 4)}`
                  ),
                  marker: {
                    size: 5,
                    opacity: 0.72,
                    color: beeswarmPoints.map((b) =>
                      (b.shap_value ?? 0) >= 0 ? palette.positive : palette.critical
                    ),
                  },
                },
              ]}
              layout={{
                margin: { t: 10, r: 20, b: 42, l: 155 },
                xaxis: { title: { text: "SHAP Contribution" } },
              }}
            />
          </div>
        )}

        {activePdp && (
          <div className={`editorial-card p-6 ${viewMode === "simple" ? "lg:col-span-2" : ""}`}>
            <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
              <div>
                <h3 className="text-[15px] font-medium tracking-tight text-ink">
                  Partial Dependence (PDP) &amp; ICE Curves
                </h3>
                <p className="text-xs text-muted mt-0.5">
                  Bold line shows the average partial dependence; thin lines show individual rows.
                </p>
              </div>
              <select
                value={pdpIdx}
                onChange={(e) => setPdpIdx(Number(e.target.value))}
                className="px-3 py-1.5 rounded-xl bg-subtle border border-hairline text-xs font-mono text-ink"
              >
                {pdpList.map((p, idx) => (
                  <option key={p.feature} value={idx}>
                    {p.feature}
                  </option>
                ))}
              </select>
            </div>
            <PlotlyChart
              height={300}
              data={[
                ...(activePdp.ice_curves ?? []).slice(0, 15).map((curve: any, i: number) => {
                  const yVals: number[] = Array.isArray(curve) ? curve : (curve?.values ?? []);
                  const label =
                    curve?.row_index !== undefined ? `ICE Row #${curve.row_index}` : `ICE #${i + 1}`;
                  return {
                    type: "scatter" as const,
                    mode: "lines" as const,
                    showlegend: false,
                    x: activePdp.grid_values ?? [],
                    y: yVals,
                    hovertemplate: `${label}<br>${activePdp.feature}: %{x:.3g}<br>Prob: %{y:.1%}<extra></extra>`,
                    line: { color: palette.iceLine, width: 1 },
                    name: label,
                  };
                }),
                {
                  type: "scatter",
                  mode: "lines",
                  name: "Average PDP",
                  x: activePdp.grid_values ?? [],
                  y: activePdp.pdp_values ?? [],
                  hovertemplate: `Average PDP<br>${activePdp.feature}: %{x:.3g}<br>Prob: %{y:.1%}<extra></extra>`,
                  line: { color: palette.accent, width: 3 },
                },
              ]}
              layout={{
                xaxis: { title: { text: activePdp.feature } },
                yaxis: {
                  title: { text: "Predicted Positive Probability" },
                  range: [0, 1],
                  tickformat: ".0%",
                },
              }}
            />
          </div>
        )}
      </div>

      {clusters.length > 0 && (
        <DisclaimerBanner
          title="Collinearity Caution"
          text={`Detected ${clusters.length} strongly correlated feature cluster(s) (|r| ≥ 0.80). Correlated features can share or hide importance under both Permutation and SHAP.`}
        />
      )}

      {xaiFindings.length > 0 && (
        <div className="space-y-3.5">
          {xaiFindings.map((f, i) => (
            <FindingCard key={`${f.id}-${i}`} finding={f} viewMode={viewMode} />
          ))}
        </div>
      )}
    </div>
  );
}
