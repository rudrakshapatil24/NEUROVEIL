import { useState } from "react";
import type { RunResult, ViewMode } from "../types/api";
import {
  DisclaimerBanner,
  EmptyState,
  FindingCard,
  KPICard,
  PageHeader,
  fmtNum,
  fmtPct,
} from "../components/Common";
import { PlotlyChart, useChartPalette } from "../components/PlotlyChart";

export function FairnessPage({ run, viewMode }: { run: RunResult; viewMode: ViewMode }) {
  const palette = useChartPalette();
  const fair = run.sections.fairness ?? {};
  const attrs: Record<string, any> = fair.attributes ?? {};
  const attrNames = Object.keys(attrs);
  const [selectedAttr, setSelectedAttr] = useState(attrNames[0] ?? "");
  const [contextMode, setContextMode] = useState<"assistive" | "punitive">("assistive");
  const fairFindings = run.findings.filter((f) => f.module === "fairness");

  if (attrNames.length === 0) {
    return (
      <div className="space-y-8">
        <PageHeader
          eyebrow="M6 · Bias & Fairness Analyzer"
          title="Group Fairness Profile"
          subtitle="Fairness analysis requires at least one configured sensitive attribute (e.g., sex, race, or education)."
        />
        <EmptyState
          title="No Sensitive Attributes Configured"
          description={
            fair.message ??
            "This dataset has no demographic attributes (such as Breast Cancer Wisconsin). Try Adult Income or Taiwan Credit Default to explore group fairness diagnostics."
          }
        />
      </div>
    );
  }

  const activeName = attrs[selectedAttr] ? selectedAttr : attrNames[0];
  const block = attrs[activeName];
  const groups: Array<Record<string, any>> = block?.groups ?? [];
  const unsup = groups.filter((g) => !g.suppressed && g.metrics);
  const disp = block?.disparities ?? {};
  const guide = fair.context_guide?.[contextMode];

  const primaryMetricKey =
    contextMode === "assistive" ? "true_positive_rate" : "false_positive_rate";
  const primaryMetricLabel =
    contextMode === "assistive" ? "True Positive Rate (Recall)" : "False Positive Rate";

  return (
    <div className="space-y-8">
      <PageHeader
        eyebrow="M6 · Bias & Fairness Analyzer"
        title="Group Fairness Profile & Uncertainty"
        subtitle="Built on Fairlearn MetricFrame with 95% bootstrap confidence intervals, group sample sizes, and small-n suppression."
      />

      <DisclaimerBanner
        title="No Single Universal Fairness Score"
        text="Demographic parity, equalized odds, and predictive parity cannot all be satisfied simultaneously when base rates differ across groups. Choose the metric matching your decision context (assistive vs. punitive) and always inspect sample sizes and 95% confidence intervals."
      />

      <div className="editorial-card p-5 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs text-muted">Sensitive Attribute:</span>
          {attrNames.map((name) => (
            <button
              key={name}
              type="button"
              onClick={() => setSelectedAttr(name)}
              className={`px-3 py-1 rounded-xl text-xs font-mono border transition ${
                activeName === name
                  ? "bg-surface border-accent text-accent font-medium shadow-sm"
                  : "bg-subtle border-hairline text-muted hover:text-ink"
              }`}
            >
              {name}
            </button>
          ))}
        </div>
        <div className="flex items-center gap-2">
          <span className="text-xs text-muted">Decision Context:</span>
          <div className="inline-flex rounded-xl liquid-pill p-0.5 text-xs">
            {(["assistive", "punitive"] as const).map((ctx) => (
              <button
                key={ctx}
                type="button"
                onClick={() => setContextMode(ctx)}
                className={`px-3 py-1 rounded-[10px] font-medium capitalize transition ${
                  contextMode === ctx
                    ? "bg-surface text-ink shadow-sm"
                    : "text-muted hover:text-ink"
                }`}
              >
                {ctx}
              </button>
            ))}
          </div>
        </div>
      </div>

      {guide && (
        <div className="editorial-card p-5 text-xs space-y-1.5">
          <div className="font-semibold text-positive uppercase tracking-[0.08em] text-[11px]">
            {guide.label}
          </div>
          <p className="text-muted text-[13px] leading-relaxed">{guide.interpretation}</p>
        </div>
      )}

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <KPICard
          label="Demographic Parity Diff"
          value={fmtNum(disp.demographic_parity_difference)}
          sublabel="Selection-rate gap"
          tone={disp.demographic_parity_difference >= 0.1 ? "warning" : "default"}
        />
        <KPICard
          label="Disparate Impact Ratio"
          value={fmtNum(disp.disparate_impact_ratio)}
          sublabel="4/5ths screen: < 0.80"
          tone={
            disp.disparate_impact_ratio !== null && disp.disparate_impact_ratio < 0.8
              ? "critical"
              : "positive"
          }
        />
        <KPICard
          label="Equalized Odds Diff"
          value={fmtNum(disp.equalized_odds_difference)}
          sublabel="Max(TPR gap, FPR gap)"
          tone={disp.equalized_odds_difference >= 0.12 ? "warning" : "default"}
        />
        <KPICard
          label="Suppressed Groups"
          value={String(block?.n_groups_suppressed ?? 0)}
          sublabel={`n < ${block?.min_subgroup_size ?? 30}`}
        />
      </div>

      {unsup.length > 0 && (
        <div className="editorial-card p-6">
          <h3 className="text-[15px] font-medium tracking-tight text-ink mb-2">
            {primaryMetricLabel} by '{activeName}' (with 95% Bootstrap CIs)
          </h3>
          <PlotlyChart
            height={300}
            data={[
              {
                type: "scatter",
                mode: "markers",
                name: primaryMetricLabel,
                x: unsup.map((g) => g.metrics[primaryMetricKey] ?? 0),
                y: unsup.map((g) => `${g.group} (n=${g.sample_size})`),
                marker: { color: palette.accent, size: 11 },
                error_x: {
                  type: "data",
                  symmetric: false,
                  array: unsup.map((g) => {
                    const hi = g.bootstrap_ci?.[primaryMetricKey]?.ci_high ?? g.bootstrap_ci?.[primaryMetricKey]?.upper;
                    return hi !== undefined && hi !== null
                      ? Math.max(0, hi - (g.metrics[primaryMetricKey] ?? 0))
                      : 0;
                  }),
                  arrayminus: unsup.map((g) => {
                    const lo = g.bootstrap_ci?.[primaryMetricKey]?.ci_low ?? g.bootstrap_ci?.[primaryMetricKey]?.lower;
                    return lo !== undefined && lo !== null
                      ? Math.max(0, (g.metrics[primaryMetricKey] ?? 0) - lo)
                      : 0;
                  }),
                  color: palette.positive,
                },
              },
            ]}
            layout={{
              margin: { t: 10, r: 24, b: 42, l: 165 },
              xaxis: { title: { text: primaryMetricLabel }, range: [0, 1] },
            }}
          />
        </div>
      )}

      <div className="editorial-card p-6 overflow-x-auto">
        <h3 className="text-[15px] font-medium tracking-tight text-ink mb-3">
          Per-Group Metrics &amp; Sample Sizes
        </h3>
        <table className="w-full text-xs font-mono tabular-nums">
          <thead>
            <tr className="text-faint border-b border-hairline">
              <th className="py-2.5 text-left font-sans font-medium">Group</th>
              <th className="py-2.5 text-right font-medium">n</th>
              <th className="py-2.5 text-right font-medium">Selection Rate</th>
              <th className="py-2.5 text-right font-medium">TPR (Recall)</th>
              <th className="py-2.5 text-right font-medium">FPR</th>
              <th className="py-2.5 text-right font-medium">Accuracy</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-hairline/70 text-ink/90">
            {groups.map((g) => (
              <tr key={g.group} className={g.suppressed ? "text-faint" : ""}>
                <td className="py-2.5 font-sans">
                  {g.group}
                  {g.suppressed && (
                    <span className="ml-2 text-[10px] text-warning">(suppressed: small n)</span>
                  )}
                </td>
                <td className="py-2.5 text-right">{g.sample_size}</td>
                <td className="py-2.5 text-right">{fmtPct(g.metrics?.selection_rate)}</td>
                <td className="py-2.5 text-right">{fmtPct(g.metrics?.true_positive_rate)}</td>
                <td className="py-2.5 text-right">{fmtPct(g.metrics?.false_positive_rate)}</td>
                <td className="py-2.5 text-right">{fmtPct(g.metrics?.accuracy)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {fairFindings.length > 0 && (
        <div className="space-y-3.5">
          {fairFindings.map((f, i) => (
            <FindingCard key={`${f.id}-${i}`} finding={f} viewMode={viewMode} />
          ))}
        </div>
      )}
    </div>
  );
}
