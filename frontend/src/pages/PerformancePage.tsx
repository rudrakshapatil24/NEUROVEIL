import { useMemo, useState } from "react";
import type { RunResult, ViewMode } from "../types/api";
import { FindingCard, KPICard, PageHeader, fmtNum, fmtPct } from "../components/Common";
import { PlotlyChart, useChartPalette } from "../components/PlotlyChart";

export function PerformancePage({ run, viewMode }: { run: RunResult; viewMode: ViewMode }) {
  const palette = useChartPalette();
  const perf = run.sections.performance ?? {};
  const tm = perf.test_metrics ?? {};
  const trm = perf.train_metrics ?? {};
  const cis = perf.test_confidence_intervals ?? perf.bootstrap_ci ?? {};
  const sweep: Array<Record<string, any>> = Array.isArray(perf.threshold_sweep)
    ? perf.threshold_sweep
    : (perf.threshold_sweep?.points ?? []);
  const roc = perf.roc_curve ?? {};
  const pr = perf.pr_curve ?? {};
  const perfFindings = run.findings.filter(
    (f) => f.module === "performance" || f.module === "model_inspector"
  );

  const defaultIdx = useMemo(() => {
    const idx = sweep.findIndex((s) => Math.abs((s.threshold ?? 0) - 0.5) < 0.03);
    return idx >= 0 ? idx : Math.floor(sweep.length / 2);
  }, [sweep]);
  const [sweepIdx, setSweepIdx] = useState(defaultIdx);

  const activePoint = sweep[sweepIdx] ?? null;
  const cm = activePoint
    ? {
        tn: activePoint.tn ?? tm.confusion_matrix?.tn ?? 0,
        fp: activePoint.fp ?? tm.confusion_matrix?.fp ?? 0,
        fn: activePoint.fn ?? tm.confusion_matrix?.fn ?? 0,
        tp: activePoint.tp ?? tm.confusion_matrix?.tp ?? 0,
      }
    : tm.confusion_matrix ?? { tn: 0, fp: 0, fn: 0, tp: 0 };

  return (
    <div className="space-y-8">
      <PageHeader
        eyebrow="M3 · Performance Analyzer"
        title="Classification Metrics, Curves & Threshold Trade-offs"
        subtitle="Explore precision/recall trade-offs with the interactive threshold slider, inspect 95% bootstrap confidence intervals, and check train-vs-test generalization."
      />

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <KPICard
          label="ROC-AUC"
          value={fmtNum(tm.roc_auc)}
          sublabel={`Train ${fmtNum(trm.roc_auc)}`}
          tone="accent"
        />
        <KPICard
          label="PR-AUC"
          value={fmtNum(tm.pr_auc)}
          sublabel={`Train ${fmtNum(trm.pr_auc)}`}
          tone="positive"
        />
        <KPICard
          label="Log Loss"
          value={fmtNum(tm.log_loss)}
          sublabel={`Brier ${fmtNum(tm.brier_score)}`}
        />
        <KPICard
          label="F1 @ Threshold"
          value={fmtNum(activePoint?.f1 ?? tm.f1)}
          sublabel={`Prec ${fmtNum(activePoint?.precision ?? tm.precision)} · Rec ${fmtNum(activePoint?.recall ?? tm.recall)}`}
          tone="positive"
        />
      </div>

      {sweep.length > 0 && (
        <div className="editorial-card p-6 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-[15px] font-medium tracking-tight text-ink">
                Interactive Decision-Threshold Explorer
              </h3>
              <p className="text-xs text-muted mt-0.5">
                Slide the probability cutoff to observe Precision, Recall, F1, and confusion-matrix
                counts on the held-out test split.
              </p>
            </div>
            <div className="font-mono text-sm px-3.5 py-1.5 rounded-xl bg-subtle border border-hairline text-accent font-medium tabular-nums">
              Threshold = {fmtNum(activePoint?.threshold, 2)}
            </div>
          </div>
          <input
            type="range"
            min={0}
            max={sweep.length - 1}
            value={sweepIdx}
            onChange={(e) => setSweepIdx(Number(e.target.value))}
            aria-label="Decision threshold slider"
            className="w-full accent-accent"
          />
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs font-mono text-muted tabular-nums pt-1">
            <div>Precision: <span className="text-ink">{fmtPct(activePoint?.precision)}</span></div>
            <div>Recall: <span className="text-ink">{fmtPct(activePoint?.recall)}</span></div>
            <div>F1: <span className="text-ink">{fmtNum(activePoint?.f1)}</span></div>
            <div>FPR: <span className="text-ink">{fmtPct(activePoint?.fpr)}</span></div>
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="editorial-card p-5">
          <h3 className="text-sm font-medium tracking-tight text-ink mb-2">Confusion Matrix</h3>
          <PlotlyChart
            height={280}
            data={[
              {
                type: "heatmap",
                z: [
                  [cm.tn, cm.fp],
                  [cm.fn, cm.tp],
                ],
                x: [`Pred ${run.dataset.negative_label}`, `Pred ${run.dataset.positive_label}`],
                y: [`True ${run.dataset.negative_label}`, `True ${run.dataset.positive_label}`],
                colorscale: [
                  [0, palette.heatmapLow],
                  [1, palette.heatmapHigh],
                ],
                showscale: false,
                text: [
                  [`TN: ${cm.tn}`, `FP: ${cm.fp}`],
                  [`FN: ${cm.fn}`, `TP: ${cm.tp}`],
                ],
                texttemplate: "%{text}",
                textfont: { size: 13, family: "JetBrains Mono, monospace" },
              } as any,
            ]}
            layout={{ margin: { t: 10, r: 10, b: 42, l: 95 } }}
          />
        </div>

        <div className="editorial-card p-5">
          <h3 className="text-sm font-medium tracking-tight text-ink mb-2">
            ROC Curve (AUC = {fmtNum(tm.roc_auc)})
          </h3>
          <PlotlyChart
            height={280}
            data={[
              {
                type: "scatter",
                mode: "lines",
                name: "Model",
                x: roc.fpr ?? [],
                y: roc.tpr ?? [],
                line: { color: palette.accent, width: 2.5 },
              },
              {
                type: "scatter",
                mode: "lines",
                name: "Random",
                x: [0, 1],
                y: [0, 1],
                line: { color: palette.muted, dash: "dash", width: 1.4 },
              },
              ...(activePoint
                ? [
                    {
                      type: "scatter" as const,
                      mode: "markers" as const,
                      name: `t=${fmtNum(activePoint.threshold, 2)}`,
                      x: [activePoint.fpr ?? 0],
                      y: [activePoint.recall ?? 0],
                      marker: { color: palette.critical, size: 9 },
                    },
                  ]
                : []),
            ]}
            layout={{
              xaxis: { title: { text: "False Positive Rate" }, range: [0, 1] },
              yaxis: { title: { text: "True Positive Rate" }, range: [0, 1] },
            }}
          />
        </div>

        <div className="editorial-card p-5">
          <h3 className="text-sm font-medium tracking-tight text-ink mb-2">
            Precision-Recall Curve (PR-AUC = {fmtNum(tm.pr_auc)})
          </h3>
          <PlotlyChart
            height={280}
            data={[
              {
                type: "scatter",
                mode: "lines",
                name: "PR Curve",
                x: pr.recall ?? [],
                y: pr.precision ?? [],
                line: { color: palette.positive, width: 2.5 },
              },
            ]}
            layout={{
              xaxis: { title: { text: "Recall" }, range: [0, 1] },
              yaxis: { title: { text: "Precision" }, range: [0, 1] },
            }}
          />
        </div>
      </div>

      {viewMode === "advanced" && Object.keys(cis).length > 0 && (
        <div className="editorial-card p-6 space-y-3">
          <h3 className="text-[15px] font-medium tracking-tight text-ink">
            Stratified Bootstrap 95% Confidence Intervals
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-xs font-mono tabular-nums">
              <thead>
                <tr className="text-faint border-b border-hairline">
                  <th className="py-2.5 text-left font-sans font-medium">Metric</th>
                  <th className="py-2.5 text-right font-medium">Train</th>
                  <th className="py-2.5 text-right font-medium">Test</th>
                  <th className="py-2.5 text-right font-medium">95% CI Lower</th>
                  <th className="py-2.5 text-right font-medium">95% CI Upper</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline/70 text-ink/90">
                {Object.entries(cis).map(([metric, ci]: [string, any]) => (
                  <tr key={metric}>
                    <td className="py-2.5 font-sans">{metric}</td>
                    <td className="py-2.5 text-right text-muted">{fmtNum(trm[metric], 4)}</td>
                    <td className="py-2.5 text-right text-accent font-medium">
                      {fmtNum(tm[metric], 4)}
                    </td>
                    <td className="py-2.5 text-right">{fmtNum(ci?.ci_low ?? ci?.lower, 4)}</td>
                    <td className="py-2.5 text-right">{fmtNum(ci?.ci_high ?? ci?.upper, 4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {perfFindings.length > 0 && (
        <section className="space-y-3.5">
          <h3 className="text-base font-medium tracking-tight text-ink">
            Performance &amp; Baseline Findings
          </h3>
          {perfFindings.map((f, i) => (
            <FindingCard key={`${f.id}-${i}`} finding={f} viewMode={viewMode} />
          ))}
        </section>
      )}
    </div>
  );
}
