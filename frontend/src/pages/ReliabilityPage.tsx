import type { RunResult, ViewMode } from "../types/api";
import { FindingCard, KPICard, PageHeader, fmtNum, fmtPct } from "../components/Common";
import { PlotlyChart, useChartPalette } from "../components/PlotlyChart";

export function ReliabilityPage({
  run,
  viewMode,
  onInspectRow,
}: {
  run: RunResult;
  viewMode: ViewMode;
  onInspectRow: (rowIndex: number) => void;
}) {
  const palette = useChartPalette();
  const rel = run.sections.reliability ?? {};
  const cal = rel.calibration ?? {};
  const bins: Array<Record<string, any>> = (cal.bins ?? []).filter((b: any) => (b.count ?? 0) > 0);
  const hc = rel.high_confidence_errors ?? {};
  const errTree = rel.error_tree ?? {};
  const cohorts: Array<Record<string, any>> = (errTree.failing_cohorts ?? []).slice(0, 8);
  const noiseLevels: Array<Record<string, any>> = rel.noise_robustness?.levels ?? [];
  const relFindings = run.findings.filter((f) => f.module === "reliability");

  return (
    <div className="space-y-8">
      <PageHeader
        eyebrow="M7 · Reliability Analyzer"
        title="Calibration, High-Confidence Errors, Error Tree & Noise Robustness"
        subtitle="Test whether predicted probabilities match reality, isolate cohorts where mistakes concentrate, and measure sensitivity to input perturbations."
      />

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <KPICard
          label="Calibration ECE"
          value={fmtNum(cal.ece)}
          sublabel={`MCE ${fmtNum(cal.mce)}`}
          tone={cal.ece !== null && cal.ece >= 0.08 ? "warning" : "positive"}
        />
        <KPICard label="Brier Score" value={fmtNum(cal.brier_score)} sublabel="Lower is better" />
        <KPICard
          label="High-Conf Errors"
          value={String(hc.count ?? 0)}
          sublabel={`${fmtPct(hc.rate_of_test)} of test`}
          tone={(hc.count ?? 0) > 0 ? "critical" : "positive"}
        />
        <KPICard
          label="Error Cohorts Found"
          value={String(cohorts.length)}
          sublabel={`Base error ${fmtPct(errTree.overall_error_rate)}`}
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="editorial-card p-6">
          <h3 className="text-[15px] font-medium tracking-tight text-ink mb-1">
            Reliability Calibration Diagram
          </h3>
          <p className="text-xs text-muted mb-3">
            Points on the dashed diagonal indicate perfectly calibrated probabilities.
          </p>
          <PlotlyChart
            height={300}
            data={[
              {
                type: "scatter",
                mode: "lines",
                name: "Perfect Calibration",
                x: [0, 1],
                y: [0, 1],
                line: { color: palette.muted, dash: "dash", width: 1.4 },
              },
              {
                type: "scatter",
                mode: "lines+markers",
                name: "Model",
                x: bins.map((b) => b.mean_predicted_value ?? b.mean_predicted),
                y: bins.map((b) => b.fraction_of_positives ?? b.fraction_positive),
                marker: { color: palette.positive, size: 8 },
                line: { color: palette.positive, width: 2.5 },
              },
            ]}
            layout={{
              xaxis: { title: { text: "Mean Predicted Probability" }, range: [0, 1] },
              yaxis: { title: { text: "Observed Positive Rate" }, range: [0, 1] },
            }}
          />
        </div>

        <div className="editorial-card p-6">
          <h3 className="text-[15px] font-medium tracking-tight text-ink mb-1">
            Noise-Flip Robustness Curve
          </h3>
          <p className="text-xs text-muted mb-3">
            Share of test predictions that flip class under controlled Gaussian / categorical noise.
          </p>
          <PlotlyChart
            height={300}
            data={[
              {
                type: "scatter",
                mode: "lines+markers",
                name: "Flip Rate",
                x: noiseLevels.map((n) => `${(n.noise_level * 100).toFixed(0)}%`),
                y: noiseLevels.map((n) => (n.flip_rate ?? 0) * 100),
                marker: { color: palette.critical, size: 8 },
                line: { color: palette.critical, width: 2.5 },
              },
            ]}
            layout={{
              xaxis: { title: { text: "Perturbation Scale (% of Train SD)" } },
              yaxis: { title: { text: "Prediction Flip Rate (%)" } },
            }}
          />
        </div>
      </div>

      {cohorts.length > 0 && (
        <div className="editorial-card p-6 space-y-3">
          <h3 className="text-[15px] font-medium tracking-tight text-ink">
            Error Tree — Concentrated Failing Cohorts
          </h3>
          <PlotlyChart
            height={265}
            data={[
              {
                type: "bar",
                orientation: "h",
                y: cohorts.map((c) => c.rule_summary.slice(0, 48)).reverse(),
                x: cohorts.map((c) => (c.error_rate ?? 0) * 100).reverse(),
                text: cohorts
                  .map((c) => `${c.error_lift.toFixed(2)}x lift (n=${c.n_samples})`)
                  .reverse(),
                marker: { color: palette.critical },
              },
            ]}
            layout={{
              margin: { t: 10, r: 24, b: 42, l: 240 },
              xaxis: { title: { text: "Cohort Error Rate (%)" } },
            }}
          />
        </div>
      )}

      {(hc.top_errors ?? []).length > 0 && (
        <div className="editorial-card p-6 space-y-3">
          <h3 className="text-[15px] font-medium tracking-tight text-ink">
            Worst High-Confidence Mistakes (Click to Explain Row)
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-xs font-mono tabular-nums">
              <thead>
                <tr className="text-faint border-b border-hairline">
                  <th className="py-2.5 text-left font-medium">Row</th>
                  <th className="py-2.5 text-right font-medium">True</th>
                  <th className="py-2.5 text-right font-medium">Pred</th>
                  <th className="py-2.5 text-right font-medium">Confidence</th>
                  <th className="py-2.5 text-right font-medium">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline/70 text-ink/90">
                {hc.top_errors.slice(0, 8).map((err: any) => (
                  <tr key={err.row_index}>
                    <td className="py-2.5">#{err.row_index}</td>
                    <td className="py-2.5 text-right">{err.true_label}</td>
                    <td className="py-2.5 text-right text-critical font-medium">
                      {err.predicted_label}
                    </td>
                    <td className="py-2.5 text-right">{fmtPct(err.confidence)}</td>
                    <td className="py-2.5 text-right">
                      <button
                        type="button"
                        onClick={() => onInspectRow(Number(err.row_index))}
                        className="text-accent hover:underline font-sans font-medium"
                      >
                        Investigate →
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {relFindings.length > 0 && (
        <div className="space-y-3.5">
          {relFindings.map((f, i) => (
            <FindingCard key={`${f.id}-${i}`} finding={f} viewMode={viewMode} />
          ))}
        </div>
      )}
    </div>
  );
}
