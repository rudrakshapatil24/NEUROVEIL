import type { RunResult, ViewMode } from "../types/api";
import {
  DatasetCaveatsNotice,
  DisclaimerBanner,
  FindingCard,
  KPICard,
  PageHeader,
  fmtNum,
  fmtPct,
} from "../components/Common";
import { PlotlyChart, useChartPalette } from "../components/PlotlyChart";

export function DataHealthPage({ run, viewMode }: { run: RunResult; viewMode: ViewMode }) {
  const palette = useChartPalette();
  const dh = run.sections.dataset_health ?? {};
  const dups = dh.duplicates ?? {};
  const missingCols: Array<Record<string, any>> = (dh.columns ?? dh.missingness ?? []).filter(
    (m: any) => (m.train_missing_rate ?? 0) > 0 || (m.test_missing_rate ?? 0) > 0
  );
  const driftRows: Array<Record<string, any>> = dh.drift ?? [];
  const leakRows: Array<Record<string, any>> = (dh.leakage_scan ?? []).slice(0, 12);
  const dataFindings = run.findings.filter((f) => f.module === "dataset_inspector");

  const topDrift = [...driftRows].sort((a, b) => (b.psi ?? 0) - (a.psi ?? 0)).slice(0, 12);

  return (
    <div className="space-y-8">
      <PageHeader
        eyebrow="M1 · Dataset Inspector"
        title="Data Quality, Drift & Leakage Scan"
        subtitle="Evaluates missingness patterns, train–test row overlap, BH-corrected feature distribution drift (KS, Chi-square, PSI), and single-feature leakage suspicions."
      />

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <KPICard
          label="Train↔Test Overlap"
          value={String(dups.n_train_test_overlap ?? dups.train_test_overlap_rows ?? 0)}
          sublabel={fmtPct(dups.train_test_overlap_rate ?? dups.train_test_overlap_rate_of_test ?? 0)}
          tone={(dups.n_train_test_overlap ?? dups.train_test_overlap_rows ?? 0) > 0 ? "critical" : "positive"}
        />
        <KPICard
          label="Drifted Features"
          value={String(driftRows.filter((d) => d.drift_flag).length)}
          sublabel={`of ${driftRows.length} tested (BH-adjusted)`}
          tone={driftRows.some((d) => d.drift_flag) ? "warning" : "positive"}
        />
        <KPICard
          label="Cols With Missing"
          value={String(missingCols.length)}
          sublabel="Train or Test"
        />
        <KPICard
          label="Leakage Suspects"
          value={String(leakRows.filter((l) => l.flagged).length)}
          sublabel="Heuristic AUC ≥ 0.92"
          tone={leakRows.some((l) => l.flagged) ? "critical" : "positive"}
        />
      </div>

      <DatasetCaveatsNotice caveats={run.dataset.caveats} />

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="editorial-card p-6">
          <h3 className="text-[15px] font-medium tracking-tight text-ink mb-1">
            Train-vs-Test Feature Drift (Top PSI)
          </h3>
          <p className="text-xs text-muted mb-3">
            PSI ≥ 0.10 with BH-adjusted p &lt; 0.05 signals moderate shift; PSI ≥ 0.25 signals
            strong shift.
          </p>
          <PlotlyChart
            height={300}
            data={[
              {
                type: "bar",
                orientation: "h",
                y: topDrift.map((d) => d.feature).reverse(),
                x: topDrift.map((d) => d.psi ?? 0).reverse(),
                marker: {
                  color: topDrift
                    .map((d) => (d.drift_flag ? palette.critical : palette.accent))
                    .reverse(),
                },
              },
            ]}
            layout={{
              margin: { t: 10, r: 20, b: 42, l: 145 },
              xaxis: { title: { text: "Population Stability Index (PSI)" } },
            }}
          />
        </div>

        <div className="editorial-card p-6">
          <h3 className="text-[15px] font-medium tracking-tight text-ink mb-1">
            Missing Value Rates
          </h3>
          <p className="text-xs text-muted mb-3">
            Compares missingness between training and test splits per feature.
          </p>
          {missingCols.length === 0 ? (
            <div className="h-[300px] flex items-center justify-center text-sm text-positive">
              Zero missing values detected in train or test splits.
            </div>
          ) : (
            <PlotlyChart
              height={300}
              data={[
                {
                  type: "bar",
                  name: "Train Missing %",
                  x: missingCols.map((m) => m.feature),
                  y: missingCols.map((m) => (m.train_missing_rate ?? 0) * 100),
                  marker: { color: palette.accent },
                },
                {
                  type: "bar",
                  name: "Test Missing %",
                  x: missingCols.map((m) => m.feature),
                  y: missingCols.map((m) => (m.test_missing_rate ?? 0) * 100),
                  marker: { color: palette.warning },
                },
              ]}
              layout={{
                barmode: "group",
                yaxis: { title: { text: "Missing (%)" } },
              }}
            />
          )}
        </div>
      </div>

      <div className="editorial-card p-6 space-y-4">
        <h3 className="text-[15px] font-medium tracking-tight text-ink">
          Single-Feature Leakage Heuristic Scan
        </h3>
        <DisclaimerBanner
          title="Heuristic Suspicion, Not Proof"
          text="A high single-feature ROC-AUC can indicate target leakage OR a genuinely strong domain predictor. Always confirm feature availability at prediction time."
        />
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="text-faint border-b border-hairline">
                <th className="py-2.5 text-left font-medium">Feature</th>
                <th className="py-2.5 text-left font-medium">Method</th>
                <th className="py-2.5 text-right font-medium">Univariate AUC</th>
                <th className="py-2.5 text-right font-medium">Flagged</th>
              </tr>
            </thead>
            <tbody className="font-mono tabular-nums divide-y divide-hairline/70">
              {leakRows.map((row) => (
                <tr key={row.feature} className={row.flagged ? "text-critical font-medium" : "text-ink/85"}>
                  <td className="py-2.5 font-sans">{row.feature}</td>
                  <td className="py-2.5 text-muted">{row.method}</td>
                  <td className="py-2.5 text-right">{fmtNum(row.univariate_auc, 4)}</td>
                  <td className="py-2.5 text-right">{row.flagged ? "YES" : "no"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {dataFindings.length > 0 && (
        <section className="space-y-3.5">
          <h3 className="text-base font-medium tracking-tight text-ink">Dataset Findings</h3>
          {dataFindings.map((f, i) => (
            <FindingCard key={`${f.id}-${i}`} finding={f} viewMode={viewMode} />
          ))}
        </section>
      )}
    </div>
  );
}
