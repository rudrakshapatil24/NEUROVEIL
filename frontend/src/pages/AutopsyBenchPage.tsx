import { useEffect, useState } from "react";
import { FlaskConical, Loader2, XCircle } from "lucide-react";
import { api } from "../api/client";
import type { BenchInjectorInfo, BenchJobStatus, BenchSummary } from "../types/api";
import { KPICard, PageHeader, fmtPct } from "../components/Common";
import { PlotlyChart, useChartPalette } from "../components/PlotlyChart";

interface AutopsyBenchPageProps {
  benchJob: BenchJobStatus | null;
  benchSummary: BenchSummary | null;
  benchError: string | null;
  onStartBench: (severity: number) => void;
  onCancelBench: () => void;
  staticDemo?: boolean;
  precomputedInjectors?: BenchInjectorInfo[];
  benchLoading?: boolean;
}

export function AutopsyBenchPage({
  benchJob,
  benchSummary,
  benchError,
  onStartBench,
  onCancelBench,
  staticDemo = false,
  precomputedInjectors,
  benchLoading = false,
}: AutopsyBenchPageProps) {
  const palette = useChartPalette();
  const [injectors, setInjectors] = useState<BenchInjectorInfo[]>(precomputedInjectors ?? []);
  const [severity, setSeverity] = useState(0.85);

  const isRunning =
    benchJob !== null && (benchJob.status === "queued" || benchJob.status === "running");

  useEffect(() => {
    if (staticDemo) {
      if (precomputedInjectors) {
        setInjectors(precomputedInjectors);
      }
      return;
    }
    void api
      .listBenchInjectors()
      .then(setInjectors)
      .catch(() => {
        // Handled cleanly if backend is offline
      });
  }, [staticDemo, precomputedInjectors]);

  const faultEntries = benchSummary ? Object.entries(benchSummary.fault_recall) : [];

  return (
    <div className="space-y-8">
      <PageHeader
        eyebrow="Original Contribution #1 · Self-Validation Suite"
        title="Autopsy Bench — Planted-Fault Detector Validation"
        subtitle="Plants 6 independently validated faults into clean data, pairs them with clean control runs, and measures real Detector Recall and False-Positive Rates asynchronously."
      />

      {staticDemo ? (
        <div
          role="status"
          className="editorial-card p-5 flex flex-wrap items-center justify-between gap-4 text-xs"
        >
          <div className="space-y-1">
            <div className="text-[11px] font-semibold uppercase tracking-[0.1em] text-accent">
              Precomputed Autopsy Bench Result · v1.0.1
            </div>
            <p className="text-muted leading-relaxed">
              Showing genuine precomputed benchmark output (Dataset: <code className="font-mono">synthetic_clean</code> · Random Forest · Seeds: <code className="font-mono">[42, 43]</code> · Severity: <code className="font-mono">0.85</code>). Run NEUROVEIL locally to execute live Autopsy Bench sweeps.
            </p>
          </div>
          {benchLoading && (
            <span className="inline-flex items-center gap-1.5 text-muted">
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              Loading benchmark sample...
            </span>
          )}
        </div>
      ) : (
        <div className="editorial-card p-5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-4 text-xs">
            <label className="flex items-center gap-2.5">
              <span className="text-muted">Fault Severity:</span>
              <input
                type="range"
                min={0.3}
                max={1.0}
                step={0.05}
                value={severity}
                disabled={isRunning}
                onChange={(e) => setSeverity(Number(e.target.value))}
                className="accent-accent"
              />
              <span className="font-mono text-accent font-medium">{severity.toFixed(2)}</span>
            </label>
            <span className="text-faint font-mono">
              Dataset: synthetic_clean · Seeds: [42, 43]
            </span>
          </div>
          <button
            type="button"
            disabled={isRunning}
            onClick={() => onStartBench(severity)}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-medium bg-ink text-canvas hover:opacity-90 disabled:opacity-50 transition"
          >
            {isRunning ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : (
              <FlaskConical className="w-4 h-4" />
            )}
            {isRunning ? "Running Autopsy Bench..." : "Run Live Autopsy Bench"}
          </button>
        </div>
      )}

      {isRunning && benchJob && (
        <div className="liquid-glass rounded-2xl p-5 space-y-3">
          <div className="flex items-center justify-between gap-4">
            <div>
              <div className="text-[11px] font-semibold uppercase tracking-[0.1em] text-accent">
                Autopsy Bench Active · {benchJob.bench_id}
              </div>
              <div className="text-sm text-ink mt-1">
                {benchJob.stage || "Running clean controls and 6 fault injectors..."}
              </div>
            </div>
            <button
              type="button"
              onClick={onCancelBench}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium bg-surface border border-hairline text-muted hover:border-critical/40 hover:text-critical transition"
            >
              <XCircle className="w-3.5 h-3.5" />
              Stop Polling
            </button>
          </div>
          <div className="w-full h-1.5 rounded-full bg-subtle overflow-hidden">
            <div
              className="h-full bg-accent transition-all duration-300 rounded-full"
              style={{ width: `${Math.max(5, benchJob.progress_pct ?? 10)}%` }}
            />
          </div>
          <p className="text-xs text-muted">
            You can switch to other tabs while Autopsy Bench runs in the background; progress and results stay preserved.
          </p>
        </div>
      )}

      {benchError && (
        <div className="rounded-xl bg-critical/10 border border-critical/30 p-4 text-sm text-critical">
          {benchError}
        </div>
      )}

      {!benchSummary && injectors.length > 0 && (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {injectors.map((inj) => (
            <div key={inj.fault_id} className="editorial-card p-5 space-y-2">
              <div className="font-mono text-[11px] text-accent">{inj.fault_id}</div>
              <div className="text-sm font-medium text-ink">{inj.display_name}</div>
              <p className="text-xs text-muted leading-relaxed">{inj.description}</p>
              <div className="text-[11px] font-mono text-faint pt-1">
                Target detectors: {inj.expected_finding_ids.join(", ")}
              </div>
            </div>
          ))}
        </div>
      )}

      {benchSummary && (
        <>
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
            <KPICard
              label="Overall Detector Recall"
              value={fmtPct(benchSummary.overall_detector_recall)}
              sublabel={`${benchSummary.n_fault_trials} fault trials`}
              tone="positive"
            />
            <KPICard
              label="Root-Cause Top-1"
              value={fmtPct(benchSummary.root_cause_top1_accuracy)}
              sublabel={`Top-3: ${fmtPct(benchSummary.root_cause_top3_accuracy)}`}
              tone="accent"
            />
            <KPICard
              label="Clean-Control Runs"
              value={String(benchSummary.n_clean_controls)}
              sublabel="Zero-fault baselines"
            />
            <KPICard
              label="Max Clean FPR"
              value={fmtPct(Math.max(...Object.values(benchSummary.clean_control_fpr)))}
              sublabel="Across tracked detectors"
              tone={
                Math.max(...Object.values(benchSummary.clean_control_fpr)) === 0
                  ? "positive"
                  : "warning"
              }
            />
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <div className="editorial-card p-6">
              <h3 className="text-[15px] font-medium tracking-tight text-ink mb-2">
                Measured Detector Recall by Fault Injector
              </h3>
              <PlotlyChart
                height={300}
                data={[
                  {
                    type: "bar",
                    orientation: "h",
                    y: faultEntries.map(([, v]) => v.display_name).reverse(),
                    x: faultEntries.map(([, v]) => v.recall * 100).reverse(),
                    marker: { color: palette.positive },
                  },
                ]}
                layout={{
                  margin: { t: 10, r: 20, b: 42, l: 195 },
                  xaxis: { title: { text: "Measured Recall (%)" }, range: [0, 105] },
                }}
              />
            </div>

            <div className="editorial-card p-6 space-y-3">
              <h3 className="text-[15px] font-medium tracking-tight text-ink">
                Clean-Control False-Positive Rate (FPR)
              </h3>
              <table className="w-full text-xs font-mono tabular-nums">
                <thead>
                  <tr className="text-faint border-b border-hairline">
                    <th className="py-2.5 text-left font-medium">Detector</th>
                    <th className="py-2.5 text-right font-medium">Clean-Control FPR</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-hairline/70 text-ink/90">
                  {Object.entries(benchSummary.clean_control_fpr).map(([det, fpr]) => (
                    <tr key={det}>
                      <td className="py-2.5">{det}</td>
                      <td className="py-2.5 text-right text-positive font-medium">
                        {fmtPct(fpr)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
