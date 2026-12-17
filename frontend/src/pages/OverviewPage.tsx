import { useState } from "react";
import type { RunResult, Severity, ViewMode } from "../types/api";
import {
  DatasetCaveatsNotice,
  FindingCard,
  KPICard,
  PageHeader,
  fmtNum,
  fmtPct,
} from "../components/Common";

export function OverviewPage({
  run,
  viewMode,
  onNavigate,
}: {
  run: RunResult;
  viewMode: ViewMode;
  onNavigate: (tab: string) => void;
}) {
  const [sevFilter, setSevFilter] = useState<"all" | Severity>("all");

  const perf = run.sections.performance ?? {};
  const tm = perf.test_metrics ?? {};
  const rel = run.sections.reliability ?? {};
  const cal = rel.calibration ?? {};
  const rce = run.sections.root_causes ?? {};
  const modelInsp = run.sections.model_inspection ?? {};
  const baselines = modelInsp.baselines ?? {};

  const criticalCount = run.findings.filter((f) => f.severity === "critical").length;
  const warningCount = run.findings.filter((f) => f.severity === "warning").length;
  const filteredFindings =
    sevFilter === "all" ? run.findings : run.findings.filter((f) => f.severity === sevFilter);

  return (
    <div className="space-y-8">
      <PageHeader
        eyebrow={`Case File · Run ${run.metadata.run_id}`}
        title={`${run.dataset.display_name} — ${run.model.model_name}`}
        subtitle={
          viewMode === "simple"
            ? "Executive diagnostic summary, primary findings by severity, and recommended next actions."
            : "Complete diagnostic summary with baseline deltas, SHA-256 provenance, and filterable statistical evidence."
        }
      />

      <div className="grid grid-cols-2 lg:grid-cols-5 gap-4">
        <KPICard
          label="Test ROC-AUC"
          value={fmtNum(tm.roc_auc)}
          sublabel={`PR-AUC ${fmtNum(tm.pr_auc)}`}
          tone="accent"
        />
        <KPICard
          label="Test F1 Score"
          value={fmtNum(tm.f1)}
          sublabel={`Accuracy ${fmtPct(tm.accuracy)}`}
          tone="positive"
        />
        <KPICard
          label="Calibration ECE"
          value={fmtNum(cal.ece)}
          sublabel={`Brier ${fmtNum(cal.brier_score)}`}
          tone={cal.ece !== null && cal.ece >= 0.08 ? "warning" : "default"}
        />
        <KPICard
          label="Critical / Warnings"
          value={`${criticalCount} / ${warningCount}`}
          sublabel={`${run.findings.length} total findings`}
          tone={criticalCount > 0 ? "critical" : warningCount > 0 ? "warning" : "positive"}
        />
        <KPICard
          label="Candidate Causes"
          value={String(rce.n_hypotheses ?? 0)}
          sublabel="Cross-module RCE"
          tone={(rce.n_hypotheses ?? 0) > 0 ? "warning" : "positive"}
        />
      </div>

      {/* Supporting Baseline & Provenance Summary */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="editorial-card p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-[15px] font-medium tracking-tight text-ink">
              Model vs. Baselines (Test Split)
            </h2>
            <button
              onClick={() => onNavigate("performance")}
              className="text-xs font-medium text-accent hover:underline"
            >
              Inspect Performance →
            </button>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="text-faint border-b border-hairline">
                  <th className="py-2.5 text-left font-medium">Model</th>
                  <th className="py-2.5 text-right font-medium">Accuracy</th>
                  <th className="py-2.5 text-right font-medium">F1</th>
                  <th className="py-2.5 text-right font-medium">ROC-AUC</th>
                </tr>
              </thead>
              <tbody className="font-mono tabular-nums divide-y divide-hairline/70">
                <tr className="text-ink font-medium">
                  <td className="py-2.5 font-sans text-accent">
                    {run.model.model_name} (Evaluated)
                  </td>
                  <td className="py-2.5 text-right">{fmtNum(tm.accuracy)}</td>
                  <td className="py-2.5 text-right">{fmtNum(tm.f1)}</td>
                  <td className="py-2.5 text-right">{fmtNum(tm.roc_auc)}</td>
                </tr>
                {baselines.logistic_regression?.metrics && (
                  <tr className="text-muted">
                    <td className="py-2.5 font-sans">Logistic Regression Baseline</td>
                    <td className="py-2.5 text-right">
                      {fmtNum(baselines.logistic_regression.metrics.accuracy)}
                    </td>
                    <td className="py-2.5 text-right">
                      {fmtNum(baselines.logistic_regression.metrics.f1)}
                    </td>
                    <td className="py-2.5 text-right">
                      {fmtNum(baselines.logistic_regression.metrics.roc_auc)}
                    </td>
                  </tr>
                )}
                {baselines.majority_class?.metrics && (
                  <tr className="text-faint">
                    <td className="py-2.5 font-sans">Majority-Class Dummy</td>
                    <td className="py-2.5 text-right">
                      {fmtNum(baselines.majority_class.metrics.accuracy)}
                    </td>
                    <td className="py-2.5 text-right">
                      {fmtNum(baselines.majority_class.metrics.f1)}
                    </td>
                    <td className="py-2.5 text-right">
                      {fmtNum(baselines.majority_class.metrics.roc_auc)}
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>

        <div className="editorial-card p-6 space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-[15px] font-medium tracking-tight text-ink">
              Dataset &amp; Reproducibility Provenance
            </h2>
            <span className="text-[11px] font-mono text-faint">
              seed={run.metadata.random_state}
            </span>
          </div>
          <div className="grid grid-cols-2 gap-3 text-xs">
            <div className="p-3 rounded-xl bg-subtle border border-hairline">
              <div className="text-faint">Train / Test Rows</div>
              <div className="font-mono text-ink mt-1 tabular-nums">
                {run.dataset.n_train.toLocaleString()} / {run.dataset.n_test.toLocaleString()}
              </div>
            </div>
            <div className="p-3 rounded-xl bg-subtle border border-hairline">
              <div className="text-faint">Features (Num / Cat)</div>
              <div className="font-mono text-ink mt-1 tabular-nums">
                {run.dataset.n_features} ({run.dataset.numeric_features.length} /{" "}
                {run.dataset.categorical_features.length})
              </div>
            </div>
            <div className="p-3 rounded-xl bg-subtle border border-hairline">
              <div className="text-faint">Positive Class</div>
              <div className="font-mono text-positive mt-1">
                {run.dataset.positive_label} ({fmtPct(run.dataset.test_positive_rate)})
              </div>
            </div>
            <div className="p-3 rounded-xl bg-subtle border border-hairline">
              <div className="text-faint">Train SHA-256</div>
              <div className="font-mono text-muted mt-1 truncate">
                {run.metadata.train_sha256.slice(0, 16)}…
              </div>
            </div>
          </div>
          <DatasetCaveatsNotice caveats={run.dataset.caveats} />
          {viewMode === "advanced" && (
            <div className="text-[11px] font-mono text-faint pt-1">
              Python {run.metadata.python_version} · sklearn{" "}
              {run.metadata.library_versions["scikit-learn"]} · shap{" "}
              {run.metadata.library_versions.shap} · fairlearn{" "}
              {run.metadata.library_versions.fairlearn}
            </div>
          )}
        </div>
      </div>

      {/* Primary Findings Feed */}
      <section className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 className="text-lg font-medium tracking-tight text-ink">
            Primary Diagnostic Findings ({filteredFindings.length})
          </h2>
          <div className="inline-flex rounded-xl liquid-pill p-0.5 text-xs">
            {(["all", "critical", "warning", "info"] as const).map((s) => (
              <button
                key={s}
                onClick={() => setSevFilter(s)}
                className={`px-3 py-1 rounded-[10px] font-medium capitalize transition ${
                  sevFilter === s
                    ? "bg-surface text-ink shadow-sm"
                    : "text-muted hover:text-ink"
                }`}
              >
                {s}
              </button>
            ))}
          </div>
        </div>

        {filteredFindings.length === 0 ? (
          <div className="editorial-card p-6 text-sm text-muted">
            No findings match this filter.
          </div>
        ) : (
          <div className="space-y-3.5">
            {filteredFindings.map((f, i) => (
              <FindingCard key={`${f.id}-${i}`} finding={f} viewMode={viewMode} />
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
