import { CheckCircle2, Link2 } from "lucide-react";
import type { RunResult, ViewMode } from "../types/api";
import { DisclaimerBanner, EmptyState, PageHeader, fmtNum } from "../components/Common";

export function RootCausesPage({ run, viewMode }: { run: RunResult; viewMode: ViewMode }) {
  const rce = run.sections.root_causes ?? {};
  const hypotheses: Array<Record<string, any>> = rce.hypotheses ?? [];

  return (
    <div className="space-y-8">
      <PageHeader
        eyebrow="Original Contribution #2 · Cross-Module Root-Cause Engine"
        title="Ranked Candidate Failure Hypotheses"
        subtitle="Synthesizes converging signals across Data Health, Baselines, Performance, Explainability, Fairness, and Reliability into structured evidence chains."
      />

      <DisclaimerBanner
        title="Statistical Association vs. Causation"
        text={
          rce.disclaimer ??
          "Root-cause hypotheses represent evidence-backed statistical associations across diagnostic modules, NOT proof of causation."
        }
      />

      {hypotheses.length === 0 ? (
        <EmptyState
          title="No Candidate Root-Cause Alarms"
          description={`No failure mechanism met the minimum cross-module evidence gate (evidence_score ≥ ${rce.min_evidence_score ?? 0.45} and ≥ ${rce.min_evidence_steps ?? 2} corroborating signals). Clean models are intentionally kept free of false root-cause alarms.`}
        />
      ) : (
        <div className="space-y-5">
          {hypotheses.map((hyp) => (
            <article key={hyp.hypothesis_id} className="editorial-card p-6 space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-2.5 flex-wrap">
                  <span className="px-2.5 py-0.5 rounded-full text-[11px] font-mono font-medium bg-warning/10 text-warning border border-warning/30">
                    Rank #{hyp.rank}
                  </span>
                  <h3 className="text-base font-medium tracking-tight text-ink">{hyp.title}</h3>
                </div>
                <div className="flex items-center gap-2 text-xs font-mono">
                  <span className="px-2.5 py-1 rounded-lg bg-subtle border border-hairline text-accent">
                    Evidence Score: {fmtNum(hyp.evidence_score, 2)}
                  </span>
                  <span className="px-2 py-1 rounded-lg bg-subtle border border-hairline text-faint">
                    {hyp.status}
                  </span>
                </div>
              </div>

              <p className="text-sm text-ink/90 leading-relaxed">{hyp.simple_explanation}</p>

              <div className="space-y-2.5">
                <div className="text-[11px] font-semibold uppercase tracking-[0.09em] text-accent flex items-center gap-1.5">
                  <Link2 className="w-3.5 h-3.5" />
                  Corroborating Cross-Module Evidence Chain ({hyp.evidence_chain.length} signals)
                </div>
                <ol className="space-y-2">
                  {hyp.evidence_chain.map((step: any, idx: number) => (
                    <li
                      key={idx}
                      className="p-3.5 rounded-xl bg-subtle border border-hairline text-xs flex flex-col gap-1"
                    >
                      <div className="flex items-center gap-2">
                        <span className="font-mono text-accent">[{step.module}]</span>
                        {step.finding_id && (
                          <span className="font-mono text-faint">{step.finding_id}</span>
                        )}
                      </div>
                      <span className="text-ink/90 leading-relaxed">{step.summary}</span>
                    </li>
                  ))}
                </ol>
              </div>

              {viewMode === "advanced" && (
                <div className="rounded-xl bg-subtle/80 border border-hairline p-3.5 text-xs font-mono text-muted space-y-1">
                  <div>Affected slice: {hyp.affected_slice ?? "Global"}</div>
                  <div>Sample size: n={hyp.sample_size ?? "n/a"}</div>
                  {hyp.jaccard_overlap !== null && hyp.jaccard_overlap !== undefined && (
                    <div>Jaccard slice-error overlap: {fmtNum(hyp.jaccard_overlap, 4)}</div>
                  )}
                  {hyp.p_value_bh !== null && hyp.p_value_bh !== undefined && (
                    <div>BH-adjusted Fisher p-value: {Number(hyp.p_value_bh).toExponential(2)}</div>
                  )}
                </div>
              )}

              <div className="space-y-1.5 pt-2 border-t border-hairline/70">
                <div className="text-[11px] font-medium uppercase tracking-[0.09em] text-positive">
                  Recommended Verification Experiments
                </div>
                <ul className="space-y-1.5">
                  {(hyp.recommended_verifications ?? []).map((rec: string, i: number) => (
                    <li key={i} className="text-xs text-muted flex items-start gap-2 leading-relaxed">
                      <CheckCircle2 className="w-3.5 h-3.5 text-positive shrink-0 mt-0.5" />
                      <span>{rec}</span>
                    </li>
                  ))}
                </ul>
              </div>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
