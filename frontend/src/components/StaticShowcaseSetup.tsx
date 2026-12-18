import {
  ArrowRight,
  CheckCircle2,
  Download,
  ExternalLink,
  FileCode2,
  FlaskConical,
  Laptop,
  Lock,
  Terminal,
} from "lucide-react";
import { PageHeader, fmtPct } from "./Common";
import {
  RELEASE_V101_URL,
  REPO_URL,
  type ShowcaseSampleEntry,
} from "../showcase/staticShowcase";

interface StaticShowcaseSetupProps {
  samples: ShowcaseSampleEntry[];
  activeSampleId: string | null;
  loadingSampleId: string | null;
  error: string | null;
  onSelectSample: (sampleId: string) => void;
  onNavigate: (tabId: string) => void;
}

export function StaticShowcaseSetup({
  samples,
  activeSampleId,
  loadingSampleId,
  error,
  onSelectSample,
  onNavigate,
}: StaticShowcaseSetupProps) {
  return (
    <div className="space-y-8">
      <PageHeader
        eyebrow="NEUROVEIL v1.0.1 · Public Static Showcase"
        title="ML Model Intelligence & Diagnostics"
        subtitle="Inspect why tabular binary classifiers succeed, fail, drift, or behave inequitably. Explore authentic precomputed NEUROVEIL v1.0.1 diagnostic runs and Autopsy Bench results in your browser, or run the local FastAPI engine for custom CSVs and your own models."
      />

      {/* Concise Diagnostic Workflow Strip */}
      <section
        aria-label="Diagnostic workflow overview"
        className="editorial-card px-4 py-3.5"
      >
        <div className="text-[10px] font-semibold uppercase tracking-[0.12em] text-faint mb-2">
          How NEUROVEIL Works
        </div>
        <ol className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2.5 text-xs">
          {[
            { step: "01", label: "Dataset & Model", desc: "Built-in, custom CSV, or BYOM (.skops)" },
            { step: "02", label: "Data & Model Profile", desc: "Quality, leakage, drift & baselines" },
            { step: "03", label: "M1–M7 Diagnostics", desc: "Metrics, SHAP/PDP/ICE, fairness & calibration" },
            { step: "04", label: "Root-Cause Engine", desc: "Corroborated failure hypotheses (>=2 signals)" },
            { step: "05", label: "Offline Reports", desc: "Self-contained HTML & strict JSON export" },
          ].map((item) => (
            <li
              key={item.step}
              className="rounded-xl bg-subtle border border-hairline px-3 py-2 space-y-0.5"
            >
              <div className="flex items-center gap-1.5">
                <span className="font-mono text-[10px] text-accent font-semibold">{item.step}</span>
                <span className="font-medium text-ink">{item.label}</span>
              </div>
              <p className="text-[11px] text-muted leading-snug">{item.desc}</p>
            </li>
          ))}
        </ol>
      </section>

      {error && (
        <div
          role="alert"
          className="rounded-xl bg-critical/10 border border-critical/30 p-4 text-xs text-critical"
        >
          {error}
        </div>
      )}

      {/* Precomputed Sample Selector */}
      <section className="space-y-3" aria-labelledby="samples-heading">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 id="samples-heading" className="text-sm font-semibold text-ink">
              Precomputed Diagnostic Samples
            </h2>
            <p className="text-xs text-muted mt-0.5">
              Generated directly by NEUROVEIL v1.0.1 using deterministic offline benchmarks (no
              live backend execution).
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate("bench")}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium bg-surface border border-hairline text-ink hover:border-accent/40 transition"
          >
            <FlaskConical className="w-3.5 h-3.5 text-accent" />
            Explore Autopsy Bench Sample
          </button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {samples.map((s) => {
            const isActive = s.sample_id === activeSampleId;
            const isLoading = s.sample_id === loadingSampleId;
            return (
              <div
                key={s.sample_id}
                className={`editorial-card p-5 space-y-4 transition ${
                  isActive ? "border-accent/60 ring-1 ring-accent/20" : ""
                }`}
              >
                <div className="flex items-start justify-between gap-3">
                  <div>
                    <div className="text-[10px] font-semibold uppercase tracking-[0.12em] text-accent">
                      Precomputed · v{s.provenance.neuroveil_version} · Seed{" "}
                      {s.provenance.random_state ?? 42}
                    </div>
                    <h3 className="text-[15px] font-medium text-ink mt-1">{s.display_name}</h3>
                    <div className="text-xs font-mono text-muted mt-0.5">{s.model_name}</div>
                  </div>
                  {isActive && (
                    <span className="px-2 py-0.5 rounded-md text-[10px] font-semibold bg-accent/15 text-accent border border-accent/30">
                      Loaded
                    </span>
                  )}
                </div>

                <p className="text-xs text-muted leading-relaxed">{s.summary}</p>

                <div className="flex flex-wrap items-center gap-3 text-[11px] font-mono text-faint">
                  {typeof s.roc_auc === "number" && (
                    <span>ROC-AUC {fmtPct(s.roc_auc)}</span>
                  )}
                  <span>·</span>
                  <span>{s.n_findings} findings</span>
                  <span>·</span>
                  <span>{s.provenance.precomputed_row_indices?.length ?? 0} precomputed rows</span>
                </div>

                <div className="flex flex-wrap items-center gap-2 pt-1">
                  <button
                    type="button"
                    disabled={Boolean(loadingSampleId)}
                    onClick={() => {
                      if (isActive) {
                        onNavigate("overview");
                      } else {
                        onSelectSample(s.sample_id);
                      }
                    }}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-xs font-medium bg-ink text-canvas hover:opacity-90 disabled:opacity-50 transition"
                  >
                    {isLoading
                      ? "Loading sample..."
                      : isActive
                        ? "Open Diagnostics"
                        : "Load Sample"}
                    <ArrowRight className="w-3.5 h-3.5" />
                  </button>

                  <a
                    href={s.report_html_url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-medium bg-surface border border-hairline text-muted hover:text-ink transition"
                  >
                    <Download className="w-3.5 h-3.5" />
                    HTML Report
                  </a>

                  <a
                    href={s.report_json_url}
                    download={`neuroveil_${s.sample_id}.json`}
                    className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-medium bg-surface border border-hairline text-muted hover:text-ink transition"
                  >
                    <FileCode2 className="w-3.5 h-3.5" />
                    JSON
                  </a>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Browser vs Local Capabilities */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-4" aria-label="Browser versus local capabilities">
        <div className="editorial-card p-5 space-y-3">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-ink">
            <CheckCircle2 className="w-4 h-4 text-positive" />
            <span>Available in This Static Showcase</span>
          </div>
          <ul className="space-y-2 text-xs text-muted leading-relaxed">
            <li>• Full exploration across all 8 diagnostic pages (Overview, Data &amp; Drift, Performance, Global XAI, Row Investigator, Fairness, Reliability, Root Causes).</li>
            <li>• Interactive Plotly charts using genuine v1.0.1 precomputed outputs in Light &amp; Dark themes.</li>
            <li>• Precomputed local SHAP, LIME, and Explanation Trust Indicator views for suggested rows.</li>
            <li>• Genuine Autopsy Bench planted-fault validation metrics and downloadable offline HTML/JSON reports.</li>
          </ul>
        </div>

        <div className="editorial-card p-5 space-y-3">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-ink">
            <Lock className="w-4 h-4 text-accent" />
            <span>Local-Only (Zero Cloud Data Exposure)</span>
          </div>
          <ul className="space-y-2 text-xs text-muted leading-relaxed">
            <li>• Custom CSV dataset upload, profiling, training, and live diagnostic execution.</li>
            <li>• Bring Your Own Model (BYOM) via trusted `.skops` allowlist (unsafe pickle disabled by default).</li>
            <li>• Arbitrary on-demand held-out row explanations and live Autopsy Bench re-execution.</li>
            <li>• Private datasets and uploaded models remain strictly on your local machine — never sent to a remote server.</li>
          </ul>
        </div>
      </section>

      {/* Run Locally Guide */}
      <section className="editorial-card p-6 space-y-4" aria-labelledby="run-locally-heading">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Laptop className="w-4 h-4 text-accent" />
            <div>
              <h2 id="run-locally-heading" className="text-sm font-semibold text-ink">
                Run Complete NEUROVEIL Locally (Windows Quickstart)
              </h2>
              <p className="text-xs text-muted">
                Local-first Python/FastAPI + React stack — no API keys or central cloud backend
                required. Historical releases through commit{" "}
                <code className="font-mono text-ink">f98f502</code> retain MIT permissions;
                eligible original changes afterward are subject to future proprietary terms, and
                third-party components and assets remain subject to their own licenses.
              </p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <a
              href={REPO_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium bg-surface border border-hairline text-ink hover:border-accent/40 transition"
            >
              GitHub Repository
              <ExternalLink className="w-3.5 h-3.5 text-muted" />
            </a>
            <a
              href={RELEASE_V101_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium bg-ink text-canvas hover:opacity-90 transition"
            >
              v1.0.1 Release
              <ExternalLink className="w-3.5 h-3.5" />
            </a>
          </div>
        </div>

        <div className="rounded-xl bg-subtle border border-hairline p-4 font-mono text-xs text-ink overflow-x-auto space-y-1.5">
          <div className="flex items-center gap-1.5 text-[10px] uppercase tracking-wider text-muted mb-2">
            <Terminal className="w-3.5 h-3.5" />
            <span>Windows PowerShell</span>
          </div>
          <pre className="leading-relaxed whitespace-pre">{`git clone https://github.com/rudrakshapatil24/NEUROVEIL.git
cd NEUROVEIL
python -m venv .venv
.\\.venv\\Scripts\\pip.exe install -e .
cd frontend; npm install; cd ..
.\\scripts\\start_autopsy.ps1`}</pre>
        </div>
      </section>
    </div>
  );
}
