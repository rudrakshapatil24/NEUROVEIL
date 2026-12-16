import { useState } from "react";
import { AlertCircle, Check, Cpu, Database, FileSpreadsheet, Play, ShieldCheck, Sliders, XCircle } from "lucide-react";
import type {
  BuiltinDatasetInfo,
  ByomRunRequest,
  CustomTrainRunRequest,
  DemoModelInfo,
  JobStatus,
  RunConfig,
  ViewMode,
} from "../types/api";
import { PageHeader } from "../components/Common";
import { ByomPanel, CustomDatasetPanel } from "../components/CustomWorkflowPanels";

type SetupMode = "builtin" | "custom" | "byom";

interface CaseSetupPageProps {
  datasets: BuiltinDatasetInfo[];
  models: DemoModelInfo[];
  viewMode: ViewMode;
  demoMode: boolean;
  allowUnsafePickle: boolean;
  activeJob: JobStatus | null;
  error: string | null;
  onRun: (config: RunConfig) => void;
  onRunCustom: (req: CustomTrainRunRequest) => void;
  onRunByom: (req: ByomRunRequest) => void;
  onCancel: () => void;
}

export function CaseSetupPage({
  datasets,
  models,
  viewMode,
  demoMode,
  allowUnsafePickle,
  activeJob,
  error,
  onRun,
  onRunCustom,
  onRunByom,
  onCancel,
}: CaseSetupPageProps) {
  const [mode, setMode] = useState<SetupMode>("builtin");
  const [datasetId, setDatasetId] = useState("breast_cancer");
  const [modelType, setModelType] = useState("random_forest");
  const [threshold, setThreshold] = useState(0.5);
  const [nBootstrap, setNBootstrap] = useState(200);
  const [shapRows, setShapRows] = useState(200);
  const [randomState, setRandomState] = useState(42);

  const selectedDataset = datasets.find((d) => d.dataset_id === datasetId);
  const isRunning =
    activeJob !== null && (activeJob.status === "queued" || activeJob.status === "running");

  const handleSubmit = () => {
    onRun({
      dataset_id: datasetId,
      model_type: modelType,
      decision_threshold: threshold,
      n_bootstrap: nBootstrap,
      shap_max_eval_rows: shapRows,
      random_state: randomState,
    });
  };

  return (
    <div className="space-y-8">
      <PageHeader
        eyebrow="Step 01 · Case Configuration"
        title="Configure a Diagnostic Run"
        subtitle="Run NEUROVEIL on a built-in benchmark, upload a custom binary CSV to train leak-free, or inspect your own trained model (.skops recommended)."
      />

      {/* 3-Mode Workflow Switcher */}
      <div className="inline-flex flex-wrap items-center gap-1.5 p-1.5 rounded-2xl bg-subtle/80 border border-hairline">
        {(
          [
            { id: "builtin", label: "Built-in Benchmark", icon: <Database className="w-3.5 h-3.5" /> },
            { id: "custom", label: "Custom CSV → Train", icon: <FileSpreadsheet className="w-3.5 h-3.5" /> },
            { id: "byom", label: "Bring Your Own Model", icon: <ShieldCheck className="w-3.5 h-3.5" /> },
          ] as const
        ).map((tab) => {
          const active = mode === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => setMode(tab.id)}
              className={`inline-flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-medium transition ${
                active
                  ? "bg-surface text-ink shadow-editorial border border-hairline"
                  : "text-muted hover:text-ink border border-transparent"
              }`}
            >
              {tab.icon}
              {tab.label}
            </button>
          );
        })}
      </div>

      {error && (
        <div className="rounded-xl bg-critical/10 border border-critical/30 p-4 flex items-start gap-3 text-sm text-critical">
          <AlertCircle className="w-5 h-5 shrink-0 mt-0.5" />
          <div>
            <div className="font-semibold">Diagnostic Run Error</div>
            <p className="text-ink/90 mt-0.5">{error}</p>
          </div>
        </div>
      )}

      {isRunning && activeJob && (
        <div className="liquid-glass rounded-2xl p-5 space-y-3">
          <div className="flex items-center justify-between gap-4">
            <div className="flex items-center gap-3">
              <div className="w-8 h-8 rounded-xl p-1 bg-surface/80 dark:bg-white/[0.08] border border-hairline/80 flex items-center justify-center shrink-0">
                <img
                  src="/brand/neuroveil-logo.png"
                  alt="NEUROVEIL"
                  className="w-full h-full object-contain"
                />
              </div>
              <div>
                <div className="text-[11px] font-semibold uppercase tracking-[0.1em] text-accent">
                  NEUROVEIL Diagnostic In Progress · Run {activeJob.run_id}
                </div>
                <div className="text-sm text-ink mt-1">
                  {activeJob.stage || "Running M1–M7 diagnostics & Root-Cause Engine..."}
                </div>
              </div>
            </div>
            <button
              onClick={onCancel}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium bg-surface border border-hairline text-muted hover:border-critical/40 hover:text-critical transition"
            >
              <XCircle className="w-3.5 h-3.5" />
              Stop Polling
            </button>
          </div>
          <div className="w-full h-1.5 rounded-full bg-subtle overflow-hidden">
            <div
              className="h-full bg-accent transition-all duration-300 rounded-full"
              style={{ width: `${Math.max(12, activeJob.progress_pct ?? 35)}%` }}
            />
          </div>
          <p className="text-xs text-muted">
            Large datasets such as Adult Income (48.8k rows) or Taiwan Credit (30k rows) can take
            30–90 seconds on CPU for full bootstrap CIs and TreeSHAP.
          </p>
        </div>
      )}

      {mode === "custom" && (
        <CustomDatasetPanel
          models={models}
          demoMode={demoMode}
          isRunning={isRunning}
          onRunCustom={onRunCustom}
        />
      )}

      {mode === "byom" && (
        <ByomPanel
          demoMode={demoMode}
          allowUnsafePickle={allowUnsafePickle}
          isRunning={isRunning}
          onRunByom={onRunByom}
        />
      )}

      {mode === "builtin" && (
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* Dataset Selection */}
        <section className="lg:col-span-6 space-y-3.5">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-[0.1em] text-muted">
            <Database className="w-4 h-4 text-accent" />
            1. Benchmark Dataset
          </div>
          <div className="space-y-3">
            {datasets.map((ds) => {
              const active = ds.dataset_id === datasetId;
              return (
                <button
                  key={ds.dataset_id}
                  type="button"
                  onClick={() => setDatasetId(ds.dataset_id)}
                  className={`w-full text-left p-5 rounded-2xl border transition ${
                    active
                      ? "bg-surface border-accent shadow-editorial ring-1 ring-accent/20"
                      : "bg-surface/75 border-hairline hover:border-accent/40 hover:bg-surface"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-[15px] tracking-tight text-ink">
                      {ds.display_name}
                    </span>
                    <div className="flex items-center gap-2">
                      {ds.supports_fairness && (
                        <span className="text-[10px] font-medium uppercase tracking-wider px-2 py-0.5 rounded-full bg-positive/10 text-positive border border-positive/25">
                          Fairness Ready
                        </span>
                      )}
                      {active && <Check className="w-4 h-4 text-accent" />}
                    </div>
                  </div>
                  <p className="text-[13px] text-muted mt-1.5 leading-relaxed">{ds.description}</p>
                  {ds.default_sensitive_features.length > 0 && (
                    <div className="text-[11px] text-faint mt-2.5 font-mono">
                      Sensitive attributes: {ds.default_sensitive_features.join(", ")}
                    </div>
                  )}
                </button>
              );
            })}
          </div>
        </section>

        {/* Model Selection & Controls */}
        <section className="lg:col-span-6 space-y-5">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-[0.1em] text-muted">
            <Cpu className="w-4 h-4 text-accent" />
            2. Model Family (Stage 1 Demo Trainer)
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {models.map((m) => {
              const active = m.model_type === modelType;
              return (
                <button
                  key={m.model_type}
                  type="button"
                  onClick={() => setModelType(m.model_type)}
                  className={`text-left p-4 rounded-2xl border transition ${
                    active
                      ? "bg-surface border-accent shadow-editorial ring-1 ring-accent/20"
                      : "bg-surface/75 border-hairline hover:border-accent/40 hover:bg-surface"
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium text-sm text-ink">{m.display_name}</span>
                    <span className="text-[10px] font-mono uppercase px-2 py-0.5 rounded-md bg-subtle text-faint border border-hairline">
                      {m.family}
                    </span>
                  </div>
                  <p className="text-xs text-muted mt-1.5 leading-relaxed">{m.description}</p>
                </button>
              );
            })}
          </div>

          {selectedDataset && selectedDataset.caveats.length > 0 && (
            <div className="editorial-card p-5 space-y-2">
              <div className="text-[11px] font-semibold uppercase tracking-[0.09em] text-warning">
                Documented Dataset Caveats
              </div>
              <ul className="list-disc pl-4 space-y-1.5 text-xs text-muted leading-relaxed">
                {selectedDataset.caveats.map((c, i) => (
                  <li key={i}>{c}</li>
                ))}
              </ul>
            </div>
          )}

          {viewMode === "advanced" && (
            <div className="editorial-card p-5 space-y-4">
              <div className="flex items-center gap-2 text-[11px] font-semibold uppercase tracking-[0.09em] text-accent">
                <Sliders className="w-3.5 h-3.5" />
                Advanced Diagnostic Controls
              </div>
              <div className="grid grid-cols-2 gap-4 text-xs">
                <label className="space-y-1.5">
                  <span className="text-muted">
                    Decision Threshold ({threshold.toFixed(2)})
                  </span>
                  <input
                    type="range"
                    min={0.1}
                    max={0.9}
                    step={0.05}
                    value={threshold}
                    onChange={(e) => setThreshold(Number(e.target.value))}
                    className="w-full accent-accent"
                  />
                </label>
                <label className="space-y-1.5">
                  <span className="text-muted">Random Seed</span>
                  <input
                    type="number"
                    value={randomState}
                    onChange={(e) => setRandomState(Number(e.target.value))}
                    className="w-full px-3 py-1.5 rounded-xl bg-subtle border border-hairline font-mono text-ink"
                  />
                </label>
                <label className="space-y-1.5">
                  <span className="text-muted">Bootstrap Resamples</span>
                  <input
                    type="number"
                    min={50}
                    max={1000}
                    step={50}
                    value={nBootstrap}
                    onChange={(e) => setNBootstrap(Number(e.target.value))}
                    className="w-full px-3 py-1.5 rounded-xl bg-subtle border border-hairline font-mono text-ink"
                  />
                </label>
                <label className="space-y-1.5">
                  <span className="text-muted">SHAP Eval Row Cap</span>
                  <input
                    type="number"
                    min={50}
                    max={500}
                    step={50}
                    value={shapRows}
                    onChange={(e) => setShapRows(Number(e.target.value))}
                    className="w-full px-3 py-1.5 rounded-xl bg-subtle border border-hairline font-mono text-ink"
                  />
                </label>
              </div>
            </div>
          )}

          <button
            type="button"
            disabled={isRunning || datasets.length === 0}
            onClick={handleSubmit}
            className="w-full py-3.5 px-5 rounded-2xl font-medium text-sm bg-ink text-canvas hover:opacity-90 disabled:opacity-45 disabled:cursor-not-allowed transition inline-flex items-center justify-center gap-2 shadow-editorial"
          >
            <Play className="w-4 h-4 fill-current" />
            {isRunning ? "Running NEUROVEIL Diagnostic..." : "Run Full Diagnostic"}
          </button>
        </section>
      </div>
      )}
    </div>
  );
}
