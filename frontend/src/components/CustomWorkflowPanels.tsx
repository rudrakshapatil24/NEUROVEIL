import { useMemo, useState } from "react";
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  FileSpreadsheet,
  Lock,
  Play,
  ShieldAlert,
  ShieldCheck,
  Sliders,
  Upload,
} from "lucide-react";
import { api } from "../api/client";
import type {
  ByomRunRequest,
  CompatibilityCheckResult,
  CustomTrainRunRequest,
  DemoModelInfo,
  UploadedDatasetProfile,
  UploadedModelProfile,
} from "../types/api";

interface CustomDatasetPanelProps {
  models: DemoModelInfo[];
  demoMode: boolean;
  isRunning: boolean;
  onRunCustom: (req: CustomTrainRunRequest) => void;
}

export function CustomDatasetPanel({
  models,
  demoMode,
  isRunning,
  onRunCustom,
}: CustomDatasetPanelProps) {
  const [profile, setProfile] = useState<UploadedDatasetProfile | null>(null);
  const [uploading, setUploading] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  const [targetCol, setTargetCol] = useState("");
  const [positiveLabel, setPositiveLabel] = useState("");
  const [dropCols, setDropCols] = useState<string[]>([]);
  const [sensitiveCols, setSensitiveCols] = useState<string[]>([]);
  const [modelType, setModelType] = useState("random_forest");
  const [testSize, setTestSize] = useState(0.25);
  const [randomState, setRandomState] = useState(42);
  const [threshold, setThreshold] = useState(0.5);
  const [nBootstrap, setNBootstrap] = useState(200);
  const [shapRows, setShapRows] = useState(200);

  const { allEmptyCols, allEmptyColNames } = useMemo(() => {
    const cols = profile
      ? profile.columns.filter(
          (c) =>
            c.missing_rate >= 1.0 ||
            c.warnings.some((w) => w.toLowerCase().includes("100% missing"))
        )
      : [];
    return {
      allEmptyCols: cols,
      allEmptyColNames: new Set(cols.map((c) => c.name)),
    };
  }, [profile]);

  if (demoMode) {
    return (
      <div className="editorial-card p-6 flex items-start gap-3 text-sm">
        <Lock className="w-5 h-5 text-warning shrink-0 mt-0.5" />
        <div>
          <div className="font-medium text-ink">Custom Uploads Disabled in DEMO_MODE</div>
          <p className="text-muted mt-1 leading-relaxed">
            Run NEUROVEIL locally with <code className="font-mono text-xs">DEMO_MODE=false</code>{" "}
            to upload custom CSV datasets and train leak-free diagnostic pipelines.
          </p>
        </div>
      </div>
    );
  }

  const handleFileChange = async (file: File | null) => {
    if (!file) return;
    setLocalError(null);
    setUploading(true);
    try {
      const prof = await api.uploadCsv(file, "dataset");
      setProfile(prof);
      const defaultTarget = prof.candidate_binary_targets[0] ?? prof.columns[prof.columns.length - 1]?.name ?? "";
      setTargetCol(defaultTarget);
      const tColObj = prof.columns.find((c) => c.name === defaultTarget);
      setPositiveLabel(tColObj?.binary_values[1] ?? tColObj?.binary_values[0] ?? "");
      setDropCols([]);
      setSensitiveCols([]);
    } catch (err: any) {
      setLocalError(err?.message ?? "Failed to upload and profile CSV.");
    } finally {
      setUploading(false);
    }
  };

  const selectedTargetObj = profile?.columns.find((c) => c.name === targetCol);
  const isTargetBinary = Boolean(selectedTargetObj?.is_binary_candidate);
  const excludedEmptyFeatureCols = allEmptyCols.filter((c) => c.name !== targetCol);

  const toggleItem = (list: string[], val: string, setter: (v: string[]) => void) => {
    setter(list.includes(val) ? list.filter((x) => x !== val) : [...list, val]);
  };

  const handleLaunch = () => {
    if (!profile || !targetCol) return;
    onRunCustom({
      upload_id: profile.upload_id,
      target_col: targetCol,
      positive_label: positiveLabel || null,
      drop_columns: dropCols,
      sensitive_features: sensitiveCols.filter((c) => c !== targetCol && !dropCols.includes(c)),
      model_type: modelType,
      test_size: testSize,
      random_state: randomState,
      decision_threshold: threshold,
      n_bootstrap: nBootstrap,
      shap_max_eval_rows: shapRows,
    });
  };

  return (
    <div className="space-y-6">
      {localError && (
        <div className="rounded-xl bg-critical/10 border border-critical/30 p-4 flex items-start gap-3 text-sm text-critical">
          <AlertCircle className="w-5 h-5 shrink-0 mt-0.5" />
          <div>{localError}</div>
        </div>
      )}

      {/* Step 1: CSV Upload */}
      <div className="editorial-card p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="text-xs font-semibold uppercase tracking-[0.1em] text-accent flex items-center gap-2">
              <FileSpreadsheet className="w-4 h-4" />
              1. Upload Custom Tabular CSV
            </div>
            <p className="text-xs text-muted mt-1">
              Binary classification only (v1). Limits: 25 MB, 100,000 rows, 500 columns. Staged
              temporarily in OS temp storage (30-min TTL).
            </p>
          </div>
          <label className="inline-flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-medium bg-ink text-canvas hover:opacity-90 cursor-pointer transition">
            <Upload className="w-3.5 h-3.5" />
            {uploading ? "Profiling CSV..." : profile ? "Replace CSV" : "Choose CSV File"}
            <input
              type="file"
              accept=".csv,text/csv"
              className="hidden"
              disabled={uploading || isRunning}
              onChange={(e) => handleFileChange(e.target.files?.[0] ?? null)}
            />
          </label>
        </div>

        {profile && (
          <div className="space-y-4 pt-2 border-t border-hairline">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              <div className="p-3 rounded-xl bg-subtle border border-hairline">
                <div className="text-faint uppercase tracking-wider text-[10px]">File</div>
                <div className="font-mono text-ink truncate mt-0.5">{profile.filename}</div>
              </div>
              <div className="p-3 rounded-xl bg-subtle border border-hairline">
                <div className="text-faint uppercase tracking-wider text-[10px]">Shape</div>
                <div className="font-mono text-ink mt-0.5">
                  {profile.n_rows.toLocaleString()} × {profile.n_cols}
                </div>
              </div>
              <div className="p-3 rounded-xl bg-subtle border border-hairline">
                <div className="text-faint uppercase tracking-wider text-[10px]">Missing Cells</div>
                <div className="font-mono text-ink mt-0.5">
                  {profile.n_missing_cells.toLocaleString()}
                </div>
              </div>
              <div className="p-3 rounded-xl bg-subtle border border-hairline">
                <div className="text-faint uppercase tracking-wider text-[10px]">Duplicates</div>
                <div className="font-mono text-ink mt-0.5">
                  {profile.n_duplicate_rows.toLocaleString()}
                </div>
              </div>
            </div>

            {profile.warnings.length > 0 && (
              <div className="rounded-xl bg-warning/10 border border-warning/30 p-3 text-xs text-ink space-y-1">
                {profile.warnings.map((w, i) => (
                  <div key={i} className="flex items-start gap-2">
                    <AlertTriangle className="w-3.5 h-3.5 text-warning shrink-0 mt-0.5" />
                    <span>{w}</span>
                  </div>
                ))}
              </div>
            )}

            {excludedEmptyFeatureCols.length > 0 && (
              <div
                role="status"
                className="rounded-xl bg-warning/10 border border-warning/30 p-3 text-xs text-ink space-y-1.5"
              >
                {excludedEmptyFeatureCols.map((c) => (
                  <div key={c.name} className="flex items-start gap-2">
                    <AlertTriangle className="w-3.5 h-3.5 text-warning shrink-0 mt-0.5" />
                    <span>
                      Column excluded: <code className="font-mono font-medium">{c.name}</code> —
                      this feature contains no usable values (100% missing) and will be
                      automatically excluded during preprocessing before analysis.
                    </span>
                  </div>
                ))}
                <div className="pl-5 text-[11px] text-muted leading-relaxed">
                  Partially missing columns are not excluded by this rule and are imputed
                  automatically. Your original uploaded CSV file is not modified.
                </div>
              </div>
            )}

            {/* 5-row Preview */}
            <div className="overflow-x-auto rounded-xl border border-hairline">
              <table className="w-full text-xs">
                <thead className="bg-subtle text-muted text-[11px]">
                  <tr>
                    {profile.columns.slice(0, 10).map((c) => {
                      const isAllEmpty = allEmptyColNames.has(c.name);
                      return (
                        <th key={c.name} className="px-3 py-2 text-left font-medium whitespace-nowrap">
                          {c.name}
                          <span className="ml-1.5 text-[10px] text-faint font-mono">{c.inferred_kind}</span>
                          {isAllEmpty && (
                            <span
                              title={c.warnings.join(" ") || undefined}
                              className="ml-1.5 px-1.5 py-0.5 rounded bg-warning/15 text-warning border border-warning/30 text-[10px] font-medium"
                            >
                              100% missing
                            </span>
                          )}
                        </th>
                      );
                    })}
                  </tr>
                </thead>
                <tbody className="divide-y divide-hairline">
                  {profile.preview_rows.map((row, idx) => (
                    <tr key={idx} className="bg-surface/60">
                      {profile.columns.slice(0, 10).map((c) => (
                        <td key={c.name} className="px-3 py-1.5 font-mono text-ink/90 whitespace-nowrap">
                          {row[c.name] === null || row[c.name] === undefined ? (
                            <span className="text-faint italic">null</span>
                          ) : (
                            String(row[c.name])
                          )}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>

      {/* Step 2 & 3: Target, Columns & Classifier */}
      {profile && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <div className="lg:col-span-6 editorial-card p-6 space-y-4">
            <div className="text-xs font-semibold uppercase tracking-[0.1em] text-accent">
              2. Target & Column Selection
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
              <label className="space-y-1.5">
                <span className="text-muted">Target Column (Binary)</span>
                <select
                  value={targetCol}
                  onChange={(e) => {
                    const next = e.target.value;
                    setTargetCol(next);
                    const colObj = profile.columns.find((c) => c.name === next);
                    setPositiveLabel(colObj?.binary_values[1] ?? colObj?.binary_values[0] ?? "");
                  }}
                  className="w-full px-3 py-2 rounded-xl bg-subtle border border-hairline text-ink"
                >
                  {profile.columns.map((c) => (
                    <option key={c.name} value={c.name}>
                      {c.name} {c.is_binary_candidate ? "(Binary ✓)" : `(${c.n_unique} unique)`}
                    </option>
                  ))}
                </select>
              </label>

              <label className="space-y-1.5">
                <span className="text-muted">Positive Class Label</span>
                <select
                  value={positiveLabel}
                  disabled={!isTargetBinary}
                  onChange={(e) => setPositiveLabel(e.target.value)}
                  className="w-full px-3 py-2 rounded-xl bg-subtle border border-hairline text-ink disabled:opacity-50"
                >
                  {(selectedTargetObj?.binary_values ?? []).map((val) => (
                    <option key={val} value={val}>
                      {val}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            {!isTargetBinary && (
              <div className="rounded-xl bg-critical/10 border border-critical/30 p-3 text-xs text-critical">
                Selected column <span className="font-mono">{targetCol}</span> has{" "}
                {selectedTargetObj?.n_unique ?? 0} unique values. NEUROVEIL v1 strictly supports
                binary classification (2 classes).
              </div>
            )}

            <div className="space-y-2">
              <div className="text-xs text-muted">Optional: Drop Columns (e.g., IDs)</div>
              <div className="flex flex-wrap gap-1.5">
                {profile.columns
                  .filter((c) => c.name !== targetCol)
                  .slice(0, 24)
                  .map((c) => {
                    const dropped = dropCols.includes(c.name);
                    return (
                      <button
                        key={c.name}
                        type="button"
                        onClick={() => toggleItem(dropCols, c.name, setDropCols)}
                        className={`px-2.5 py-1 rounded-lg text-[11px] font-mono border transition ${
                          dropped
                            ? "bg-critical/15 border-critical/40 text-critical line-through"
                            : "bg-subtle border-hairline text-muted hover:text-ink"
                        }`}
                      >
                        {c.name}
                      </button>
                    );
                  })}
              </div>
            </div>

            <div className="space-y-2">
              <div className="text-xs text-muted">Optional: Sensitive Attributes (for M6 Fairness)</div>
              <div className="flex flex-wrap gap-1.5">
                {profile.columns
                  .filter((c) => c.name !== targetCol && !dropCols.includes(c.name))
                  .slice(0, 24)
                  .map((c) => {
                    const active = sensitiveCols.includes(c.name);
                    return (
                      <button
                        key={c.name}
                        type="button"
                        onClick={() => toggleItem(sensitiveCols, c.name, setSensitiveCols)}
                        className={`px-2.5 py-1 rounded-lg text-[11px] font-mono border transition ${
                          active
                            ? "bg-accent/15 border-accent text-accent"
                            : "bg-subtle border-hairline text-muted hover:text-ink"
                        }`}
                      >
                        {c.name}
                      </button>
                    );
                  })}
              </div>
            </div>
          </div>

          <div className="lg:col-span-6 space-y-4">
            <div className="editorial-card p-6 space-y-4">
              <div className="text-xs font-semibold uppercase tracking-[0.1em] text-accent flex items-center gap-2">
                <Cpu className="w-4 h-4" />
                3. Leak-Free Classifier & Split Settings
              </div>
              <div className="grid grid-cols-2 gap-2.5">
                {models.map((m) => {
                  const active = m.model_type === modelType;
                  return (
                    <button
                      key={m.model_type}
                      type="button"
                      onClick={() => setModelType(m.model_type)}
                      className={`text-left p-3 rounded-xl border transition ${
                        active
                          ? "bg-surface border-accent ring-1 ring-accent/20"
                          : "bg-subtle/60 border-hairline hover:border-accent/40"
                      }`}
                    >
                      <div className="text-xs font-medium text-ink">{m.display_name}</div>
                      <div className="text-[10px] font-mono text-faint uppercase mt-0.5">{m.family}</div>
                    </button>
                  );
                })}
              </div>

              <div className="grid grid-cols-2 gap-3 text-xs pt-2">
                <label className="space-y-1">
                  <span className="text-muted">Test Split ({Math.round(testSize * 100)}%)</span>
                  <input
                    type="range"
                    min={0.1}
                    max={0.4}
                    step={0.05}
                    value={testSize}
                    onChange={(e) => setTestSize(Number(e.target.value))}
                    className="w-full accent-accent"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-muted">Random Seed</span>
                  <input
                    type="number"
                    value={randomState}
                    onChange={(e) => setRandomState(Number(e.target.value))}
                    className="w-full px-3 py-1.5 rounded-xl bg-subtle border border-hairline font-mono text-ink"
                  />
                </label>
                <label className="space-y-1">
                  <span className="text-muted">Threshold ({threshold.toFixed(2)})</span>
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
                <label className="space-y-1">
                  <span className="text-muted">Bootstrap / SHAP Cap</span>
                  <div className="flex gap-2">
                    <input
                      type="number"
                      min={50}
                      max={1000}
                      step={50}
                      value={nBootstrap}
                      onChange={(e) => setNBootstrap(Number(e.target.value))}
                      className="w-1/2 px-2 py-1.5 rounded-xl bg-subtle border border-hairline font-mono text-ink"
                    />
                    <input
                      type="number"
                      min={50}
                      max={500}
                      step={50}
                      value={shapRows}
                      onChange={(e) => setShapRows(Number(e.target.value))}
                      className="w-1/2 px-2 py-1.5 rounded-xl bg-subtle border border-hairline font-mono text-ink"
                    />
                  </div>
                </label>
              </div>
            </div>

            <button
              type="button"
              disabled={isRunning || !isTargetBinary}
              onClick={handleLaunch}
              className="w-full py-3.5 px-5 rounded-2xl font-medium text-sm bg-ink text-canvas hover:opacity-90 disabled:opacity-45 disabled:cursor-not-allowed transition inline-flex items-center justify-center gap-2 shadow-editorial"
            >
              <Play className="w-4 h-4 fill-current" />
              {isRunning ? "Training & Running NEUROVEIL..." : "Train Leak-Free Pipeline & Run Diagnostics"}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}

interface ByomPanelProps {
  demoMode: boolean;
  allowUnsafePickle: boolean;
  isRunning: boolean;
  onRunByom: (req: ByomRunRequest) => void;
}

export function ByomPanel({ demoMode, allowUnsafePickle, isRunning, onRunByom }: ByomPanelProps) {
  const [pendingModelFile, setPendingModelFile] = useState<File | null>(null);
  const [unsafeAck, setUnsafeAck] = useState(false);
  const [modelProfile, setModelProfile] = useState<UploadedModelProfile | null>(null);
  const [evalProfile, setEvalProfile] = useState<UploadedDatasetProfile | null>(null);
  const [trainProfile, setTrainProfile] = useState<UploadedDatasetProfile | null>(null);
  const [compat, setCompat] = useState<CompatibilityCheckResult | null>(null);

  const [targetCol, setTargetCol] = useState("");
  const [positiveLabel, setPositiveLabel] = useState("");
  const [featureMapping, setFeatureMapping] = useState<Record<string, string>>({});
  const [sensitiveCols, setSensitiveCols] = useState<string[]>([]);
  const [threshold, setThreshold] = useState(0.5);
  const [randomState, setRandomState] = useState(42);
  const [busyMsg, setBusyMsg] = useState<string | null>(null);
  const [localError, setLocalError] = useState<string | null>(null);

  if (demoMode) {
    return (
      <div className="editorial-card p-6 flex items-start gap-3 text-sm">
        <Lock className="w-5 h-5 text-warning shrink-0 mt-0.5" />
        <div>
          <div className="font-medium text-ink">Bring-Your-Own-Model Disabled in DEMO_MODE</div>
          <p className="text-muted mt-1 leading-relaxed">
            Run NEUROVEIL locally with <code className="font-mono text-xs">DEMO_MODE=false</code>{" "}
            to upload trained <code className="font-mono text-xs">.skops</code> models and evaluation CSVs.
          </p>
        </div>
      </div>
    );
  }

  const isPendingPickle =
    pendingModelFile !== null &&
    (pendingModelFile.name.toLowerCase().endsWith(".joblib") ||
      pendingModelFile.name.toLowerCase().endsWith(".pkl"));

  const handleModelFilePick = async (file: File | null) => {
    if (!file) return;
    setLocalError(null);
    setCompat(null);
    const lower = file.name.toLowerCase();
    if (lower.endsWith(".joblib") || lower.endsWith(".pkl")) {
      // Do NOT upload or deserialize until user explicitly checks the security warning box
      setPendingModelFile(file);
      setUnsafeAck(false);
      setModelProfile(null);
      return;
    }
    setPendingModelFile(null);
    setBusyMsg("Scanning .skops archive against strict allowlist...");
    try {
      const prof = await api.uploadModel(file, false);
      setModelProfile(prof);
      if (prof.classes.length === 2) {
        setPositiveLabel(prof.classes.includes("1") ? "1" : prof.classes[1]);
      }
    } catch (err: any) {
      setLocalError(err?.message ?? "Model upload failed.");
    } finally {
      setBusyMsg(null);
    }
  };

  const handleConfirmUnsafePickle = async () => {
    if (!pendingModelFile || !unsafeAck) return;
    setLocalError(null);
    setBusyMsg("Running subprocess pre-check & loading local pickle/joblib...");
    try {
      const prof = await api.uploadModel(pendingModelFile, true);
      setModelProfile(prof);
      setPendingModelFile(null);
      if (prof.classes.length === 2) {
        setPositiveLabel(prof.classes.includes("1") ? "1" : prof.classes[1]);
      }
    } catch (err: any) {
      setLocalError(err?.message ?? "Model upload failed.");
    } finally {
      setBusyMsg(null);
    }
  };

  const handleCsvUpload = async (file: File | null, role: "eval" | "train") => {
    if (!file) return;
    setLocalError(null);
    setCompat(null);
    setBusyMsg(`Profiling ${role === "eval" ? "evaluation" : "reference training"} CSV...`);
    try {
      const prof = await api.uploadCsv(file, role);
      if (role === "eval") {
        setEvalProfile(prof);
        const defTarget = prof.candidate_binary_targets[0] ?? prof.columns[prof.columns.length - 1]?.name ?? "";
        setTargetCol(defTarget);
        const colObj = prof.columns.find((c) => c.name === defTarget);
        if (colObj?.binary_values.length === 2) {
          setPositiveLabel(colObj.binary_values[1]);
        }
        // Auto-populate exact feature matches
        if (modelProfile?.expected_features) {
          const map: Record<string, string> = {};
          const colNames = new Set(prof.columns.map((c) => c.name));
          for (const ef of modelProfile.expected_features) {
            if (colNames.has(ef)) map[ef] = ef;
          }
          setFeatureMapping(map);
        }
      } else {
        setTrainProfile(prof);
      }
    } catch (err: any) {
      setLocalError(err?.message ?? "CSV upload failed.");
    } finally {
      setBusyMsg(null);
    }
  };

  const handleValidate = async () => {
    if (!modelProfile || !evalProfile || !targetCol) return;
    setLocalError(null);
    setBusyMsg("Validating schema & running 5-row dry-run probe...");
    try {
      const res = await api.validateCompatibility({
        model_upload_id: modelProfile.model_upload_id,
        eval_upload_id: evalProfile.upload_id,
        train_upload_id: trainProfile?.upload_id ?? null,
        target_col: targetCol,
        positive_label: positiveLabel || null,
        feature_mapping: featureMapping,
        sensitive_features: sensitiveCols,
      });
      setCompat(res);
    } catch (err: any) {
      setLocalError(err?.message ?? "Compatibility check failed.");
    } finally {
      setBusyMsg(null);
    }
  };

  const handleLaunchByom = () => {
    if (!modelProfile || !evalProfile || !targetCol || !compat?.compatible) return;
    onRunByom({
      model_upload_id: modelProfile.model_upload_id,
      eval_upload_id: evalProfile.upload_id,
      train_upload_id: trainProfile?.upload_id ?? null,
      target_col: targetCol,
      positive_label: positiveLabel || null,
      feature_mapping: featureMapping,
      sensitive_features: sensitiveCols,
      decision_threshold: threshold,
      random_state: randomState,
    });
  };

  return (
    <div className="space-y-6">
      {localError && (
        <div className="rounded-xl bg-critical/10 border border-critical/30 p-4 flex items-start gap-3 text-sm text-critical">
          <AlertCircle className="w-5 h-5 shrink-0 mt-0.5" />
          <div>{localError}</div>
        </div>
      )}

      {busyMsg && (
        <div className="rounded-xl bg-accent/10 border border-accent/30 p-3 text-xs text-accent font-medium">
          {busyMsg}
        </div>
      )}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Step 1: Model Upload */}
        <div className="lg:col-span-6 editorial-card p-6 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div>
              <div className="text-xs font-semibold uppercase tracking-[0.1em] text-accent flex items-center gap-2">
                <ShieldCheck className="w-4 h-4" />
                1. Upload Trained Binary Model
              </div>
              <p className="text-xs text-muted mt-1">
                {allowUnsafePickle ? (
                  <>
                    Prefer <span className="font-mono text-positive font-medium">.skops</span>{" "}
                    (verified against a strict type allowlist). Local{" "}
                    <span className="font-mono">.joblib/.pkl</span> opt-in enabled by server. Max 50 MB.
                  </>
                ) : (
                  <>
                    Supported format:{" "}
                    <span className="font-mono text-positive font-medium">.skops</span> (verified
                    against a strict type allowlist). Unsafe{" "}
                    <span className="font-mono">.joblib/.pkl</span> loading is disabled by server
                    policy (<span className="font-mono">ALLOW_UNSAFE_PICKLE=false</span>). Max 50 MB.
                  </>
                )}
              </p>
            </div>
            <label className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl text-xs font-medium bg-ink text-canvas hover:opacity-90 cursor-pointer transition shrink-0">
              <Upload className="w-3.5 h-3.5" />
              Select Model
              <input
                type="file"
                accept={allowUnsafePickle ? ".skops,.joblib,.pkl" : ".skops"}
                className="hidden"
                disabled={Boolean(busyMsg) || isRunning}
                onChange={(e) => handleModelFilePick(e.target.files?.[0] ?? null)}
              />
            </label>
          </div>

          {isPendingPickle && pendingModelFile && !allowUnsafePickle && (
            <div className="rounded-xl bg-critical/10 border border-critical/40 p-4 space-y-2 text-xs">
              <div className="flex items-start gap-2 text-critical font-semibold">
                <Lock className="w-4 h-4 shrink-0 mt-0.5" />
                <span>Blocked by Server Policy ({pendingModelFile.name})</span>
              </div>
              <p className="text-ink/90 leading-relaxed">
                <strong>.joblib</strong> and <strong>.pkl</strong> files are disabled by server
                policy (<code className="font-mono">ALLOW_UNSAFE_PICKLE=false</code>) because
                Python pickle deserialization can execute arbitrary code. Please export your model
                to <code className="font-mono">.skops</code> (recommended).
              </p>
            </div>
          )}

          {isPendingPickle && pendingModelFile && allowUnsafePickle && (
            <div className="rounded-xl bg-critical/10 border border-critical/40 p-4 space-y-3 text-xs">
              <div className="flex items-start gap-2 text-critical font-semibold">
                <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5" />
                <span>High-Risk Format Detected ({pendingModelFile.name})</span>
              </div>
              <p className="text-ink/90 leading-relaxed">
                <strong>.joblib</strong> and <strong>.pkl</strong> files use Python pickle and can
                execute arbitrary code when loaded. Standard Windows Python execution is{" "}
                <strong>not</strong> an OS-level security sandbox. Prefer exporting your model to{" "}
                <code className="font-mono">.skops</code>. Only continue for trusted local files you
                created yourself.
              </p>
              <label className="flex items-start gap-2 cursor-pointer text-ink">
                <input
                  type="checkbox"
                  checked={unsafeAck}
                  onChange={(e) => setUnsafeAck(e.target.checked)}
                  className="mt-0.5 accent-critical"
                />
                <span>
                  I understand .joblib/.pkl deserialization can execute arbitrary code, is not
                  sandboxed, and I trust the local source of this file.
                </span>
              </label>
              <button
                type="button"
                disabled={!unsafeAck || Boolean(busyMsg)}
                onClick={handleConfirmUnsafePickle}
                className="px-3.5 py-2 rounded-xl text-xs font-medium bg-critical text-white disabled:opacity-40 transition"
              >
                Acknowledge Risk &amp; Inspect Local Model
              </button>
            </div>
          )}

          {modelProfile && (
            <div className="space-y-3 pt-2 border-t border-hairline text-xs">
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-ink font-medium">{modelProfile.filename}</span>
                <span
                  className={`px-2 py-0.5 rounded-full text-[10px] font-medium uppercase ${
                    modelProfile.security_status === "verified_skops_allowlist"
                      ? "bg-positive/15 text-positive border border-positive/30"
                      : "bg-warning/15 text-warning border border-warning/30"
                  }`}
                >
                  {modelProfile.security_status === "verified_skops_allowlist"
                    ? "Verified .skops"
                    : "Unsafe Pickle Opt-In"}
                </span>
              </div>
              <div className="grid grid-cols-2 gap-2 text-[11px] text-muted">
                <div>Estimator: <span className="font-mono text-ink">{modelProfile.model_metadata.estimator_class}</span></div>
                <div>Classes: <span className="font-mono text-ink">{modelProfile.classes.join(", ")}</span></div>
                <div>Expected Features: <span className="font-mono text-ink">{modelProfile.n_features_expected ?? "unknown"}</span></div>
                <div>predict_proba: <span className="font-mono text-ink">{modelProfile.model_metadata.supports_predict_proba ? "Yes" : "No"}</span></div>
              </div>
              {modelProfile.warnings.length > 0 && (
                <div className="rounded-lg bg-warning/10 border border-warning/30 p-2.5 text-[11px] text-ink space-y-1">
                  {modelProfile.warnings.map((w, i) => (
                    <div key={i}>• {w}</div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>

        {/* Step 2: Evaluation CSV (+ Optional Training CSV) */}
        <div className="lg:col-span-6 editorial-card p-6 space-y-4">
          <div className="text-xs font-semibold uppercase tracking-[0.1em] text-accent flex items-center gap-2">
            <FileSpreadsheet className="w-4 h-4" />
            2. Upload Evaluation CSV (+ Optional Reference Train CSV)
          </div>

          <div className="space-y-3">
            <div className="flex items-center justify-between p-3.5 rounded-xl bg-subtle border border-hairline">
              <div className="text-xs">
                <div className="font-medium text-ink">Labelled Evaluation CSV (Required)</div>
                <div className="text-[11px] text-muted">
                  {evalProfile
                    ? `${evalProfile.filename} (${evalProfile.n_rows.toLocaleString()} rows × ${evalProfile.n_cols} cols)`
                    : "Used to measure performance, fairness, calibration, and explanations."}
                </div>
              </div>
              <label className="px-3 py-1.5 rounded-lg text-xs font-medium bg-surface border border-hairline hover:border-accent cursor-pointer transition">
                {evalProfile ? "Replace" : "Upload CSV"}
                <input
                  type="file"
                  accept=".csv,text/csv"
                  className="hidden"
                  disabled={Boolean(busyMsg) || isRunning}
                  onChange={(e) => handleCsvUpload(e.target.files?.[0] ?? null, "eval")}
                />
              </label>
            </div>

            <div className="flex items-center justify-between p-3.5 rounded-xl bg-subtle/60 border border-hairline">
              <div className="text-xs">
                <div className="font-medium text-ink">Reference Training CSV (Optional)</div>
                <div className="text-[11px] text-muted">
                  {trainProfile
                    ? `${trainProfile.filename} (${trainProfile.n_rows.toLocaleString()} rows)`
                    : "Optional — unlocks drift, train↔test overlap, baselines, overfitting gap & training OOD."}
                </div>
              </div>
              <label className="px-3 py-1.5 rounded-lg text-xs font-medium bg-surface border border-hairline hover:border-accent cursor-pointer transition">
                {trainProfile ? "Replace" : "Add Optional"}
                <input
                  type="file"
                  accept=".csv,text/csv"
                  className="hidden"
                  disabled={Boolean(busyMsg) || isRunning}
                  onChange={(e) => handleCsvUpload(e.target.files?.[0] ?? null, "train")}
                />
              </label>
            </div>
          </div>

          {evalProfile && (
            <div className="grid grid-cols-2 gap-3 text-xs pt-2">
              <label className="space-y-1">
                <span className="text-muted">Target Column</span>
                <select
                  value={targetCol}
                  onChange={(e) => {
                    setTargetCol(e.target.value);
                    setCompat(null);
                  }}
                  className="w-full px-3 py-2 rounded-xl bg-subtle border border-hairline text-ink"
                >
                  {evalProfile.columns.map((c) => (
                    <option key={c.name} value={c.name}>
                      {c.name} {c.is_binary_candidate ? "(Binary ✓)" : `(${c.n_unique} unique)`}
                    </option>
                  ))}
                </select>
              </label>
              <label className="space-y-1">
                <span className="text-muted">Positive Class Label</span>
                <input
                  type="text"
                  value={positiveLabel}
                  onChange={(e) => {
                    setPositiveLabel(e.target.value);
                    setCompat(null);
                  }}
                  placeholder="e.g. 1 or yes"
                  className="w-full px-3 py-2 rounded-xl bg-subtle border border-hairline font-mono text-ink"
                />
              </label>
            </div>
          )}
        </div>
      </div>

      {/* Step 3: Feature Mapping, Compatibility Check & Capability Matrix */}
      {modelProfile && evalProfile && (
        <div className="editorial-card p-6 space-y-5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="text-xs font-semibold uppercase tracking-[0.1em] text-accent flex items-center gap-2">
              <Sliders className="w-4 h-4" />
              3. Feature Mapping &amp; Pre-Flight Compatibility Check
            </div>
            <button
              type="button"
              disabled={Boolean(busyMsg) || !targetCol}
              onClick={handleValidate}
              className="px-4 py-2 rounded-xl text-xs font-medium bg-accent text-white hover:opacity-90 disabled:opacity-40 transition"
            >
              Validate Compatibility &amp; Dry-Run
            </button>
          </div>

          {modelProfile.expected_features && modelProfile.expected_features.length > 0 && (
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 text-xs">
              {modelProfile.expected_features.slice(0, 18).map((ef) => (
                <label key={ef} className="space-y-1">
                  <span className="font-mono text-[11px] text-muted">Model feature: {ef}</span>
                  <select
                    value={featureMapping[ef] ?? ""}
                    onChange={(e) => {
                      setFeatureMapping((prev) => ({ ...prev, [ef]: e.target.value }));
                      setCompat(null);
                    }}
                    className="w-full px-2.5 py-1.5 rounded-lg bg-subtle border border-hairline text-ink font-mono text-[11px]"
                  >
                    <option value="">— Select CSV column —</option>
                    {evalProfile.columns
                      .filter((c) => c.name !== targetCol)
                      .map((c) => (
                        <option key={c.name} value={c.name}>
                          {c.name}
                        </option>
                      ))}
                  </select>
                </label>
              ))}
            </div>
          )}

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            <label className="space-y-1">
              <span className="text-muted">Threshold ({threshold.toFixed(2)})</span>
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
            <label className="space-y-1">
              <span className="text-muted">Random Seed</span>
              <input
                type="number"
                value={randomState}
                onChange={(e) => setRandomState(Number(e.target.value))}
                className="w-full px-3 py-1.5 rounded-xl bg-subtle border border-hairline font-mono text-ink"
              />
            </label>
            <div className="col-span-2 space-y-1">
              <span className="text-muted">Sensitive Attributes (Optional)</span>
              <div className="flex flex-wrap gap-1.5">
                {(modelProfile.expected_features ?? evalProfile.columns.map((c) => c.name))
                  .filter((c) => c !== targetCol)
                  .slice(0, 10)
                  .map((col) => {
                    const active = sensitiveCols.includes(col);
                    return (
                      <button
                        key={col}
                        type="button"
                        onClick={() =>
                          setSensitiveCols((prev) =>
                            prev.includes(col) ? prev.filter((x) => x !== col) : [...prev, col]
                          )
                        }
                        className={`px-2 py-0.5 rounded-md text-[11px] font-mono border ${
                          active
                            ? "bg-accent/15 border-accent text-accent"
                            : "bg-subtle border-hairline text-muted"
                        }`}
                      >
                        {col}
                      </button>
                    );
                  })}
              </div>
            </div>
          </div>

          {compat && (
            <div className="space-y-4 pt-3 border-t border-hairline">
              <div
                className={`rounded-xl p-3.5 text-xs flex items-start gap-2.5 border ${
                  compat.compatible
                    ? "bg-positive/10 border-positive/30 text-positive"
                    : "bg-critical/10 border-critical/30 text-critical"
                }`}
              >
                {compat.compatible ? (
                  <CheckCircle2 className="w-4 h-4 shrink-0 mt-0.5" />
                ) : (
                  <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
                )}
                <div className="space-y-1 text-ink">
                  <div className="font-semibold">
                    {compat.compatible
                      ? "Compatibility & 5-Row Dry-Run Passed"
                      : "Compatibility Issues Detected"}
                  </div>
                  {compat.errors.map((e, i) => (
                    <div key={i} className="text-critical">• {e}</div>
                  ))}
                  {compat.warnings.map((w, i) => (
                    <div key={i} className="text-muted">• {w}</div>
                  ))}
                </div>
              </div>

              {/* Honest Diagnostic Capability Matrix */}
              <div className="space-y-2">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-muted">
                  Diagnostic Capability Matrix ({compat.has_train_split ? "Train + Eval" : "Evaluation-Only BYOM"})
                </div>
                <div className="grid grid-cols-1 md:grid-cols-2 gap-2 text-xs">
                  {compat.capabilities.map((cap, idx) => (
                    <div
                      key={idx}
                      className="p-2.5 rounded-xl bg-subtle/60 border border-hairline flex items-start justify-between gap-2"
                    >
                      <div>
                        <div className="font-medium text-ink">
                          <span className="font-mono text-[10px] text-faint mr-1.5">{cap.module}</span>
                          {cap.name}
                        </div>
                        {cap.reason && <div className="text-[11px] text-muted mt-0.5">{cap.reason}</div>}
                      </div>
                      <span
                        className={`shrink-0 px-2 py-0.5 rounded-full text-[10px] font-medium uppercase ${
                          cap.status === "available"
                            ? "bg-positive/15 text-positive"
                            : cap.status === "approximate"
                              ? "bg-warning/15 text-warning"
                              : "bg-subtle text-faint border border-hairline"
                        }`}
                      >
                        {cap.status === "approximate" ? "Eval Approx" : cap.status}
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              <button
                type="button"
                disabled={isRunning || !compat.compatible}
                onClick={handleLaunchByom}
                className="w-full py-3.5 px-5 rounded-2xl font-medium text-sm bg-ink text-canvas hover:opacity-90 disabled:opacity-45 disabled:cursor-not-allowed transition inline-flex items-center justify-center gap-2 shadow-editorial"
              >
                <Play className="w-4 h-4 fill-current" />
                {isRunning ? "Running NEUROVEIL BYOM Diagnostics..." : "Run Diagnostics on Uploaded Model"}
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
