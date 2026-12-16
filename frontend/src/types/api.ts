export type Severity = "info" | "warning" | "critical";
export type TrustLevel = "high" | "medium" | "low";
export type ViewMode = "simple" | "advanced";

export interface BuiltinDatasetInfo {
  dataset_id: string;
  display_name: string;
  description: string;
  default_sensitive_features: string[];
  supports_fairness: boolean;
  requires_download: boolean;
  caveats: string[];
}

export interface DemoModelInfo {
  model_type: string;
  display_name: string;
  family: string;
  description: string;
}

export interface HealthResponse {
  status: string;
  version: string;
  demo_mode: boolean;
  allow_unsafe_pickle?: boolean;
  supported_tasks: string[];
  python_version: string;
  sklearn_version: string;
}

export interface Finding {
  id: string;
  module: string;
  severity: Severity;
  title: string;
  simple_summary: string;
  technical_detail: string;
  evidence: Record<string, unknown>;
  affected_slice: string | null;
  sample_size: number | null;
  confidence: number | null;
  suggested_actions: string[];
}

export interface DatasetMetadata {
  dataset_id: string;
  display_name: string;
  task_type: string;
  n_train: number;
  n_test: number;
  n_features: number;
  feature_names: string[];
  numeric_features: string[];
  categorical_features: string[];
  target_col: string;
  positive_label: string;
  negative_label: string;
  train_positive_rate: number;
  test_positive_rate: number;
  sensitive_features: string[];
  train_sha256: string;
  test_sha256: string;
  source?: "builtin" | "custom_csv" | "byom_eval";
  has_train_split?: boolean;
  has_labels?: boolean;
  caveats: string[];
}

export interface ModelMetadata {
  model_name: string;
  estimator_class: string;
  model_family: string;
  is_pipeline: boolean;
  pipeline_steps: string[];
  supports_predict_proba: boolean;
  n_features_expected: number | null;
  hyperparameters: Record<string, unknown>;
  training_time_sec: number | null;
  sklearn_version: string;
  source?: "demo_trainer" | "byom_skops" | "byom_joblib" | "byom_pickle";
  model_sha256?: string | null;
  saved_sklearn_version?: string | null;
  positive_class_label?: string | null;
  security_warnings?: string[];
}

export interface RunConfig {
  dataset_id: string;
  model_type: string;
  task_type?: string;
  test_size?: number;
  random_state?: number;
  decision_threshold?: number;
  sensitive_features?: string[] | null;
  shap_max_background?: number;
  shap_max_eval_rows?: number;
  lime_num_samples?: number;
  lime_n_seeds?: number;
  n_bootstrap?: number;
  min_subgroup_size?: number;
}

export interface RunMetadata {
  run_id: string;
  created_at_utc: string;
  random_state: number;
  python_version: string;
  library_versions: Record<string, string>;
  train_sha256: string;
  test_sha256: string;
}

export interface RunResult {
  metadata: RunMetadata;
  config: RunConfig;
  dataset: DatasetMetadata;
  model: ModelMetadata;
  findings: Finding[];
  sections: Record<string, any>;
}

export interface JobStatus {
  run_id: string;
  status: "queued" | "running" | "completed" | "failed";
  stage?: string;
  progress_pct?: number;
  error: string | null;
}

export interface BenchJobStatus {
  bench_id: string;
  status: "queued" | "running" | "completed" | "failed";
  stage?: string;
  progress_pct?: number;
  completed_trials?: number;
  total_trials?: number;
  error: string | null;
}

export interface ExplainRowResponse {
  explanation: Record<string, any>;
  findings: Finding[];
}

export interface BenchInjectorInfo {
  fault_id: string;
  display_name: string;
  expected_finding_ids: string[];
  expected_root_cause: string | null;
  description: string;
}

export interface BenchSummary {
  dataset_id: string;
  model_type: string;
  seeds: number[];
  severity: number;
  python_version: string;
  platform_info: string;
  n_clean_controls: number;
  n_fault_trials: number;
  clean_control_fpr: Record<string, number>;
  fault_recall: Record<
    string,
    {
      display_name: string;
      n_trials: number;
      n_injector_validated: number;
      n_detected: number;
      recall: number;
      root_cause_top1_rate: number | null;
      root_cause_top3_rate: number | null;
    }
  >;
  overall_detector_recall: number;
  root_cause_top1_accuracy: number | null;
  root_cause_top3_accuracy: number | null;
  trials: Array<Record<string, unknown>>;
}

export interface ColumnProfile {
  name: string;
  inferred_kind: "numeric" | "categorical" | "boolean" | "constant";
  dtype: string;
  n_missing: number;
  missing_rate: number;
  n_unique: number;
  sample_values: string[];
  is_binary_candidate: boolean;
  binary_values: string[];
  warnings: string[];
}

export interface UploadedDatasetProfile {
  upload_id: string;
  filename: string;
  role: "dataset" | "eval" | "train";
  sha256: string;
  file_size_bytes: number;
  n_rows: number;
  n_cols: number;
  n_missing_cells: number;
  n_duplicate_rows: number;
  columns: ColumnProfile[];
  preview_rows: Array<Record<string, unknown>>;
  candidate_binary_targets: string[];
  warnings: string[];
  expires_at_utc: string;
}

export interface UploadedModelProfile {
  model_upload_id: string;
  filename: string;
  format: "skops" | "joblib" | "pkl";
  sha256: string;
  file_size_bytes: number;
  security_status: "verified_skops_allowlist" | "unsafe_pickle_opt_in";
  trusted_types_checked: string[];
  warnings: string[];
  model_metadata: ModelMetadata;
  expected_features: string[] | null;
  n_features_expected: number | null;
  classes: string[];
  sklearn_version_match: boolean;
  expires_at_utc: string;
}

export interface DiagnosticCapabilityItem {
  module: string;
  name: string;
  status: "available" | "approximate" | "unavailable";
  requires_labels: boolean;
  requires_train_split: boolean;
  reason: string | null;
}

export interface CompatibilityCheckRequest {
  model_upload_id: string;
  eval_upload_id: string;
  train_upload_id?: string | null;
  target_col: string;
  positive_label?: string | null;
  feature_mapping?: Record<string, string>;
  ordered_features?: string[] | null;
  sensitive_features?: string[];
}

export interface CompatibilityCheckResult {
  compatible: boolean;
  errors: string[];
  warnings: string[];
  resolved_feature_order: string[];
  auto_mapped_features: Record<string, string>;
  supports_predict_proba: boolean;
  positive_class_label: string | null;
  has_train_split: boolean;
  has_labels: boolean;
  capabilities: DiagnosticCapabilityItem[];
}

export interface CustomTrainRunRequest {
  upload_id: string;
  target_col: string;
  positive_label?: string | null;
  drop_columns?: string[];
  sensitive_features?: string[];
  model_type: string;
  test_size?: number;
  random_state?: number;
  decision_threshold?: number;
  n_bootstrap?: number;
  shap_max_eval_rows?: number;
}

export interface ByomRunRequest {
  model_upload_id: string;
  eval_upload_id: string;
  train_upload_id?: string | null;
  target_col: string;
  positive_label?: string | null;
  feature_mapping?: Record<string, string>;
  ordered_features?: string[] | null;
  sensitive_features?: string[];
  random_state?: number;
  decision_threshold?: number;
  n_bootstrap?: number;
  shap_max_eval_rows?: number;
}
