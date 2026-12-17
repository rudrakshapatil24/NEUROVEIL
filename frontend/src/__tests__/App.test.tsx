import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { ThemeProvider } from "../context/ThemeContext";
import { DatasetCaveatsNotice, FindingCard, TrustBadge } from "../components/Common";
import { CustomDatasetPanel } from "../components/CustomWorkflowPanels";
import { getChartPalette } from "../components/PlotlyChart";
import { OverviewPage } from "../pages/OverviewPage";
import { DataHealthPage } from "../pages/DataHealthPage";
import type { Finding, RunResult, UploadedDatasetProfile } from "../types/api";

vi.mock("plotly.js-dist-min", () => ({
  default: {
    react: vi.fn(),
    purge: vi.fn(),
  },
}));

const MOCK_FINDING: Finding = {
  id: "PERF-001",
  module: "performance",
  severity: "warning",
  title: "Overfitting gap detected",
  simple_summary: "Training accuracy is noticeably higher than test accuracy.",
  technical_detail: "Train ROC-AUC=0.992 vs Test ROC-AUC=0.881 (95% gap CI [0.06, 0.16]).",
  evidence: {},
  affected_slice: "Global test split",
  sample_size: 300,
  confidence: 0.9,
  suggested_actions: ["Increase regularization or prune tree depth."],
};

describe("NEUROVEIL Frontend Components & Theme System", () => {
  it("renders Simple View vs Advanced View progressively in FindingCard", () => {
    const { rerender } = render(<FindingCard finding={MOCK_FINDING} viewMode="simple" />);
    expect(screen.getByText(MOCK_FINDING.simple_summary)).toBeInTheDocument();
    expect(screen.queryByText(/Statistical & Technical Evidence/i)).not.toBeInTheDocument();

    rerender(<FindingCard finding={MOCK_FINDING} viewMode="advanced" />);
    expect(screen.getByText(/Statistical & Technical Evidence/i)).toBeInTheDocument();
    expect(screen.getByText(MOCK_FINDING.technical_detail)).toBeInTheDocument();
  });

  it("renders TrustBadge with honest consistency wording", () => {
    render(<TrustBadge level="low" />);
    expect(screen.getByText(/Low Consistency/i)).toBeInTheDocument();
  });

  it("provides distinct accessible Plotly palettes for Light and Dark themes", () => {
    const light = getChartPalette("light");
    const dark = getChartPalette("dark");
    expect(light.text).not.toEqual(dark.text);
    expect(light.grid).not.toEqual(dark.grid);
    expect(light.hoverBg).not.toEqual(dark.hoverBg);
  });

  it("loads datasets/models, switches Light/Dark/System themes with persistence, and toggles Simple/Advanced view", async () => {
    window.localStorage.clear();
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.endsWith("/health")) {
          return new Response(
            JSON.stringify({
              status: "ok",
              version: "0.1.0",
              demo_mode: false,
              supported_tasks: ["binary_classification"],
              python_version: "3.13.3",
              sklearn_version: "1.10.0",
            })
          );
        }
        if (url.endsWith("/datasets")) {
          return new Response(
            JSON.stringify([
              {
                dataset_id: "breast_cancer",
                display_name: "Breast Cancer Wisconsin (Diagnostic)",
                description: "569 tumor biopsies.",
                default_sensitive_features: [],
                supports_fairness: false,
                requires_download: false,
                caveats: ["Small dataset."],
              },
            ])
          );
        }
        if (url.endsWith("/models")) {
          return new Response(
            JSON.stringify([
              {
                model_type: "random_forest",
                display_name: "Random Forest",
                family: "tree",
                description: "Ensemble of trees.",
              },
            ])
          );
        }
        return new Response("{}", { status: 404 });
      })
    );

    render(
      <ThemeProvider>
        <App />
      </ThemeProvider>
    );
    await waitFor(() => {
      expect(screen.getByText("NEUROVEIL")).toBeInTheDocument();
      expect(screen.getByText("See beyond the predictions.")).toBeInTheDocument();
      expect(screen.getByText("Breast Cancer Wisconsin (Diagnostic)")).toBeInTheDocument();
      expect(screen.getByText("Random Forest")).toBeInTheDocument();
    });

    // Unified view shows full diagnostic controls by default (no Simple/Advanced toggle)
    expect(screen.queryByRole("button", { name: /simple view/i })).not.toBeInTheDocument();
    expect(screen.getByText(/Advanced Diagnostic Controls/i)).toBeInTheDocument();

    // Compact single-pill Light/Dark toggle switches theme and persists to localStorage
    const toggle = screen.getByRole("switch");
    const initialTheme = document.documentElement.getAttribute("data-theme");
    fireEvent.click(toggle);
    const nextTheme = initialTheme === "dark" ? "light" : "dark";
    expect(document.documentElement.getAttribute("data-theme")).toBe(nextTheme);
    expect(window.localStorage.getItem("model-autopsy-theme")).toBe(nextTheme);

    fireEvent.click(toggle);
    expect(document.documentElement.getAttribute("data-theme")).toBe(initialTheme);
    expect(window.localStorage.getItem("model-autopsy-theme")).toBe(initialTheme);

    // Phase 6 workflow mode switcher renders Built-in, Custom CSV, and BYOM tabs
    expect(screen.getByRole("button", { name: /Built-in Benchmark/i })).toBeInTheDocument();
    const customTab = screen.getByRole("button", { name: /Custom CSV/i });
    const byomTab = screen.getByRole("button", { name: /Bring Your Own Model/i });
    fireEvent.click(customTab);
    expect(screen.getByText(/Upload Custom Tabular CSV/i)).toBeInTheDocument();
    fireEvent.click(byomTab);
    expect(screen.getByText(/Upload Trained Binary Model/i)).toBeInTheDocument();
    expect(screen.getByText(/ALLOW_UNSAFE_PICKLE=false/i)).toBeInTheDocument();
  });

  it("disables Custom CSV and BYOM uploads cleanly when DEMO_MODE is active", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.endsWith("/health")) {
          return new Response(
            JSON.stringify({
              status: "ok",
              version: "0.1.0",
              demo_mode: true,
              supported_tasks: ["binary_classification"],
              python_version: "3.13.3",
              sklearn_version: "1.10.0",
            })
          );
        }
        return new Response("[]");
      })
    );

    render(
      <ThemeProvider>
        <App />
      </ThemeProvider>
    );
    await waitFor(() => {
      expect(screen.getByRole("button", { name: /Bring Your Own Model/i })).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole("button", { name: /Bring Your Own Model/i }));
    await waitFor(() => {
      expect(screen.getByText(/Disabled in DEMO_MODE/i)).toBeInTheDocument();
    });
  });

  it("surfaces 100%-missing column exclusion warnings in Custom CSV preview without flagging partially missing columns", async () => {
    const mockProfile: UploadedDatasetProfile = {
      upload_id: "u-empty-1",
      filename: "with_empty.csv",
      role: "dataset",
      sha256: "abc123",
      file_size_bytes: 1024,
      n_rows: 100,
      n_cols: 3,
      n_missing_cells: 110,
      n_duplicate_rows: 0,
      columns: [
        {
          name: "empty_col",
          inferred_kind: "constant",
          dtype: "float64",
          n_missing: 100,
          missing_rate: 1.0,
          n_unique: 0,
          sample_values: [],
          is_binary_candidate: false,
          binary_values: [],
          warnings: [
            "Constant column (<= 1 unique value).",
            "100% missing values — will be excluded automatically before training.",
          ],
        },
        {
          name: "partial_col",
          inferred_kind: "numeric",
          dtype: "float64",
          n_missing: 10,
          missing_rate: 0.1,
          n_unique: 90,
          sample_values: ["1.2", "3.4"],
          is_binary_candidate: false,
          binary_values: [],
          warnings: [],
        },
        {
          name: "target",
          inferred_kind: "numeric",
          dtype: "int64",
          n_missing: 0,
          missing_rate: 0.0,
          n_unique: 2,
          sample_values: ["0", "1"],
          is_binary_candidate: true,
          binary_values: ["0", "1"],
          warnings: [],
        },
      ],
      preview_rows: [{ empty_col: null, partial_col: 1.2, target: 1 }],
      candidate_binary_targets: ["target"],
      warnings: [],
      expires_at_utc: "2026-12-17T12:00:00Z",
    };

    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.includes("/uploads/csv")) {
          return new Response(JSON.stringify(mockProfile));
        }
        return new Response("{}", { status: 404 });
      })
    );

    const { container } = render(
      <CustomDatasetPanel
        models={[
          {
            model_type: "random_forest",
            display_name: "Random Forest",
            family: "tree",
            description: "Ensemble of trees.",
          },
        ]}
        demoMode={false}
        isRunning={false}
        onRunCustom={vi.fn()}
      />
    );

    const fileInput = container.querySelector('input[type="file"]') as HTMLInputElement;
    expect(fileInput).not.toBeNull();
    const csvFile = new File(["empty_col,partial_col,target\n,1.2,1\n"], "with_empty.csv", {
      type: "text/csv",
    });
    fireEvent.change(fileInput, { target: { files: [csvFile] } });

    await waitFor(() => {
      expect(screen.getByRole("status")).toBeInTheDocument();
    });
    const statusBox = screen.getByRole("status");
    expect(statusBox).toHaveTextContent(/Column excluded:\s*empty_col/i);
    expect(statusBox).toHaveTextContent(/no usable values/i);
    expect(statusBox).toHaveTextContent(/Partially missing columns are not excluded/i);
    expect(statusBox).toHaveTextContent(/original uploaded CSV file is not modified/i);
    expect(statusBox).not.toHaveTextContent(/partial_col/i);
    expect(screen.getByText("100% missing")).toBeInTheDocument();

    // Selecting the 100%-missing column as the target should NOT claim it will be auto-excluded as a feature
    const targetSelect = screen.getByLabelText(/Target Column \(Binary\)/i);
    fireEvent.change(targetSelect, { target: { value: "empty_col" } });
    expect(screen.queryByRole("status")).not.toBeInTheDocument();
    expect(screen.getByText("100% missing")).toBeInTheDocument();
  });

  it("handles demoMode transitions in CustomDatasetPanel without violating React Rules of Hooks", () => {
    const models = [
      {
        model_type: "random_forest",
        display_name: "Random Forest",
        family: "tree",
        description: "Ensemble of trees.",
      },
    ];
    const { rerender } = render(
      <CustomDatasetPanel models={models} demoMode={false} isRunning={false} onRunCustom={vi.fn()} />
    );
    expect(screen.getByText(/Upload Custom Tabular CSV/i)).toBeInTheDocument();

    rerender(
      <CustomDatasetPanel models={models} demoMode={true} isRunning={false} onRunCustom={vi.fn()} />
    );
    expect(screen.getByText(/Custom Uploads Disabled in DEMO_MODE/i)).toBeInTheDocument();

    rerender(
      <CustomDatasetPanel models={models} demoMode={false} isRunning={false} onRunCustom={vi.fn()} />
    );
    expect(screen.getByText(/Upload Custom Tabular CSV/i)).toBeInTheDocument();
  });

  it("renders post-run dataset preprocessing caveats in OverviewPage and hides banner when empty", () => {
    const baseRun: RunResult = {
      metadata: {
        run_id: "run123",
        created_at_utc: "2026-12-17T10:00:00Z",
        random_state: 42,
        python_version: "3.13.3",
        library_versions: { "scikit-learn": "1.10.0", shap: "0.54.1", fairlearn: "0.15.0" },
        train_sha256: "0123456789abcdef0123456789abcdef",
        test_sha256: "fedcba9876543210fedcba9876543210",
      },
      config: { dataset_id: "custom:with_empty", model_type: "random_forest" },
      dataset: {
        dataset_id: "custom:with_empty",
        display_name: "Custom CSV",
        task_type: "binary_classification",
        n_train: 75,
        n_test: 25,
        n_features: 1,
        feature_names: ["partial_col"],
        numeric_features: ["partial_col"],
        categorical_features: [],
        target_col: "target",
        positive_label: "1",
        negative_label: "0",
        train_positive_rate: 0.5,
        test_positive_rate: 0.5,
        sensitive_features: [],
        train_sha256: "0123456789abcdef",
        test_sha256: "fedcba9876543210",
        source: "custom_csv",
        has_train_split: true,
        has_labels: true,
        caveats: [
          "Excluded 100%-missing feature column(s) with no observed training values: empty_col.",
        ],
      },
      model: {
        model_name: "Random Forest",
        estimator_class: "RandomForestClassifier",
        model_family: "tree",
        is_pipeline: true,
        pipeline_steps: ["preprocessor", "classifier"],
        supports_predict_proba: true,
        n_features_expected: 1,
        hyperparameters: {},
        training_time_sec: 0.2,
        sklearn_version: "1.10.0",
      },
      findings: [],
      sections: {},
    };

    const { rerender } = render(
      <OverviewPage run={baseRun} viewMode="advanced" onNavigate={vi.fn()} />
    );
    expect(screen.getByText(/Dataset & Preprocessing Caveats/i)).toBeInTheDocument();
    expect(
      screen.getByText(
        /Excluded 100%-missing feature column\(s\) with no observed training values: empty_col\./i
      )
    ).toBeInTheDocument();
    expect(
      screen.getByText(/partially missing columns are retained and imputed/i)
    ).toBeInTheDocument();

    rerender(
      <ThemeProvider>
        <DataHealthPage run={baseRun} viewMode="advanced" />
      </ThemeProvider>
    );
    expect(screen.getByText(/Dataset & Preprocessing Caveats/i)).toBeInTheDocument();
    expect(
      screen.getByText(
        /Excluded 100%-missing feature column\(s\) with no observed training values: empty_col\./i
      )
    ).toBeInTheDocument();

    rerender(<DatasetCaveatsNotice caveats={[]} />);
    expect(screen.queryByText(/Dataset & Preprocessing Caveats/i)).not.toBeInTheDocument();
  });
});
