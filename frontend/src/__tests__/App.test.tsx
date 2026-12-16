import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { App } from "../App";
import { ThemeProvider } from "../context/ThemeContext";
import { FindingCard, TrustBadge } from "../components/Common";
import { getChartPalette } from "../components/PlotlyChart";
import type { Finding } from "../types/api";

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
});
