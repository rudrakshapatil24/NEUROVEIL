import { Suspense, lazy, memo, useMemo } from "react";
import type Plotly from "plotly.js-dist-min";
import { useTheme, type ResolvedTheme } from "../context/ThemeContext";

const LazyPlotlyChartInner = lazy(() => import("./PlotlyChartInner"));

export interface ChartPalette {
  accent: string;
  positive: string;
  critical: string;
  warning: string;
  muted: string;
  grid: string;
  zeroLine: string;
  text: string;
  tickText: string;
  hoverBg: string;
  hoverBorder: string;
  hoverText: string;
  legendBg: string;
  legendBorder: string;
  heatmapLow: string;
  heatmapHigh: string;
  heatmapText: string;
  iceLine: string;
}

export function getChartPalette(theme: ResolvedTheme): ChartPalette {
  if (theme === "light") {
    return {
      accent: "#26598A",
      positive: "#0F766E",
      critical: "#B91C3C",
      warning: "#B45309",
      muted: "#737373",
      grid: "#E8E6E0",
      zeroLine: "#D4D1C9",
      text: "#171717",
      tickText: "#525252",
      hoverBg: "#FFFFFF",
      hoverBorder: "#D4D1C9",
      hoverText: "#171717",
      legendBg: "rgba(255,255,255,0.88)",
      legendBorder: "#E2E0DA",
      heatmapLow: "#F3F2EE",
      heatmapHigh: "#26598A",
      heatmapText: "#171717",
      iceLine: "rgba(82, 82, 82, 0.16)",
    };
  }
  return {
    accent: "#70A5DA",
    positive: "#34B3A0",
    critical: "#E06074",
    warning: "#E0A33A",
    muted: "#9CA3AF",
    grid: "#25272D",
    zeroLine: "#383B44",
    text: "#F5F5F4",
    tickText: "#A1A1AA",
    hoverBg: "#1A1B1F",
    hoverBorder: "#383B44",
    hoverText: "#F5F5F4",
    legendBg: "rgba(22,23,26,0.86)",
    legendBorder: "#2A2C32",
    heatmapLow: "#1A1B1F",
    heatmapHigh: "#3E6B99",
    heatmapText: "#F5F5F4",
    iceLine: "rgba(161, 161, 170, 0.22)",
  };
}

export function useChartPalette(): ChartPalette {
  const { resolvedTheme } = useTheme();
  return useMemo(() => getChartPalette(resolvedTheme), [resolvedTheme]);
}

export interface PlotlyChartProps {
  data: Plotly.Data[];
  layout?: Partial<Plotly.Layout>;
  height?: number;
  className?: string;
  onPointClick?: (point: any) => void;
}

export const PlotlyChart = memo(function PlotlyChart(props: PlotlyChartProps) {
  const height = props.height ?? 320;
  return (
    <Suspense
      fallback={
        <div
          className={`w-full rounded-xl bg-subtle/60 border border-hairline/60 flex items-center justify-center text-xs text-muted ${props.className ?? ""}`}
          style={{ minHeight: height }}
          aria-busy="true"
        >
          Loading interactive chart...
        </div>
      }
    >
      <LazyPlotlyChartInner {...props} />
    </Suspense>
  );
});
