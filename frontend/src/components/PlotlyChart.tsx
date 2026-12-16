import { memo, useEffect, useMemo, useRef } from "react";
import Plotly from "plotly.js-dist-min";
import { useTheme, type ResolvedTheme } from "../context/ThemeContext";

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

interface PlotlyChartProps {
  data: Plotly.Data[];
  layout?: Partial<Plotly.Layout>;
  height?: number;
  className?: string;
  onPointClick?: (point: any) => void;
}

export const PlotlyChart = memo(function PlotlyChart({
  data,
  layout,
  height = 320,
  className = "",
  onPointClick,
}: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const palette = useChartPalette();

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const baseLayout: Partial<Plotly.Layout> = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: {
        family: "Inter, -apple-system, BlinkMacSystemFont, sans-serif",
        color: palette.text,
        size: 12,
      },
      margin: { t: 20, r: 20, b: 46, l: 56 },
      xaxis: {
        gridcolor: palette.grid,
        zerolinecolor: palette.zeroLine,
        linecolor: palette.grid,
        tickfont: { family: "JetBrains Mono, ui-monospace, monospace", size: 11, color: palette.tickText },
        titlefont: { size: 11, color: palette.tickText },
      },
      yaxis: {
        gridcolor: palette.grid,
        zerolinecolor: palette.zeroLine,
        linecolor: palette.grid,
        tickfont: { family: "JetBrains Mono, ui-monospace, monospace", size: 11, color: palette.tickText },
        titlefont: { size: 11, color: palette.tickText },
      },
      hoverlabel: {
        bgcolor: palette.hoverBg,
        bordercolor: palette.hoverBorder,
        font: { color: palette.hoverText, size: 12, family: "Inter, sans-serif" },
      },
      legend: {
        bgcolor: palette.legendBg,
        bordercolor: palette.legendBorder,
        borderwidth: 1,
        font: { size: 11, color: palette.tickText },
      },
    };

    const mergedLayout: Partial<Plotly.Layout> = {
      ...baseLayout,
      ...layout,
      height,
      xaxis: { ...baseLayout.xaxis, ...(layout?.xaxis ?? {}) },
      yaxis: { ...baseLayout.yaxis, ...(layout?.yaxis ?? {}) },
    };

    const config: Partial<Plotly.Config> = {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
    };

    Plotly.react(el, data, mergedLayout, config);

    const handleClick = (evt: any) => {
      if (onPointClick && evt?.points?.length) {
        onPointClick(evt.points[0]);
      }
    };
    const plotlyEl = el as unknown as {
      on?: (ev: string, fn: (e: any) => void) => void;
      removeAllListeners?: (ev: string) => void;
    };
    if (onPointClick && plotlyEl.on) {
      plotlyEl.on("plotly_click", handleClick);
    }

    const observer =
      typeof ResizeObserver !== "undefined"
        ? new ResizeObserver(() => {
            try {
              Plotly.Plots.resize(el);
            } catch {
              // Ignore resize during unmount
            }
          })
        : null;
    observer?.observe(el);

    return () => {
      observer?.disconnect();
      plotlyEl.removeAllListeners?.("plotly_click");
      try {
        Plotly.purge(el);
      } catch {
        // Ignore purge in jsdom
      }
    };
  }, [data, layout, height, onPointClick, palette]);

  return <div ref={containerRef} className={`w-full ${className}`} style={{ minHeight: height }} />;
});
