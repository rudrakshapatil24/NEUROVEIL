import { memo, useEffect, useRef } from "react";
import Plotly from "plotly.js-dist-min";
import { useChartPalette, type PlotlyChartProps } from "./PlotlyChart";

const PlotlyChartInner = memo(function PlotlyChartInner({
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
        tickfont: {
          family: "JetBrains Mono, ui-monospace, monospace",
          size: 11,
          color: palette.tickText,
        },
        titlefont: { size: 11, color: palette.tickText },
      },
      yaxis: {
        gridcolor: palette.grid,
        zerolinecolor: palette.zeroLine,
        linecolor: palette.grid,
        tickfont: {
          family: "JetBrains Mono, ui-monospace, monospace",
          size: 11,
          color: palette.tickText,
        },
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

export default PlotlyChartInner;
