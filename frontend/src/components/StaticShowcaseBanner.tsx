import { Info } from "lucide-react";
import {
  STATIC_SHOWCASE_NOTICE,
  type ShowcaseSampleEntry,
} from "../showcase/staticShowcase";

interface StaticShowcaseBannerProps {
  samples: ShowcaseSampleEntry[];
  activeSampleId: string | null;
  loadingSampleId: string | null;
  onSelectSample: (sampleId: string) => void;
}

export function StaticShowcaseBanner({
  samples,
  activeSampleId,
  loadingSampleId,
  onSelectSample,
}: StaticShowcaseBannerProps) {
  return (
    <div
      role="status"
      className="px-4 sm:px-6 lg:px-8 pt-2"
    >
      <div className="rounded-xl bg-accent/8 border border-accent/25 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2.5 text-xs">
        <div className="flex items-start gap-2 min-w-0">
          <Info className="w-3.5 h-3.5 text-accent shrink-0 mt-0.5" />
          <span className="text-ink leading-relaxed">{STATIC_SHOWCASE_NOTICE}</span>
        </div>
        {samples.length > 1 && (
          <div className="flex flex-wrap items-center gap-1.5 shrink-0" aria-label="Precomputed sample switcher">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-muted mr-1">
              Sample:
            </span>
            {samples.map((s) => {
              const isActive = s.sample_id === activeSampleId;
              const isLoading = s.sample_id === loadingSampleId;
              return (
                <button
                  key={s.sample_id}
                  type="button"
                  aria-pressed={isActive}
                  disabled={Boolean(loadingSampleId)}
                  onClick={() => onSelectSample(s.sample_id)}
                  className={`px-2.5 py-1 rounded-lg text-[11px] font-medium transition border focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50 ${
                    isActive
                      ? "bg-ink text-canvas border-ink"
                      : "bg-surface text-muted border-hairline hover:text-ink hover:border-accent/40"
                  }`}
                >
                  {isLoading ? "Loading..." : s.display_name}
                </button>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
