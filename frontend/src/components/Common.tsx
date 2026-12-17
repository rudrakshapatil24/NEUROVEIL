import {
  AlertTriangle,
  CheckCircle2,
  Info,
  ShieldAlert,
  ShieldCheck,
  ShieldQuestion,
} from "lucide-react";
import type { Finding, Severity, TrustLevel, ViewMode } from "../types/api";

export function fmtNum(val: number | null | undefined, digits = 3): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "n/a";
  return val.toFixed(digits);
}

export function fmtPct(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return "n/a";
  return `${(val * 100).toFixed(digits)}%`;
}

export function SeverityBadge({ severity }: { severity: Severity }) {
  const styles: Record<Severity, string> = {
    critical: "bg-critical/10 text-critical border-critical/30",
    warning: "bg-warning/10 text-warning border-warning/30",
    info: "bg-accent/10 text-accent border-accent/25",
  };
  const icons: Record<Severity, JSX.Element> = {
    critical: <ShieldAlert className="w-3.5 h-3.5" />,
    warning: <AlertTriangle className="w-3.5 h-3.5" />,
    info: <Info className="w-3.5 h-3.5" />,
  };
  return (
    <span
      className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-medium uppercase tracking-wider border ${styles[severity]}`}
    >
      {icons[severity]}
      {severity}
    </span>
  );
}

export function TrustBadge({ level }: { level: TrustLevel }) {
  const map: Record<TrustLevel, { cls: string; icon: JSX.Element; label: string }> = {
    high: {
      cls: "bg-positive/10 text-positive border-positive/30",
      icon: <ShieldCheck className="w-4 h-4" />,
      label: "High Consistency",
    },
    medium: {
      cls: "bg-warning/10 text-warning border-warning/30",
      icon: <ShieldQuestion className="w-4 h-4" />,
      label: "Moderate Consistency",
    },
    low: {
      cls: "bg-critical/10 text-critical border-critical/30",
      icon: <ShieldAlert className="w-4 h-4" />,
      label: "Low Consistency · Investigate",
    },
  };
  const cfg = map[level] ?? map.medium;
  return (
    <span
      className={`inline-flex items-center gap-2 px-3 py-1 rounded-full text-xs font-medium border ${cfg.cls}`}
    >
      {cfg.icon}
      {cfg.label}
    </span>
  );
}

export function KPICard({
  label,
  value,
  sublabel,
  tone = "default",
}: {
  label: string;
  value: string;
  sublabel?: string;
  tone?: "default" | "positive" | "warning" | "critical" | "accent";
}) {
  const valueColor = {
    default: "text-ink",
    positive: "text-positive",
    warning: "text-warning",
    critical: "text-critical",
    accent: "text-accent",
  }[tone];

  return (
    <div className="editorial-card p-5 flex flex-col justify-between min-h-[108px]">
      <span className="text-[11px] font-medium uppercase tracking-[0.09em] text-faint">
        {label}
      </span>
      <span
        className={`text-[26px] leading-tight font-semibold tracking-tight font-mono tabular-nums mt-2 ${valueColor}`}
      >
        {value}
      </span>
      {sublabel && <span className="text-xs text-muted mt-1.5">{sublabel}</span>}
    </div>
  );
}

export function DisclaimerBanner({ title, text }: { title: string; text: string }) {
  return (
    <div className="rounded-xl bg-elevated/85 border border-hairline border-l-[3px] border-l-warning px-5 py-3.5 text-sm">
      <div className="font-semibold text-warning text-[11px] uppercase tracking-[0.09em] mb-1">
        {title}
      </div>
      <p className="text-muted leading-relaxed text-[13px]">{text}</p>
    </div>
  );
}

export function DatasetCaveatsNotice({ caveats }: { caveats: string[] }) {
  if (!caveats || caveats.length === 0) return null;
  const hasAllMissingExclusion = caveats.some((c) => c.includes("100%-missing"));
  return (
    <div
      role="status"
      className="rounded-xl bg-warning/10 border border-warning/30 p-3.5 text-xs text-ink space-y-1.5"
    >
      <div className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-warning">
        <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
        <span>Dataset &amp; Preprocessing Caveats</span>
      </div>
      <ul className="space-y-1">
        {caveats.map((caveat, idx) => (
          <li key={idx} className="leading-relaxed">
            • {caveat}
          </li>
        ))}
      </ul>
      {hasAllMissingExclusion && (
        <p className="text-[11px] text-muted pt-0.5 leading-relaxed">
          Automatic exclusion applies only to columns with 100% missing values in the training
          data; partially missing columns are retained and imputed, and your uploaded source file
          is not modified.
        </p>
      )}
    </div>
  );
}

export function FindingCard({ finding, viewMode }: { finding: Finding; viewMode: ViewMode }) {
  return (
    <article className="editorial-card p-5 space-y-3.5">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-center gap-2.5 flex-wrap">
          <SeverityBadge severity={finding.severity} />
          <span className="font-mono text-xs text-faint">{finding.id}</span>
          <h4 className="font-medium text-ink text-[15px] tracking-tight">{finding.title}</h4>
        </div>
        <div className="flex items-center gap-2 text-xs text-faint font-mono">
          <span className="px-2 py-0.5 rounded-md bg-subtle border border-hairline">
            {finding.module}
          </span>
          {finding.sample_size !== null && <span>n={finding.sample_size}</span>}
        </div>
      </div>

      <p className="text-sm text-ink/90 leading-relaxed">{finding.simple_summary}</p>

      {finding.affected_slice && (
        <div className="text-xs text-muted">
          <span>Affected slice: </span>
          <code className="font-mono bg-subtle px-2 py-0.5 rounded-md border border-hairline text-ink">
            {finding.affected_slice}
          </code>
        </div>
      )}

      {viewMode === "advanced" && (
        <div className="rounded-xl bg-subtle/80 border border-hairline p-3.5 space-y-1.5">
          <div className="text-[11px] font-semibold uppercase tracking-[0.09em] text-accent">
            Statistical &amp; Technical Evidence
          </div>
          <p className="text-xs text-muted font-mono leading-relaxed">{finding.technical_detail}</p>
          {finding.confidence !== null && (
            <div className="text-xs text-faint font-mono">
              Finding confidence: {(finding.confidence * 100).toFixed(0)}%
            </div>
          )}
        </div>
      )}

      {finding.suggested_actions.length > 0 && (
        <div className="pt-2 border-t border-hairline/70">
          <div className="text-[11px] font-medium uppercase tracking-[0.09em] text-positive mb-1.5">
            Recommended Next Steps
          </div>
          <ul className="space-y-1.5">
            {finding.suggested_actions.map((act, idx) => (
              <li key={idx} className="text-xs text-muted flex items-start gap-2 leading-relaxed">
                <CheckCircle2 className="w-3.5 h-3.5 text-positive shrink-0 mt-0.5" />
                <span>{act}</span>
              </li>
            ))}
          </ul>
        </div>
      )}
    </article>
  );
}

export function PageHeader({
  eyebrow,
  title,
  subtitle,
}: {
  eyebrow: string;
  title: string;
  subtitle: string;
}) {
  return (
    <header className="pb-6 mb-2 border-b border-hairline">
      <div className="text-[11px] font-medium uppercase tracking-[0.14em] text-faint">
        {eyebrow}
      </div>
      <h1 className="text-[28px] sm:text-[32px] font-semibold tracking-[-0.025em] text-ink mt-1.5 leading-tight">
        {title}
      </h1>
      <p className="text-sm text-muted mt-2 max-w-3xl leading-relaxed">{subtitle}</p>
    </header>
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: JSX.Element;
}) {
  return (
    <div className="editorial-card p-12 text-center max-w-xl mx-auto my-10">
      <h3 className="text-lg font-medium tracking-tight text-ink">{title}</h3>
      <p className="text-sm text-muted mt-2 leading-relaxed">{description}</p>
      {action && <div className="mt-6">{action}</div>}
    </div>
  );
}
