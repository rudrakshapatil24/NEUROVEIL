import { useEffect, useRef, useState } from "react";
import {
  BarChart3,
  Database,
  Download,
  FileCode2,
  FlaskConical,
  GitBranch,
  LayoutDashboard,
  Menu,
  Moon,
  Scale,
  Search,
  Settings2,
  ShieldCheck,
  Sparkles,
  Sun,
  X,
} from "lucide-react";
import { api } from "./api/client";
import { useTheme } from "./context/ThemeContext";
import type {
  BenchJobStatus,
  BenchSummary,
  BuiltinDatasetInfo,
  ByomRunRequest,
  CustomTrainRunRequest,
  DemoModelInfo,
  HealthResponse,
  JobStatus,
  RunConfig,
  RunResult,
  ViewMode,
} from "./types/api";
import { EmptyState } from "./components/Common";
import { CaseSetupPage } from "./pages/CaseSetupPage";
import { OverviewPage } from "./pages/OverviewPage";
import { DataHealthPage } from "./pages/DataHealthPage";
import { PerformancePage } from "./pages/PerformancePage";
import { ExplainabilityPage } from "./pages/ExplainabilityPage";
import { RowInspectorPage } from "./pages/RowInspectorPage";
import { FairnessPage } from "./pages/FairnessPage";
import { ReliabilityPage } from "./pages/ReliabilityPage";
import { RootCausesPage } from "./pages/RootCausesPage";
import { AutopsyBenchPage } from "./pages/AutopsyBenchPage";

interface NavItem {
  id: string;
  label: string;
  section: "workflow" | "diagnostics" | "validation";
  icon: JSX.Element;
  requiresRun?: boolean;
}

const NAV_ITEMS: NavItem[] = [
  { id: "setup", label: "Case Setup", section: "workflow", icon: <Settings2 className="w-4 h-4" /> },
  {
    id: "overview",
    label: "Autopsy Overview",
    section: "diagnostics",
    icon: <LayoutDashboard className="w-4 h-4" />,
    requiresRun: true,
  },
  {
    id: "data",
    label: "Data & Drift",
    section: "diagnostics",
    icon: <Database className="w-4 h-4" />,
    requiresRun: true,
  },
  {
    id: "performance",
    label: "Performance",
    section: "diagnostics",
    icon: <BarChart3 className="w-4 h-4" />,
    requiresRun: true,
  },
  {
    id: "xai",
    label: "Global XAI",
    section: "diagnostics",
    icon: <Sparkles className="w-4 h-4" />,
    requiresRun: true,
  },
  {
    id: "row",
    label: "Row Investigator",
    section: "diagnostics",
    icon: <Search className="w-4 h-4" />,
    requiresRun: true,
  },
  {
    id: "fairness",
    label: "Fairness Profile",
    section: "diagnostics",
    icon: <Scale className="w-4 h-4" />,
    requiresRun: true,
  },
  {
    id: "reliability",
    label: "Reliability & Errors",
    section: "diagnostics",
    icon: <ShieldCheck className="w-4 h-4" />,
    requiresRun: true,
  },
  {
    id: "root_causes",
    label: "Root Causes",
    section: "diagnostics",
    icon: <GitBranch className="w-4 h-4" />,
    requiresRun: true,
  },
  {
    id: "bench",
    label: "Autopsy Bench",
    section: "validation",
    icon: <FlaskConical className="w-4 h-4" />,
  },
];

export function App() {
  const { resolvedTheme, setPreference } = useTheme();
  const [activeTab, setActiveTab] = useState<string>("setup");
  const viewMode: ViewMode = "advanced";
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [datasets, setDatasets] = useState<BuiltinDatasetInfo[]>([]);
  const [models, setModels] = useState<DemoModelInfo[]>([]);
  const [activeRun, setActiveRun] = useState<RunResult | null>(null);
  const [activeJob, setActiveJob] = useState<JobStatus | null>(null);
  const [benchJob, setBenchJob] = useState<BenchJobStatus | null>(null);
  const [benchSummary, setBenchSummary] = useState<BenchSummary | null>(null);
  const [benchError, setBenchError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [inspectRowIdx, setInspectRowIdx] = useState<number | null>(null);

  const pollTimerRef = useRef<number | null>(null);
  const benchTimerRef = useRef<number | null>(null);

  const stopPolling = () => {
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  };

  const stopBenchPolling = () => {
    if (benchTimerRef.current !== null) {
      window.clearInterval(benchTimerRef.current);
      benchTimerRef.current = null;
    }
  };

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const initialRunId = params.get("runId");
    const initialTab = params.get("tab");

    void Promise.all([api.health(), api.datasets(), api.models()])
      .then(([h, ds, ms]) => {
        setHealth(h);
        setDatasets(ds);
        setModels(ms);
        if (initialRunId) {
          return api.getRunResult(initialRunId).then((res) => {
            setActiveRun(res);
            setActiveTab(initialTab || "overview");
          });
        }
      })
      .catch((err: any) => {
        setError(err?.message ?? "Failed to connect to FastAPI backend.");
      });
    return () => {
      stopPolling();
      stopBenchPolling();
    };
  }, []);

  const pollSubmittedRun = (run_id: string, queuedStage: string) => {
    setActiveJob({
      run_id,
      status: "queued",
      stage: queuedStage,
      progress_pct: 10,
      error: null,
    });

    pollTimerRef.current = window.setInterval(async () => {
      try {
        const st = await api.getRunStatus(run_id);
        setActiveJob(st);
        if (st.status === "completed") {
          stopPolling();
          const full = await api.getRunResult(run_id);
          setActiveRun(full);
          setActiveJob(null);
          setActiveTab("overview");
        } else if (st.status === "failed") {
          stopPolling();
          setActiveJob(null);
          setError(st.error ?? "Diagnostic run failed.");
        }
      } catch (pollErr: any) {
        stopPolling();
        setActiveJob(null);
        setError(pollErr?.message ?? "Lost connection while polling diagnostic job.");
      }
    }, 900);
  };

  const handleRunAutopsy = async (config: RunConfig) => {
    stopPolling();
    setError(null);
    try {
      const { run_id } = await api.startAsyncRun(config);
      pollSubmittedRun(run_id, "Queued diagnostic job...");
    } catch (err: any) {
      setActiveJob(null);
      setError(err?.message ?? "Failed to launch diagnostic run.");
    }
  };

  const handleRunCustom = async (req: CustomTrainRunRequest) => {
    stopPolling();
    setError(null);
    try {
      const { run_id } = await api.startCustomTrainRun(req);
      pollSubmittedRun(run_id, "Queued custom dataset training & diagnostic run...");
    } catch (err: any) {
      setActiveJob(null);
      setError(err?.message ?? "Failed to launch custom diagnostic run.");
    }
  };

  const handleRunByom = async (req: ByomRunRequest) => {
    stopPolling();
    setError(null);
    try {
      const { run_id } = await api.startByomRun(req);
      pollSubmittedRun(run_id, "Queued BYOM diagnostic run...");
    } catch (err: any) {
      setActiveJob(null);
      setError(err?.message ?? "Failed to launch BYOM diagnostic run.");
    }
  };

  const handleCancelPolling = () => {
    stopPolling();
    setActiveJob(null);
  };

  const handleStartBench = async (severity: number) => {
    stopBenchPolling();
    setBenchError(null);
    try {
      const { bench_id, total_trials } = await api.startAsyncBench({
        dataset_id: "synthetic_clean",
        model_type: "random_forest",
        seeds: [42, 43],
        severity,
      });
      setBenchJob({
        bench_id,
        status: "queued",
        stage: "Queued Autopsy Bench job...",
        progress_pct: 4,
        completed_trials: 0,
        total_trials,
        error: null,
      });

      benchTimerRef.current = window.setInterval(async () => {
        try {
          const st = await api.getBenchStatus(bench_id);
          setBenchJob(st);
          if (st.status === "completed") {
            stopBenchPolling();
            const full = await api.getBenchResult(bench_id);
            setBenchSummary(full);
            setBenchJob(null);
          } else if (st.status === "failed") {
            stopBenchPolling();
            setBenchJob(null);
            setBenchError(st.error ?? "Autopsy Bench failed.");
          }
        } catch (pollErr: any) {
          stopBenchPolling();
          setBenchJob(null);
          setBenchError(pollErr?.message ?? "Lost connection while polling Autopsy Bench.");
        }
      }, 1200);
    } catch (err: any) {
      setBenchJob(null);
      setBenchError(err?.message ?? "Failed to start Autopsy Bench.");
    }
  };

  const handleCancelBench = () => {
    stopBenchPolling();
    setBenchJob(null);
  };

  const handleInspectRow = (rowIndex: number) => {
    setInspectRowIdx(rowIndex);
    setActiveTab("row");
  };

  const selectTab = (tabId: string) => {
    setActiveTab(tabId);
    setMobileNavOpen(false);
  };

  const renderContent = () => {
    if (activeTab === "setup") {
      return (
        <CaseSetupPage
          datasets={datasets}
          models={models}
          viewMode={viewMode}
          demoMode={Boolean(health?.demo_mode)}
          allowUnsafePickle={Boolean(health?.allow_unsafe_pickle)}
          activeJob={activeJob}
          error={error}
          onRun={handleRunAutopsy}
          onRunCustom={handleRunCustom}
          onRunByom={handleRunByom}
          onCancel={handleCancelPolling}
        />
      );
    }
    if (activeTab === "bench") {
      return (
        <AutopsyBenchPage
          benchJob={benchJob}
          benchSummary={benchSummary}
          benchError={benchError}
          onStartBench={handleStartBench}
          onCancelBench={handleCancelBench}
        />
      );
    }
    if (!activeRun) {
      return (
        <EmptyState
          title="No Active NEUROVEIL Run"
          description="Select a dataset and model in Case Setup to run a full NEUROVEIL diagnostic first."
          action={
            <button
              type="button"
              onClick={() => selectTab("setup")}
              className="px-4 py-2 rounded-xl text-xs font-medium bg-ink text-canvas hover:opacity-90 transition"
            >
              Go to Case Setup
            </button>
          }
        />
      );
    }

    switch (activeTab) {
      case "overview":
        return <OverviewPage run={activeRun} viewMode={viewMode} onNavigate={selectTab} />;
      case "data":
        return <DataHealthPage run={activeRun} viewMode={viewMode} />;
      case "performance":
        return <PerformancePage run={activeRun} viewMode={viewMode} />;
      case "xai":
        return <ExplainabilityPage run={activeRun} viewMode={viewMode} />;
      case "row":
        return (
          <RowInspectorPage run={activeRun} viewMode={viewMode} initialRowIndex={inspectRowIdx} />
        );
      case "fairness":
        return <FairnessPage run={activeRun} viewMode={viewMode} />;
      case "reliability":
        return (
          <ReliabilityPage run={activeRun} viewMode={viewMode} onInspectRow={handleInspectRow} />
        );
      case "root_causes":
        return <RootCausesPage run={activeRun} viewMode={viewMode} />;
      default:
        return <OverviewPage run={activeRun} viewMode={viewMode} onNavigate={selectTab} />;
    }
  };

  const navGroups: Array<{ key: NavItem["section"]; label: string }> = [
    { key: "workflow", label: "Case" },
    { key: "diagnostics", label: "Diagnostics" },
    { key: "validation", label: "Validation" },
  ];

  const sidebarBody = (
    <div className="flex flex-col justify-between h-full">
      <div>
        <div className="px-5 py-6 border-b border-hairline/80 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl p-1 bg-surface/85 dark:bg-white/[0.08] border border-hairline/80 flex items-center justify-center shadow-sm shrink-0">
              <img
                src="/brand/neuroveil-logo.png"
                alt="NEUROVEIL logo"
                className="w-full h-full object-contain"
              />
            </div>
            <div className="min-w-0">
              <div className="text-[13px] font-semibold tracking-[0.12em] text-ink">
                NEUROVEIL
              </div>
              <div className="text-[11px] text-muted leading-snug mt-0.5">
                See beyond the predictions.
              </div>
            </div>
          </div>
          <button
            type="button"
            aria-label="Close navigation"
            onClick={() => setMobileNavOpen(false)}
            className="lg:hidden p-1.5 rounded-lg text-muted hover:text-ink"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <nav className="px-3 py-4 space-y-5" aria-label="Diagnostic sections">
          {navGroups.map((group) => (
            <div key={group.key} className="space-y-1">
              <div className="px-3 text-[10px] font-semibold uppercase tracking-[0.12em] text-faint mb-1.5">
                {group.label}
              </div>
              {NAV_ITEMS.filter((i) => i.section === group.key).map((item) => {
                const disabled = Boolean(item.requiresRun && !activeRun);
                const isActive = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    disabled={disabled}
                    onClick={() => selectTab(item.id)}
                    className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-xl text-[13px] transition ${
                      isActive
                        ? "bg-surface text-ink font-medium shadow-editorial border border-hairline"
                        : disabled
                          ? "text-faint/50 cursor-not-allowed"
                          : "text-muted hover:bg-elevated/70 hover:text-ink"
                    }`}
                  >
                    <span className={isActive ? "text-accent" : "opacity-80"}>{item.icon}</span>
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </div>
          ))}
        </nav>
      </div>

      <div className="px-5 py-4 border-t border-hairline/80 text-[11px] font-mono text-faint space-y-1">
        <div className="flex items-center gap-2">
          <span
            className={`w-2 h-2 rounded-full ${health ? "bg-positive" : "bg-critical"}`}
          />
          <span className="text-muted">Engine: {health ? "Connected" : "Offline"}</span>
        </div>
        {health && (
          <div>
            v{health.version} · Py {health.python_version} · sk {health.sklearn_version}
          </div>
        )}
      </div>
    </div>
  );

  return (
    <div className="min-h-screen flex bg-canvas text-ink">
      {/* Desktop Frosted Liquid Glass Sidebar */}
      <aside className="hidden lg:block w-64 shrink-0 liquid-sidebar sticky top-0 h-screen overflow-y-auto">
        {sidebarBody}
      </aside>

      {/* Mobile / Narrow Laptop Drawer */}
      {mobileNavOpen && (
        <div className="fixed inset-0 z-40 lg:hidden flex">
          <div className="w-64 liquid-sidebar h-full shadow-2xl overflow-y-auto">
            {sidebarBody}
          </div>
          <div
            className="flex-1 bg-black/35 backdrop-blur-xs"
            onClick={() => setMobileNavOpen(false)}
          />
        </div>
      )}

      {/* Main Column */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Floating Apple Liquid Glass Topbar */}
        <header className="sticky top-0 z-20 px-4 sm:px-6 lg:px-8 pt-3 pb-2 bg-canvas/70 backdrop-blur-md">
          <div className="liquid-glass rounded-2xl px-4 py-2.5 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5 min-w-0">
              <button
                type="button"
                aria-label="Open navigation"
                onClick={() => setMobileNavOpen(true)}
                className="lg:hidden p-1.5 rounded-lg text-muted hover:text-ink hover:bg-elevated"
              >
                <Menu className="w-4 h-4" />
              </button>
              {activeRun ? (
                <div className="flex items-center gap-2 text-xs min-w-0">
                  <span className="px-2.5 py-1 rounded-lg bg-surface border border-hairline font-medium text-ink truncate max-w-[200px] sm:max-w-none">
                    {activeRun.dataset.display_name}
                  </span>
                  <span className="hidden sm:inline-block px-2.5 py-1 rounded-lg bg-subtle border border-hairline font-mono text-muted">
                    {activeRun.model.model_name}
                  </span>
                </div>
              ) : (
                <span className="text-xs text-muted">
                  Configure a dataset &amp; model to begin a NEUROVEIL diagnostic
                </span>
              )}
            </div>

            <div className="flex items-center gap-2.5 shrink-0">
              {/* Compact Single-Pill Light / Dark Toggle Switch */}
              <button
                type="button"
                role="switch"
                aria-checked={resolvedTheme === "dark"}
                aria-label={
                  resolvedTheme === "dark" ? "Switch to Light mode" : "Switch to Dark mode"
                }
                title={resolvedTheme === "dark" ? "Switch to Light mode" : "Switch to Dark mode"}
                onClick={() => setPreference(resolvedTheme === "dark" ? "light" : "dark")}
                className="relative inline-flex items-center h-8 w-[62px] rounded-full liquid-pill p-1 transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
              >
                <span
                  aria-hidden="true"
                  className={`absolute top-1 left-1 h-6 w-6 rounded-full bg-surface shadow-sm border border-hairline/80 transition-transform duration-200 ${
                    resolvedTheme === "dark" ? "translate-x-[30px]" : "translate-x-0"
                  }`}
                />
                <span
                  className={`relative z-10 flex-1 flex items-center justify-center transition-colors ${
                    resolvedTheme === "light" ? "text-ink" : "text-faint"
                  }`}
                >
                  <Sun className="w-3.5 h-3.5" />
                </span>
                <span
                  className={`relative z-10 flex-1 flex items-center justify-center transition-colors ${
                    resolvedTheme === "dark" ? "text-ink" : "text-faint"
                  }`}
                >
                  <Moon className="w-3.5 h-3.5" />
                </span>
              </button>

              {/* Report Exports */}
              {activeRun && (
                <div className="flex items-center gap-1.5">
                  <a
                    href={api.reportHtmlUrl(activeRun.metadata.run_id)}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-xs font-medium bg-ink text-canvas hover:opacity-90 transition"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Report
                  </a>
                  <a
                    href={api.reportJsonUrl(activeRun.metadata.run_id)}
                    download={`autopsy_${activeRun.dataset.dataset_id}_${activeRun.metadata.run_id}.json`}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl text-xs font-medium bg-surface border border-hairline text-muted hover:text-ink transition"
                  >
                    <FileCode2 className="w-3.5 h-3.5" />
                    JSON
                  </a>
                </div>
              )}
            </div>
          </div>
        </header>

        <main
          key={activeTab}
          className="page-enter flex-1 px-4 sm:px-6 lg:px-10 py-6 lg:py-8 max-w-[1320px] w-full mx-auto"
        >
          {renderContent()}
        </main>
      </div>
    </div>
  );
}

export default App;
