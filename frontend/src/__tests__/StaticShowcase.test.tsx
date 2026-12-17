import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { ThemeProvider } from "../context/ThemeContext";
import { App } from "../App";
import { OwnershipModal } from "../components/OwnershipModal";
import {
  STATIC_SHOWCASE_NOTICE,
  clearShowcaseCache,
  parseStaticDemoFlag,
} from "../showcase/staticShowcase";
import manifestJson from "../../public/samples/manifest.json";
import breastCancerJson from "../../public/samples/breast_cancer_rf.json";
import syntheticCleanJson from "../../public/samples/synthetic_clean_rf.json";
import benchJson from "../../public/samples/autopsy_bench.json";

const SAMPLE_ASSETS: Record<string, unknown> = {
  "/samples/manifest.json": manifestJson,
  "/samples/breast_cancer_rf.json": breastCancerJson,
  "/samples/synthetic_clean_rf.json": syntheticCleanJson,
  "/samples/autopsy_bench.json": benchJson,
};

function mockStaticFetch() {
  return vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
    const url =
      typeof input === "string"
        ? input
        : input instanceof URL
          ? input.toString()
          : input.url;
    if (url in SAMPLE_ASSETS) {
      return new Response(JSON.stringify(SAMPLE_ASSETS[url]), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }
    throw new Error(`Unexpected non-sample fetch in Static Showcase Mode: ${url}`);
  });
}

beforeEach(() => {
  localStorage.clear();
  clearShowcaseCache();
  window.history.replaceState({}, "", "/");
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("NEUROVEIL Static Showcase Mode", () => {
  it("loads genuine precomputed samples without making any /api requests and shows honest notice", async () => {
    const fetchSpy = mockStaticFetch();

    render(
      <ThemeProvider>
        <App staticDemo={true} />
      </ThemeProvider>
    );

    expect(await screen.findByText(STATIC_SHOWCASE_NOTICE)).toBeInTheDocument();
    expect(await screen.findByText("Mode: Static Showcase")).toBeInTheDocument();

    await waitFor(() => {
      const reportLinks = screen.getAllByRole("link", { name: /Report/i });
      expect(
        reportLinks.some((a) => a.getAttribute("href") === "/samples/breast_cancer_rf.html")
      ).toBe(true);
    });

    const calledUrls = fetchSpy.mock.calls.map((c) => String(c[0]));
    expect(calledUrls.some((u) => u.startsWith("/api"))).toBe(false);
    expect(calledUrls).toContain("/samples/manifest.json");
    expect(calledUrls).toContain("/samples/breast_cancer_rf.json");

    expect(screen.getByRole("link", { name: /GitHub Repository/i })).toHaveAttribute(
      "href",
      "https://github.com/rudrakshapatil24/NEUROVEIL"
    );
    expect(screen.getByRole("link", { name: /v1\.0\.1 Release/i })).toHaveAttribute(
      "href",
      "https://github.com/rudrakshapatil24/NEUROVEIL/releases/tag/v1.0.1"
    );
  });

  it("supports switching precomputed samples, navigating diagnostic pages, and Light/Dark theme toggle", async () => {
    const fetchSpy = mockStaticFetch();

    render(
      <ThemeProvider>
        <App staticDemo={true} />
      </ThemeProvider>
    );

    await screen.findByText(STATIC_SHOWCASE_NOTICE);
    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Autopsy Overview" })).not.toBeDisabled();
    });

    // Navigate to Overview and verify genuine Breast Cancer heading renders
    fireEvent.click(screen.getByRole("button", { name: "Autopsy Overview" }));
    expect(
      await screen.findByRole("heading", { name: /Breast Cancer Wisconsin.*Random Forest/i })
    ).toBeInTheDocument();

    // Switch sample from banner to Synthetic Clean
    fireEvent.click(screen.getByRole("button", { name: /Synthetic Clean/i }));
    await waitFor(() => {
      const calledUrls = fetchSpy.mock.calls.map((c) => String(c[0]));
      expect(calledUrls).toContain("/samples/synthetic_clean_rf.json");
    });

    // Navigate to Row Investigator — uses precomputed row without /api/runs/.../explain-row
    fireEvent.click(screen.getByRole("button", { name: "Row Investigator" }));
    await waitFor(() => {
      const calledUrls = fetchSpy.mock.calls.map((c) => String(c[0]));
      expect(calledUrls.some((u) => u.startsWith("/api"))).toBe(false);
    });

    // Toggle Light/Dark theme cleanly
    const themeSwitch = screen.getByRole("switch");
    const initialChecked = themeSwitch.getAttribute("aria-checked");
    fireEvent.click(themeSwitch);
    expect(themeSwitch.getAttribute("aria-checked")).not.toBe(initialChecked);
  });

  it("loads precomputed Autopsy Bench on demand without calling /api/bench/injectors", async () => {
    const fetchSpy = mockStaticFetch();

    render(
      <ThemeProvider>
        <App staticDemo={true} />
      </ThemeProvider>
    );

    await screen.findByText(STATIC_SHOWCASE_NOTICE);
    expect(
      fetchSpy.mock.calls.some((c) => String(c[0]) === "/samples/autopsy_bench.json")
    ).toBe(false);

    fireEvent.click(screen.getByRole("button", { name: "Autopsy Bench" }));

    expect(
      await screen.findByText(/Precomputed Autopsy Bench Result/i)
    ).toBeInTheDocument();

    await waitFor(() => {
      const calledUrls = fetchSpy.mock.calls.map((c) => String(c[0]));
      expect(calledUrls).toContain("/samples/autopsy_bench.json");
      expect(calledUrls.some((u) => u.startsWith("/api"))).toBe(false);
    });
  });

  it("parses VITE_STATIC_DEMO resiliently for whitespace and casing while failing closed by default", () => {
    expect(parseStaticDemoFlag("true")).toBe(true);
    expect(parseStaticDemoFlag("  true  ")).toBe(true);
    expect(parseStaticDemoFlag("TRUE")).toBe(true);
    expect(parseStaticDemoFlag(" True\t")).toBe(true);
    expect(parseStaticDemoFlag("false")).toBe(false);
    expect(parseStaticDemoFlag("")).toBe(false);
    expect(parseStaticDemoFlag("   ")).toBe(false);
    expect(parseStaticDemoFlag(undefined)).toBe(false);
    expect(parseStaticDemoFlag("1")).toBe(false);
  });

  it("renders subtle ownership footer and accessible Ownership & Licensing modal with focus trap and scroll lock", async () => {
    mockStaticFetch();
    document.body.style.overflow = "auto";

    render(
      <ThemeProvider>
        <App staticDemo={true} />
      </ThemeProvider>
    );

    expect(
      await screen.findByText("An independent software project by Rudraksha Patil.")
    ).toBeInTheDocument();
    expect(
      screen.getByText(
        /© 2026 Rudraksha Patil\. All rights reserved, subject to applicable third-party licences and historical release terms\./i
      )
    ).toBeInTheDocument();
    expect(screen.queryByText(/Free, open source \(MIT\)/i)).not.toBeInTheDocument();
    expect(
      screen.getByText(/Historical releases through commit/i)
    ).toBeInTheDocument();

    const triggerBtn = screen.getByRole("button", { name: /Ownership & Licensing/i });
    triggerBtn.focus();
    fireEvent.click(triggerBtn);
    const dialog = await screen.findByRole("dialog");
    expect(dialog).toBeInTheDocument();
    expect(document.body.style.overflow).toBe("hidden");
    expect(dialog.textContent).toMatch(/Historical MIT Releases/i);
    expect(dialog.textContent).toMatch(/Third-Party Open-Source Acknowledgements/i);

    const closeIconBtn = screen.getByRole("button", { name: /Close Ownership and Licensing/i });
    const footerCloseBtn = screen.getByRole("button", { name: /^Close$/i });
    expect(document.activeElement).toBe(closeIconBtn);

    // Shift+Tab from first focusable wraps to last focusable inside modal
    fireEvent.keyDown(window, { key: "Tab", shiftKey: true });
    expect(document.activeElement).toBe(footerCloseBtn);

    // Tab from last focusable wraps back to first focusable inside modal
    fireEvent.keyDown(window, { key: "Tab" });
    expect(document.activeElement).toBe(closeIconBtn);

    // Focus escaping outside dialog is pulled back inside on Tab
    triggerBtn.focus();
    fireEvent.keyDown(window, { key: "Tab" });
    expect(document.activeElement).toBe(closeIconBtn);

    // Escape key closes modal, restores body overflow, and restores focus to trigger button
    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => {
      expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
    });
    expect(document.body.style.overflow).toBe("auto");
    expect(document.activeElement).toBe(triggerBtn);
    document.body.style.overflow = "";
  });

  it("restores previous body overflow when OwnershipModal unmounts while open", () => {
    document.body.style.overflow = "scroll";
    const { unmount } = render(<OwnershipModal open={true} onClose={() => {}} />);
    expect(document.body.style.overflow).toBe("hidden");
    unmount();
    expect(document.body.style.overflow).toBe("scroll");
    document.body.style.overflow = "";
  });

  it("handles sample manifest load failure gracefully with an error alert", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response("Not Found", { status: 404 })
    );

    render(
      <ThemeProvider>
        <App staticDemo={true} />
      </ThemeProvider>
    );

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toMatch(/Failed to load precomputed sample asset/i);
  });
});
