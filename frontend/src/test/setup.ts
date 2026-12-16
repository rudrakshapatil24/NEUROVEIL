import "@testing-library/jest-dom";
import { vi } from "vitest";

vi.mock("plotly.js-dist-min", () => ({
  default: {
    react: vi.fn(),
    purge: vi.fn(),
    Plots: { resize: vi.fn() },
  },
}));
