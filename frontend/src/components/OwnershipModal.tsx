import { useEffect, useRef } from "react";
import { ExternalLink, Scale, X } from "lucide-react";
import { RELEASE_V101_URL, REPO_URL } from "../showcase/staticShowcase";

interface OwnershipModalProps {
  open: boolean;
  onClose: () => void;
}

const THIRD_PARTY_CREDITS: Array<{ name: string; license: string }> = [
  { name: "React & React DOM (18.3.1)", license: "MIT" },
  { name: "Plotly.js (2.35.3)", license: "MIT" },
  { name: "Lucide Icons (0.468.0)", license: "ISC" },
  { name: "FastAPI & Pydantic", license: "MIT" },
  { name: "scikit-learn, NumPy, Pandas, SciPy, Uvicorn, Jinja2, Joblib", license: "BSD" },
  { name: "SHAP, Fairlearn, skops", license: "MIT" },
  { name: "LIME", license: "BSD-2-Clause" },
  { name: "python-multipart", license: "Apache-2.0" },
  { name: "certifi & tqdm (transitive)", license: "MPL-2.0 / MIT" },
];

const FOCUSABLE_SELECTOR = [
  'a[href]',
  'button:not([disabled])',
  'input:not([disabled])',
  'select:not([disabled])',
  'textarea:not([disabled])',
  '[tabindex]:not([tabindex="-1"])',
].join(', ');

function getFocusableElements(container: HTMLElement | null): HTMLElement[] {
  if (!container) return [];
  return Array.from(container.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)).filter(
    (el) => !el.hasAttribute("hidden") && el.getAttribute("aria-hidden") !== "true"
  );
}

export function OwnershipModal({ open, onClose }: OwnershipModalProps) {
  const dialogRef = useRef<HTMLDivElement | null>(null);
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const previousFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    if (!open) return;
    previousFocusRef.current = document.activeElement as HTMLElement | null;
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    closeBtnRef.current?.focus();

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
        return;
      }

      if (e.key !== "Tab") return;

      const focusables = getFocusableElements(dialogRef.current);
      if (focusables.length === 0) {
        e.preventDefault();
        return;
      }

      const first = focusables[0];
      const last = focusables[focusables.length - 1];
      const active = document.activeElement as HTMLElement | null;

      if (!active || !dialogRef.current?.contains(active)) {
        e.preventDefault();
        (e.shiftKey ? last : first).focus();
        return;
      }

      if (e.shiftKey) {
        if (active === first) {
          e.preventDefault();
          last.focus();
        }
      } else if (active === last) {
        e.preventDefault();
        first.focus();
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      document.body.style.overflow = previousOverflow;
      previousFocusRef.current?.focus?.();
    };
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/50 backdrop-blur-xs"
      role="dialog"
      aria-modal="true"
      aria-labelledby="ownership-modal-title"
      onClick={onClose}
    >
      <div
        ref={dialogRef}
        className="editorial-card max-w-2xl w-full max-h-[85vh] overflow-y-auto p-6 space-y-5 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-start justify-between gap-4 border-b border-hairline pb-4">
          <div className="flex items-center gap-2.5">
            <Scale className="w-4 h-4 text-accent shrink-0" />
            <div>
              <h2 id="ownership-modal-title" className="text-base font-semibold text-ink">
                Ownership &amp; Licensing
              </h2>
              <p className="text-xs text-muted mt-0.5">
                NEUROVEIL — See beyond the predictions.
              </p>
            </div>
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            onClick={onClose}
            aria-label="Close Ownership and Licensing"
            className="p-1.5 rounded-lg text-muted hover:text-ink hover:bg-elevated transition focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/50"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="space-y-4 text-xs text-muted leading-relaxed">
          <section className="space-y-1">
            <h3 className="text-[11px] font-semibold uppercase tracking-wider text-ink">
              1. Project Ownership &amp; Authorship
            </h3>
            <p>
              NEUROVEIL is an independent software project created and maintained by{" "}
              <strong className="text-ink font-medium">Rudraksha Patil</strong>. Eligible original
              application code and documentation are authored by Rudraksha Patil, subject to
              applicable third-party licences, public dataset terms, and asset provenance.
            </p>
          </section>

          <section className="space-y-1">
            <h3 className="text-[11px] font-semibold uppercase tracking-wider text-ink">
              2. Historical MIT Releases &amp; Earlier Public Distributions
            </h3>
            <p>
              NEUROVEIL releases <code className="font-mono text-ink">v1.0.0</code>,{" "}
              <code className="font-mono text-ink">v1.0.1</code>, and earlier publicly distributed
              commits on <code className="font-mono text-ink">main</code> through commit{" "}
              <code className="font-mono text-ink">f98f502</code> were distributed under the MIT
              License. Permissions previously granted under the MIT License for those versions
              remain permanently in effect and are not revoked.
            </p>
          </section>

          <section className="space-y-1">
            <h3 className="text-[11px] font-semibold uppercase tracking-wider text-ink">
              3. Future Licensing Terms
            </h3>
            <p>
              Eligible original changes and future releases after commit{" "}
              <code className="font-mono text-ink">f98f502</code> are © 2026 Rudraksha Patil — All
              rights reserved, subject to applicable third-party licences and historical release
              terms. Public repository visibility is maintained for portfolio review and does not
              imply confidentiality or grant commercial reuse rights to newly introduced proprietary
              portions.
            </p>
          </section>

          <section className="space-y-2">
            <h3 className="text-[11px] font-semibold uppercase tracking-wider text-ink">
              4. Third-Party Open-Source Acknowledgements
            </h3>
            <p>
              NEUROVEIL builds on open-source libraries and public research benchmark datasets whose
              rights remain exclusively with their respective authors:
            </p>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 pt-1">
              {THIRD_PARTY_CREDITS.map((item) => (
                <div
                  key={item.name}
                  className="flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-lg bg-subtle border border-hairline text-[11px]"
                >
                  <span className="text-ink truncate">{item.name}</span>
                  <span className="font-mono text-faint shrink-0">{item.license}</span>
                </div>
              ))}
            </div>
          </section>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-3 border-t border-hairline text-xs">
          <div className="flex flex-wrap items-center gap-3">
            <a
              href={`${REPO_URL}/blob/main/LICENSE`}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-accent hover:underline"
            >
              LICENSE <ExternalLink className="w-3 h-3" />
            </a>
            <a
              href={`${REPO_URL}/blob/main/THIRD_PARTY_NOTICES.md`}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-accent hover:underline"
            >
              THIRD_PARTY_NOTICES.md <ExternalLink className="w-3 h-3" />
            </a>
            <a
              href={RELEASE_V101_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-muted hover:text-ink"
            >
              v1.0.1 Release <ExternalLink className="w-3 h-3" />
            </a>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="px-3.5 py-1.5 rounded-xl text-xs font-medium bg-ink text-canvas hover:opacity-90 transition"
          >
            Close
          </button>
        </div>
      </div>
    </div>
  );
}
