import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { CaseView } from "./components/CaseView";
import { DemoBanner } from "./components/DemoSamples";
import { Masthead, RetinaMark } from "./components/Masthead";
import { PatientResultView } from "./components/PatientResultView";
import { ProvenanceBar } from "./components/ProvenanceBar";
import { ReviewQueue } from "./components/ReviewQueue";
import { ScreeningForm } from "./components/ScreeningForm";
import { SimulationTable } from "./components/SimulationTable";
import { useRoute, type Tab } from "./lib/route";
import { EMPTY_FORM, type ScreeningFormState } from "./lib/screeningForm";
import "./App.css";

const TABS: [Tab, string][] = [
  ["screen", "New screening"],
  ["queue", "Review queue"],
  ["sim", "Deployment simulation"],
];

export default function App() {
  const [{ tab, caseId }, go] = useRoute();
  const [version, setVersion] = useState(0);
  // Held here rather than inside ScreeningForm: switching tabs unmounts the tab
  // body, and a health worker who glances at the queue mid-screening must not
  // lose the images they just captured.
  const [form, setFormState] = useState<ScreeningFormState>(EMPTY_FORM);
  const setForm = (update: Partial<ScreeningFormState>) =>
    setFormState((prev) => ({ ...prev, ...update }));

  const resultEye = form.result?.left ?? form.result?.right;

  // A finished screening lands below the form; bring it into view rather than
  // leave the health worker wondering whether anything happened.
  const resultId = form.result?.screening_id;
  useEffect(() => {
    if (!resultId) return;
    const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    document.getElementById("result")?.scrollIntoView({ behavior: still ? "auto" : "smooth" });
  }, [resultId]);

  // The underline beneath the current tab is one element that slides between
  // tabs, measured from the selected button.
  const navRef = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const nav = navRef.current;
    if (!nav) return;
    const place = () => {
      const on = nav.querySelector<HTMLElement>('[aria-selected="true"]');
      if (!on) return;
      nav.style.setProperty("--ink-x", `${on.offsetLeft}px`);
      nav.style.setProperty("--ink-w", `${on.offsetWidth}px`);
    };
    place();
    const ro = new ResizeObserver(place);
    ro.observe(nav);
    return () => ro.disconnect();
  }, [tab]);

  return (
    <>
      <header className="site-header">
        <div className="site-header-inner">
          <Masthead />
          <p className="site-header-note">
            <span aria-hidden="true" />
            Research prototype. Not a medical device.
          </p>
        </div>
      </header>
      <nav className="site-nav" aria-label="Sections">
        <div className="site-nav-inner">
          <span className="site-nav-brand" aria-hidden="true">
            <RetinaMark size={22} />
            Drishti
          </span>
          <div className="site-nav-tabs" role="tablist" ref={navRef}>
            {TABS.map(([key, label]) => (
              <button
                key={key}
                role="tab"
                aria-selected={tab === key}
                onClick={() => go({ tab: key, caseId: null })}
              >
                {label}
              </button>
            ))}
            <span className="site-nav-ink" aria-hidden="true" />
          </div>
        </div>
      </nav>

      <div className="shell">
      <DemoBanner />

      <main className="main">
        {tab === "screen" && (
          <>
            <ScreeningForm
              form={form}
              setForm={setForm}
              onDone={() => setVersion((v) => v + 1)}
            />
            {form.result && (
              <>
                <ProvenanceBar
                  modelVersion={resultEye?.model_version}
                  thresholdVersion={resultEye?.threshold_version}
                />
                <PatientResultView result={form.result} />
              </>
            )}
          </>
        )}

        {tab === "queue" &&
          (caseId ? (
            <CaseView
              screeningId={caseId}
              onBack={() => {
                go({ tab: "queue", caseId: null });
                setVersion((v) => v + 1);
              }}
            />
          ) : (
            <ReviewQueue
              key={version}
              onOpen={(id) => go({ tab: "queue", caseId: id })}
            />
          ))}

        {tab === "sim" && <SimulationTable />}
      </main>
      </div>
    </>
  );
}
