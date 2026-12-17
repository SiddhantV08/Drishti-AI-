import { useState } from "react";
import { CaseView } from "./components/CaseView";
import { DemoBanner } from "./components/DemoSamples";
import { Home } from "./components/Home";
import { Icon } from "./components/Icon";
import { Masthead, RetinaMark } from "./components/Masthead";
import { ReviewQueue } from "./components/ReviewQueue";
import { ScreeningWorkspace } from "./components/ScreeningWorkspace";
import { SimulationTable } from "./components/SimulationTable";
import { roleForTab } from "./lib/roles";
import { useRoute } from "./lib/route";
import { EMPTY_FORM, type ScreeningFormState } from "./lib/screeningForm";
import "./App.css";

export default function App() {
  const [{ tab, caseId }, go] = useRoute();
  const [version, setVersion] = useState(0);
  // Held here rather than inside the workspace: leaving for the home page
  // unmounts it, and a health worker who steps away mid-screening must not
  // lose the images they just captured.
  const [form, setFormState] = useState<ScreeningFormState>(EMPTY_FORM);
  const setForm = (update: Partial<ScreeningFormState>) =>
    setFormState((prev) => ({ ...prev, ...update }));

  const role = roleForTab(tab);
  const home = () => go({ tab: "home", caseId: null });

  return (
    <>
      <header className="site-header">
        <div className="site-header-inner">
          <button className="brand" onClick={home} aria-label="Drishti, home page">
            <Masthead />
          </button>
          <p className="site-header-note">
            <span aria-hidden="true" />
            Research prototype. Not a medical device.
          </p>
        </div>
      </header>

      {role && (
        <nav className="site-nav" aria-label="Workspace">
          <div className="site-nav-inner">
            <button className="site-nav-brand" onClick={home} tabIndex={-1} aria-hidden="true">
              <RetinaMark size={22} />
              Drishti
            </button>
            <div className="workspace-id" key={role.key}>
              <span className="workspace-icon"><Icon name={role.key} size={18} /></span>
              <span>
                <strong>{role.title}</strong>
                <small>{role.who}</small>
              </span>
            </div>
            <button className="workspace-switch link" onClick={home}>
              Change role
            </button>
          </div>
        </nav>
      )}

      <div className="shell">
        <DemoBanner />
        <main className="main">
          {tab === "home" && <Home open={(t) => go({ tab: t, caseId: null })} />}

          {tab === "screen" && (
            <ScreeningWorkspace form={form} setForm={setForm} onDone={() => setVersion((v) => v + 1)} />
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
              <ReviewQueue key={version} onOpen={(id) => go({ tab: "queue", caseId: id })} />
            ))}

          {tab === "sim" && <SimulationTable />}
        </main>
      </div>
    </>
  );
}
