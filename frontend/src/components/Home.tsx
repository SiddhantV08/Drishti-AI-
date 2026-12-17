import { ROLES } from "../lib/roles";
import type { Tab } from "../lib/route";
import { Icon } from "./Icon";
import { RetinaMark } from "./Masthead";
import "./Home.css";

const STEPS: [string, string][] = [
  ["Capture", "The health worker photographs each eye with a fundus camera."],
  ["Check", "Blurred, dark or badly framed photographs are sent back for a retake, never guessed at."],
  ["Grade", "The eye is graded 0 to 4, with the lesions, vessels and optic disc mapped on the photograph."],
  ["Refer", "Grade 2 and above goes to an eye specialist, most urgent first, who makes the final call."],
];

/** The front door. Says what Drishti is in one sentence, then sends each person
 *  to the one workspace they need. */
export function Home({ open }: { open: (tab: Exclude<Tab, "home">) => void }) {
  return (
    <div className="home">
      <section className="hero">
        <div className="hero-copy">
          <p className="eyebrow rise">Diabetic retinopathy screening</p>
          <h2 className="rise" style={{ ["--i" as string]: 1 }}>
            Catch diabetic eye disease early, at the clinic patients already visit.
          </h2>
          <p className="hero-lede rise" style={{ ["--i" as string]: 2 }}>
            Drishti reads a photograph of the back of the eye, refuses photographs it can't
            read, grades the disease from 0 to 4, and puts the patients who need an eye
            specialist at the front of the queue.
          </p>
          <div className="hero-actions rise" style={{ ["--i" as string]: 3 }}>
            <button className="primary" onClick={() => open("screen")}>
              Screen a patient <Icon name="arrow" size={18} />
            </button>
            <button
              className="secondary"
              onClick={() => document.getElementById("how")?.scrollIntoView({ behavior: "smooth" })}
            >
              How a screening works
            </button>
          </div>
        </div>

        <div className="hero-art" aria-hidden="true">
          <div className="hero-halo" />
          <div className="hero-ring" />
          <RetinaMark size={300} />
          <span className="hero-chip" style={{ ["--i" as string]: 0 }}>
            <Icon name="check" size={16} /> Photograph readable
          </span>
          <span className="hero-chip" style={{ ["--i" as string]: 1 }}>
            <Icon name="focus" size={16} /> Lesions mapped
          </span>
          <span className="hero-chip" style={{ ["--i" as string]: 2 }}>
            <Icon name="arrow" size={16} /> Sent to a specialist
          </span>
        </div>
      </section>

      <section className="roles" aria-labelledby="roles-title">
        <div className="section-head">
          <h3 id="roles-title">Choose your workspace</h3>
          <p>Each person sees only the tools for their part of the work.</p>
        </div>
        <div className="roles-grid">
          {ROLES.map((r, i) => (
            <button
              key={r.key}
              className="role-card rise"
              style={{ ["--i" as string]: i + 3 }}
              onClick={() => open(r.tab)}
            >
              <span className="role-icon">
                <Icon name={r.key} size={24} />
              </span>
              <span className="role-title">{r.title}</span>
              <span className="role-who">{r.who}</span>
              <span className="role-summary">{r.summary}</span>
              <span className="role-tasks">
                {r.tasks.map((t) => (
                  <span key={t}>
                    <Icon name="check" size={16} /> {t}
                  </span>
                ))}
              </span>
              <span className="role-go">
                {r.action} <Icon name="arrow" size={18} />
              </span>
            </button>
          ))}
        </div>
      </section>

      <section className="how" id="how" aria-labelledby="how-title">
        <div className="section-head">
          <h3 id="how-title">What happens in a screening</h3>
          <p>About a minute from photograph to referral decision.</p>
        </div>
        <ol className="how-steps">
          {STEPS.map(([title, text], i) => (
            <li key={title} style={{ ["--i" as string]: i }}>
              <span className="how-n">{i + 1}</span>
              <strong>{title}</strong>
              <p>{text}</p>
            </li>
          ))}
        </ol>
      </section>

      <p className="home-foot">
        <Icon name="shield" size={18} />
        A research project, tested on public datasets from India and France. It is not a
        medical device: every referral is decided by an eye specialist.
      </p>
    </div>
  );
}
