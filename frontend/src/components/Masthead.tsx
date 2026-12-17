import { useId } from "react";
import "./Masthead.css";

/* The same drawn retina as the README banner: vessels leave the optic disc and
 * arc around the macula, as on a real left fundus. */
const VEINS = [
  "M300,158 C270,120 210,98 150,110 C120,116 104,128 96,140",
  "M300,174 C270,216 214,246 154,238 C124,234 106,222 97,210",
  "M212,103 C200,84 186,70 164,58",
  "M214,244 C204,264 190,277 168,290",
];
const ARTERIES = [
  "M296,162 C262,132 214,116 160,124 C134,128 118,136 108,146",
  "M296,170 C264,204 218,228 166,226 C138,224 120,216 110,206",
  "M309,160 C328,140 346,128 364,122",
  "M309,176 C328,192 346,204 364,210",
];

/** The project's mark. Its vessels draw in once on load; while `busy` the
 *  optic disc pulses, which is the app's "reading the photograph" signal. */
export function RetinaMark({ size = 44, busy = false }: { size?: number; busy?: boolean }) {
  // Each copy of the mark needs its own gradient and clip ids, or every copy
  // on the page would paint with the first one's.
  const id = useId().replace(/:/g, "");
  return (
    <svg
      className="mark"
      data-busy={busy}
      viewBox="90 40 280 280"
      width={size}
      height={size}
      aria-hidden="true"
    >
      <defs>
        <radialGradient id={`${id}-fundus`} cx="62%" cy="44%" r="68%">
          <stop offset="0" stopColor="#e2793f" />
          <stop offset=".55" stopColor="#c9552e" />
          <stop offset="1" stopColor="#5c1d0d" />
        </radialGradient>
        <clipPath id={`${id}-round`}>
          <circle cx="230" cy="180" r="134" />
        </clipPath>
      </defs>
      <circle cx="230" cy="180" r="134" fill={`url(#${id}-fundus)`} />
      <g clipPath={`url(#${id}-round)`} fill="none" strokeLinecap="round">
        {VEINS.map((d, i) => (
          <path key={d} d={d} pathLength={1} className="mark-v" stroke="#6b1d10" strokeWidth={9}
            style={{ animationDelay: `${0.1 + i * 0.12}s` }} />
        ))}
        {ARTERIES.map((d, i) => (
          <path key={d} d={d} pathLength={1} className="mark-v" stroke="#a3341b" strokeWidth={6}
            style={{ animationDelay: `${0.25 + i * 0.12}s` }} />
        ))}
        <circle className="mark-disc" cx="300" cy="166" r="22" fill="#e8c77a" />
        <circle cx="303" cy="164" r="9" fill="#fff4d6" />
      </g>
    </svg>
  );
}

export function Masthead() {
  return (
    <div className="masthead">
      <RetinaMark size={60} />
      <div className="masthead-name">
        <h1>
          Drishti <span>AI</span>
        </h1>
        <p>Diabetic retinopathy screening for rural clinics</p>
      </div>
    </div>
  );
}
