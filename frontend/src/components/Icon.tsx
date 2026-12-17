/** A small set of line icons, drawn to one grid (24 px, 1.6 px stroke) so they
 *  sit together. Decorative: every use has a text label beside it. */
const PATHS: Record<string, string> = {
  clinic:
    "M4 8h3l1.5-2h7L17 8h3v11H4zM12 17a4 4 0 1 0 0-8 4 4 0 0 0 0 8z",
  specialist:
    "M2 12s3.6-6 10-6 10 6 10 6-3.6 6-10 6S2 12 2 12zM12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6z",
  planner: "M4 20V10M10 20V4M16 20v-7M22 20H2",
  check: "M5 12.5l4.5 4.5L19 7.5",
  arrow: "M5 12h14M13 6l6 6-6 6",
  back: "M19 12H5M11 6l-6 6 6 6",
  focus: "M3 8V4h4M17 4h4v4M21 16v4h-4M7 20H3v-4M12 15a3 3 0 1 0 0-6 3 3 0 0 0 0 6z",
  light: "M12 3v2M12 19v2M4.2 4.2l1.4 1.4M18.4 18.4l1.4 1.4M3 12h2M19 12h2M4.2 19.8l1.4-1.4M18.4 5.6l1.4-1.4M12 16a4 4 0 1 0 0-8 4 4 0 0 0 0 8z",
  frame: "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zM15.5 10.5a1.5 1.5 0 1 0 0-3 1.5 1.5 0 0 0 0 3zM9 13a1 1 0 1 0 0-2 1 1 0 0 0 0 2z",
  label: "M4 4h8l8 8-8 8-8-8zM8.5 9a.5.5 0 1 0 0-1 .5.5 0 0 0 0 1z",
  report: "M6 3h9l3 3v15H6zM9 11h6M9 15h6M9 7h3",
  refresh: "M20 12a8 8 0 1 1-2.3-5.6M20 4v5h-5",
  plus: "M12 5v14M5 12h14",
  shield: "M12 3l8 3v6c0 4.5-3.4 8.3-8 9-4.6-.7-8-4.5-8-9V6z",
};

export type IconName = keyof typeof PATHS;

export function Icon({ name, size = 20 }: { name: IconName; size?: number }) {
  return (
    <svg
      className="icon"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth={1.6}
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d={PATHS[name]} />
    </svg>
  );
}
