import type { Tab } from "./route";

/**
 * The three people Drishti serves. Each sees only their own workspace: the
 * health worker never needs the specialist's queue, and neither of them needs
 * the programme manager's planning tool.
 *
 * There is no sign-in in this research build, so the role is chosen on the home
 * page. In a deployment each role would sign in and see only its own workspace.
 */
export type RoleKey = "clinic" | "specialist" | "planner";

export interface Role {
  key: RoleKey;
  tab: Exclude<Tab, "home">;
  title: string;
  who: string;
  action: string;
  summary: string;
  tasks: string[];
}

export const ROLES: Role[] = [
  {
    key: "clinic",
    tab: "screen",
    title: "Health worker",
    who: "At the clinic, with the fundus camera",
    action: "Screen a patient",
    summary: "Photograph both eyes and get a grade, the evidence behind it, and a referral decision in about a minute.",
    tasks: ["Add a photograph of each eye", "See the grade and what the model found", "Print the report for the patient"],
  },
  {
    key: "specialist",
    tab: "queue",
    title: "Eye specialist",
    who: "Reviewing remotely, often hours later",
    action: "Review referred cases",
    summary: "Work through every screening, most urgent first, and confirm or correct the AI's grade.",
    tasks: ["Start with the urgent cases", "Confirm, override or ask for a retake", "Check the guidelines in place"],
  },
  {
    key: "planner",
    tab: "sim",
    title: "Programme manager",
    who: "Planning a district-wide rollout",
    action: "Plan a rollout",
    summary: "Estimate a year of screening across a district: referrals, specialist workload, waiting times and missed cases.",
    tasks: ["Compare staffing scenarios", "Find the bottleneck before it happens", "See what the model's measured accuracy implies"],
  },
];

export const roleForTab = (tab: Tab): Role | null => ROLES.find((r) => r.tab === tab) ?? null;
