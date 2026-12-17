import { useEffect, useState } from "react";
import { flushSync } from "react-dom";

/**
 * Where the interface is, kept in the URL hash.
 *
 * A screening queue is worked over hours by more than one person, so a case
 * needs to survive a refresh and be sendable to a colleague. The hash is
 * enough for that and needs no router: a home page, one workspace per role,
 * and an optional case id.
 *
 *   #/   #/screen   #/queue   #/queue/<screening id>   #/sim
 */
export type Tab = "home" | "screen" | "queue" | "sim";

export interface Route {
  tab: Tab;
  caseId: string | null;
}

const TABS: Tab[] = ["home", "screen", "queue", "sim"];

export function parseHash(hash: string): Route {
  const [, tab, caseId] = hash.replace(/^#\/?/, "/").split("/");
  return {
    tab: TABS.includes(tab as Tab) ? (tab as Tab) : "home",
    caseId: caseId || null,
  };
}

export function formatHash({ tab, caseId }: Route): string {
  if (tab === "home") return "#/";
  return caseId && tab === "queue" ? `#/queue/${caseId}` : `#/${tab}`;
}

export function useRoute(): [Route, (next: Route) => void] {
  const [route, setRoute] = useState<Route>(() => parseHash(window.location.hash));

  useEffect(() => {
    const onHashChange = () => setRoute(parseHash(window.location.hash));
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  return [
    route,
    (next: Route) => {
      window.location.hash = formatHash(next);
      softly(() => setRoute(next));
    },
  ];
}

/**
 * Change views with a short cross-fade (the browser's View Transitions API)
 * instead of a hard cut, so the reader keeps their place. Where the browser
 * lacks the API, or the reader has asked for less motion, the change is
 * simply immediate.
 */
function softly(update: () => void) {
  const doc = document as Document & { startViewTransition?: (cb: () => void) => unknown };
  const still = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!doc.startViewTransition || still) {
    update();
    return;
  }
  doc.startViewTransition(() => flushSync(update));
}
