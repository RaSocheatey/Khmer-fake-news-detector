import { useEffect, useState } from "react";

export const cn = (...c: (string | false | null | undefined)[]) => c.filter(Boolean).join(" ");
export const pct = (v: number, digits = 0) => `${(v * 100).toFixed(digits)}%`;
export const num = (v: number | undefined, digits = 3) => (v === undefined ? "–" : v.toFixed(digits));

/** True when the text contains Khmer script (U+1780–U+17FF). */
export const isKhmer = (s: string) => /[ក-៿]/.test(s);

export type Route = "analyze" | "image" | "performance" | "about";
const ROUTES: Route[] = ["analyze", "image", "performance", "about"];

/** Tiny hash router: #image, #performance, #about (default: analyze). */
export function useRoute(): [Route, (r: Route) => void] {
  const read = () => {
    const h = window.location.hash.replace("#", "") as Route;
    return ROUTES.includes(h) ? h : "analyze";
  };
  const [route, setRoute] = useState<Route>(read);
  useEffect(() => {
    const on = () => { setRoute(read()); window.scrollTo(0, 0); };
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
  }, []);
  return [route, (r) => { window.location.hash = r === "analyze" ? "" : r; setRoute(r); }];
}

export function useTheme(): [boolean, () => void] {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains("dark"));
  const toggle = () => {
    const next = !dark;
    document.documentElement.classList.toggle("dark", next);
    try { localStorage.setItem("theme", next ? "dark" : "light"); } catch { /* storage unavailable */ }
    setDark(next);
  };
  return [dark, toggle];
}
