import { useState, type ReactNode } from "react";
import { BookOpen, ChartColumn, CodeXml, ImageUp, Menu, Moon, ScanText, ShieldCheck, Sun, X } from "lucide-react";
import type { Health } from "../lib/api";
import { cn, type Route, useTheme } from "../lib/utils";

const NAV: { route: Route; label: string; icon: typeof ScanText; hint: string }[] = [
  { route: "analyze", label: "Analyze text", icon: ScanText, hint: "Score a post" },
  { route: "image", label: "Image forensics", icon: ImageUp, hint: "Recycled & edited photos" },
  { route: "performance", label: "Model performance", icon: ChartColumn, hint: "Benchmarks & bias checks" },
  { route: "about", label: "Methodology", icon: BookOpen, hint: "How it works" },
];
export const REPO_URL = "https://github.com/YOUR_GITHUB_USERNAME/khmer-fake-news-detector";

function Brand() {
  return (
    <a href="#" className="flex items-center gap-2.5">
      <span className="grid size-8 place-items-center rounded-lg bg-brand-600 text-white shadow-sm"><ShieldCheck className="size-[18px]" /></span>
      <span className="leading-tight">
        <span className="block text-[15px] font-semibold tracking-tight">Sachak <span className="font-khmer font-normal text-zinc-400">សច្ចៈ</span></span>
        <span className="block text-[11px] text-zinc-500 dark:text-zinc-400">Misinformation checker</span>
      </span>
    </a>
  );
}

function NavList({ route, go }: { route: Route; go: (r: Route) => void }) {
  return (
    <nav className="space-y-0.5" aria-label="Main">
      {NAV.map(({ route: r, label, icon: Icon }) => (
        <button
          key={r} onClick={() => go(r)} aria-current={route === r ? "page" : undefined}
          className={cn(
            "flex h-9 w-full items-center gap-3 rounded-lg px-3 text-sm font-medium transition-colors",
            route === r
              ? "bg-white text-zinc-900 shadow-sm ring-1 ring-zinc-200 dark:bg-zinc-800 dark:text-white dark:ring-zinc-700"
              : "text-zinc-600 hover:bg-zinc-200/50 hover:text-zinc-900 dark:text-zinc-400 dark:hover:bg-zinc-800/60 dark:hover:text-zinc-100",
          )}
        >
          <Icon className={cn("size-4", route === r ? "text-brand-600 dark:text-blue-400" : "")} />{label}
        </button>
      ))}
    </nav>
  );
}

function Status({ health, error }: { health: Health | null; error: boolean }) {
  const ok = !!health && !error;
  return (
    <div className="flex items-center gap-2 text-xs text-zinc-500 dark:text-zinc-400">
      <span className={cn("size-2 rounded-full", ok ? "bg-emerald-500" : error ? "bg-red-500" : "bg-zinc-300")} />
      {ok ? `API online · v${health!.version}` : error ? "API offline" : "Connecting…"}
    </div>
  );
}

export function Layout({ route, go, health, healthError, children }: {
  route: Route; go: (r: Route) => void; health: Health | null; healthError: boolean; children: ReactNode;
}) {
  const [dark, toggleTheme] = useTheme();
  const [open, setOpen] = useState(false);
  const navigate = (r: Route) => { go(r); setOpen(false); };
  const current = NAV.find((n) => n.route === route)!;
  const ThemeIcon = dark ? Sun : Moon;

  const sidebar = (
    <div className="flex h-full flex-col gap-6 p-4">
      <Brand />
      <NavList route={route} go={navigate} />
      <div className="mt-auto space-y-3 rounded-xl border border-zinc-200 bg-white p-3 text-xs dark:border-zinc-800 dark:bg-zinc-900">
        <p className="leading-relaxed text-zinc-500 dark:text-zinc-400">Gives a <span className="font-medium text-zinc-700 dark:text-zinc-200">risk hint</span>, not a verdict. Always check the source and trusted fact-checkers.</p>
        <a href={REPO_URL} target="_blank" rel="noreferrer" className="flex items-center gap-2 font-medium text-zinc-700 hover:text-brand-600 dark:text-zinc-300">
          <CodeXml className="size-4" /> Source code
        </a>
      </div>
      <Status health={health} error={healthError} />
    </div>
  );

  return (
    <div className="min-h-dvh lg:grid lg:grid-cols-[256px_minmax(0,1fr)]">
      <aside className="hidden border-r border-zinc-200 bg-zinc-100/60 lg:sticky lg:top-0 lg:block lg:h-dvh dark:border-zinc-800 dark:bg-zinc-900/40">{sidebar}</aside>

      {open && (
        <div className="fixed inset-0 z-40 lg:hidden" role="dialog" aria-modal="true" aria-label="Navigation">
          <div className="absolute inset-0 bg-zinc-950/40 backdrop-blur-sm" onClick={() => setOpen(false)} />
          <div className="absolute inset-y-0 left-0 w-72 bg-zinc-50 shadow-xl dark:bg-zinc-950">
            <button className="absolute right-3 top-4 grid size-9 place-items-center rounded-lg hover:bg-zinc-200/60 dark:hover:bg-zinc-800" onClick={() => setOpen(false)} aria-label="Close menu"><X className="size-5" /></button>
            {sidebar}
          </div>
        </div>
      )}

      <div className="min-w-0">
        <header className="sticky top-0 z-30 flex h-14 items-center gap-3 border-b border-zinc-200 bg-zinc-50/80 px-4 backdrop-blur-md sm:px-6 dark:border-zinc-800 dark:bg-zinc-950/80">
          <button className="grid size-9 place-items-center rounded-lg hover:bg-zinc-200/60 lg:hidden dark:hover:bg-zinc-800" onClick={() => setOpen(true)} aria-label="Open menu"><Menu className="size-5" /></button>
          <div className="lg:hidden"><Brand /></div>
          <div className="hidden items-center gap-2 text-sm lg:flex">
            <span className="text-zinc-400">Sachak</span><span className="text-zinc-300 dark:text-zinc-600">/</span>
            <span className="font-medium">{current.label}</span>
          </div>
          <div className="ml-auto flex items-center gap-1">
            <a href="#about" className="hidden h-9 items-center rounded-lg px-3 text-sm text-zinc-600 hover:bg-zinc-200/60 sm:inline-flex dark:text-zinc-400 dark:hover:bg-zinc-800">Docs</a>
            <button onClick={toggleTheme} className="grid size-9 place-items-center rounded-lg text-zinc-600 hover:bg-zinc-200/60 dark:text-zinc-400 dark:hover:bg-zinc-800" aria-label={dark ? "Switch to light theme" : "Switch to dark theme"}><ThemeIcon className="size-[18px]" /></button>
          </div>
        </header>
        <main className="mx-auto w-full max-w-6xl px-4 py-8 sm:px-6 lg:px-10">{children}</main>
      </div>
    </div>
  );
}
