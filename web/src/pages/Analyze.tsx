import { useEffect, useState } from "react";
import {
  ArrowRight, BadgeCheck, Banknote, Clock, ExternalLink, EyeOff, FileSearch, Hash, Info,
  Languages, LoaderCircle, MousePointerClick, RotateCcw, ScanSearch, Share2, ShieldAlert,
  ShieldCheck, Siren, TriangleAlert,
} from "lucide-react";
import { api, type Analysis, type ModelCard, type ModelId, type Risk } from "../lib/api";
import { cn, isKhmer, pct } from "../lib/utils";
import { Alert, Badge, Button, Card, CardHeader, Meter, PageHeader, Segmented, Skeleton } from "../components/ui";
import { Gauge } from "../components/Gauge";
import { HighlightedText } from "../components/HighlightedText";

const EXAMPLES: Record<ModelId, { label: string; text: string }[]> = {
  khmer: [
    { label: "Health myth", text: "ឮថាផឹកទឹកក្តៅលាយក្រូចឆ្មាររាល់ព្រឹក អាចព្យាបាលជំងឺមហារីកបាន ១០០ភាគរយ! ចែករំលែកឥឡូវនេះ" },
    { label: "Money scam", text: "ប្រញាប់ឡើង! ចែកលុយ ២០០ ដុល្លារ ដល់អ្នកចែករំលែកដំបូង ចុចលីងនេះ ហើយផ្ញើលេខ OTP" },
    { label: "News report", text: "ក្រសួងសុខាភិបាលបានប្រកាសថា មន្ទីរពេទ្យខេត្តនឹងបើកផ្នែកថ្មីសម្រាប់ព្យាបាលកុមារ នៅខែក្រោយ។" },
  ],
  liar2: [
    { label: "Viral claim", text: "Images show thousands of ballots dumped in a river the night before the election." },
    { label: "Health rumour", text: "Drinking hot water with lemon every morning cures cancer, doctors don't want you to know." },
    { label: "Policy statement", text: "The state budget increased funding for public schools by 4 percent compared with last year." },
  ],
};

const SIGNALS: Record<string, { label: string; icon: typeof Siren; why: string }> = {
  urgency: { label: "Urgency", icon: Siren, why: "Pressure to act or share right now" },
  share_ask: { label: "Asks to share", icon: Share2, why: "Explicit request to spread the post" },
  money: { label: "Money or prizes", icon: Banknote, why: "Cash, gifts or profit promised" },
  certainty: { label: "Absolute certainty", icon: BadgeCheck, why: "“100%”, “guaranteed”, “unbelievable”" },
  secrecy: { label: "Hidden truth", icon: EyeOff, why: "“They don't want you to know”" },
  action: { label: "Click or send a code", icon: MousePointerClick, why: "Links, chats, OTP or fees" },
  exclamations: { label: "Exclamation marks", icon: TriangleAlert, why: "Emotional, sensational tone" },
};

const RISK: Record<Risk, { label: string; tone: "red" | "amber" | "green"; icon: typeof ShieldAlert; text: string }> = {
  high: { label: "High risk", tone: "red", icon: ShieldAlert, text: "This post strongly resembles content that fact-checkers rated false." },
  medium: { label: "Some warning signs", tone: "amber", icon: TriangleAlert, text: "Mixed signals. Check the source before sharing." },
  low: { label: "Low risk", tone: "green", icon: ShieldCheck, text: "Few patterns typical of misleading posts were found." },
};

export function AnalyzePage() {
  const [models, setModels] = useState<ModelCard[]>([]);
  const [model, setModel] = useState<ModelId>("khmer");
  const [text, setText] = useState(EXAMPLES.khmer[0].text);
  const [result, setResult] = useState<Analysis | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.models().then((m) => {
      setModels(m);
      if (!m.find((x) => x.id === "khmer")?.available && m.find((x) => x.id === "liar2")?.available) setModel("liar2");
    }).catch(() => setError("Cannot reach the API. Start it with: kfn serve"));
  }, []);

  const card = models.find((m) => m.id === model);
  const switchModel = (m: ModelId) => {
    setModel(m); setResult(null); setError(null); setText(EXAMPLES[m][0].text);
  };

  const run = async () => {
    if (!text.trim()) return;
    setLoading(true); setError(null);
    try { setResult(await api.analyze(text, model)); }
    catch (e) { setError(e instanceof Error ? e.message : "Analysis failed"); setResult(null); }
    finally { setLoading(false); }
  };

  return (
    <>
      <PageHeader
        title="Analyze a post"
        description="Paste a social-media post, headline or claim. You get a risk score, the words behind it, warning signals, and any similar claims that were already debunked."
        action={
          <Segmented<ModelId>
            label="Model" value={model} onChange={switchModel}
            options={[
              { value: "khmer", label: <><Languages />Khmer</>, disabled: !models.find((m) => m.id === "khmer")?.available },
              { value: "liar2", label: <>English · LIAR2</>, disabled: !models.find((m) => m.id === "liar2")?.available },
            ]}
          />
        }
      />

      {card?.demo_data && (
        <div className="mb-6">
          <Alert tone="warning" title="Khmer model in demo mode">
            It was trained partly on synthetic example posts while the labelled Khmer dataset is being built. Scores show how the system works, not real-world accuracy. Switch to <button className="font-semibold underline underline-offset-2" onClick={() => switchModel("liar2")}>English · LIAR2</button> for a model with measured results.
          </Alert>
        </div>
      )}

      <div className="grid gap-6 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        {/* ---------- input ---------- */}
        <Card className="self-start lg:sticky lg:top-20">
          <CardHeader icon={<FileSearch />} title="Content to check" description={card?.model_name ? `Model: ${card.model_name}` : "Loading model…"} />
          <div className="space-y-4 p-5">
            <div>
              <label htmlFor="post" className="sr-only">Post text</label>
              <textarea
                id="post" value={text} onChange={(e) => setText(e.target.value)} rows={7} maxLength={5000}
                onKeyDown={(e) => { if ((e.metaKey || e.ctrlKey) && e.key === "Enter") run(); }}
                placeholder={model === "khmer" ? "បិទភ្ជាប់អត្ថបទនៅទីនេះ…" : "Paste a claim or headline…"}
                className={cn(
                  "w-full resize-y rounded-lg border border-zinc-200 bg-zinc-50/50 px-3.5 py-3 outline-none transition placeholder:text-zinc-400 focus:border-brand-500 focus:bg-white focus:ring-4 focus:ring-brand-500/10 dark:border-zinc-700 dark:bg-zinc-950 dark:focus:bg-zinc-950",
                  isKhmer(text) ? "font-khmer text-[17px] leading-relaxed" : "text-[15px] leading-relaxed",
                )}
              />
              <div className="mt-1.5 flex justify-between text-xs text-zinc-400">
                <span>Ctrl / ⌘ + Enter to analyze</span><span className="tabular-nums">{text.length.toLocaleString()} / 5,000</span>
              </div>
            </div>
            <div>
              <p className="mb-2 text-xs font-medium text-zinc-500">Try an example</p>
              <div className="flex flex-wrap gap-2">
                {EXAMPLES[model].map((ex) => (
                  <button key={ex.label} onClick={() => { setText(ex.text); setResult(null); }}
                    className="rounded-full border border-zinc-200 px-3 py-1 text-xs font-medium text-zinc-600 transition hover:border-brand-500 hover:text-brand-700 dark:border-zinc-700 dark:text-zinc-300 dark:hover:text-blue-300">
                    {ex.label}
                  </button>
                ))}
              </div>
            </div>
            <div className="flex gap-2">
              <Button onClick={run} disabled={loading || !text.trim() || !card?.available} className="flex-1">
                {loading ? <LoaderCircle className="animate-spin" /> : <ScanSearch />}{loading ? "Analyzing…" : "Analyze"}
              </Button>
              <Button variant="secondary" onClick={() => { setText(""); setResult(null); }} aria-label="Clear"><RotateCcw /></Button>
            </div>
          </div>
        </Card>

        {/* ---------- results ---------- */}
        <div className="space-y-6" aria-live="polite">
          {error && <Alert tone="error" title="Something went wrong">{error}</Alert>}
          {loading && !result && <ResultSkeleton />}
          {!loading && !result && !error && <EmptyState />}
          {result && <Results r={result} />}
        </div>
      </div>
    </>
  );
}

function Results({ r }: { r: Analysis }) {
  const risk = RISK[r.risk];
  const RiskIcon = risk.icon;
  const signals = Object.entries(r.signals);
  return (
    <>
      <Card>
        <div className="grid items-center gap-6 p-6 sm:grid-cols-[240px_minmax(0,1fr)]">
          <div className="mx-auto w-full max-w-[240px]"><Gauge value={r.probability} risk={r.risk} threshold={r.threshold} /></div>
          <div>
            <Badge tone={risk.tone} className="mb-3"><RiskIcon />{risk.label}</Badge>
            <h2 className="text-xl font-semibold tracking-tight">{pct(r.probability)} likelihood of being misleading</h2>
            <p className="mt-1.5 text-sm text-zinc-500 dark:text-zinc-400">{risk.text}</p>
            <dl className="mt-4 grid grid-cols-3 gap-3 border-t border-zinc-100 pt-4 text-xs dark:border-zinc-800">
              <div><dt className="text-zinc-400">Decision threshold</dt><dd className="mt-0.5 font-medium tabular-nums">{pct(r.threshold)}</dd></div>
              <div><dt className="text-zinc-400">Model</dt><dd className="mt-0.5 truncate font-medium">{r.model_name.replace(" (LIAR2)", "")}</dd></div>
              <div><dt className="text-zinc-400">Response time</dt><dd className="mt-0.5 flex items-center gap-1 font-medium tabular-nums"><Clock className="size-3" />{r.latency_ms} ms</dd></div>
            </dl>
          </div>
        </div>
      </Card>

      <Card>
        <CardHeader icon={<ScanSearch />} title="Why this score"
          description="Each word was removed in turn to measure how much it changes the evidence."
          action={<div className="hidden items-center gap-3 text-xs text-zinc-500 sm:flex">
            <span className="flex items-center gap-1.5"><span className="size-2.5 rounded-sm bg-red-400/70" />Towards fake</span>
            <span className="flex items-center gap-1.5"><span className="size-2.5 rounded-sm bg-emerald-400/70" />Towards real</span>
          </div>} />
        <div className="space-y-5 p-5">
          <div className="rounded-lg border border-zinc-100 bg-zinc-50/60 p-4 dark:border-zinc-800 dark:bg-zinc-950/40"><HighlightedText tokens={r.tokens} /></div>
          {r.top_words.length > 0 && r.risk !== "low" && (
            <div>
              <p className="mb-2.5 text-xs font-medium text-zinc-500">Strongest words (share of the fake evidence)</p>
              <ul className="space-y-2">
                {r.top_words.map((w) => (
                  <li key={w.text} className="grid grid-cols-[minmax(0,8rem)_minmax(0,1fr)_3rem] items-center gap-3 text-sm">
                    <span className={cn("truncate font-medium", isKhmer(w.text) && "font-khmer")}>{w.text}</span>
                    <Meter value={w.share} tone="red" />
                    <span className="text-right text-xs tabular-nums text-zinc-500">{pct(w.share)}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </Card>

      <div className="grid gap-6 xl:grid-cols-2">
        <Card>
          <CardHeader icon={<TriangleAlert />} title="Warning signals" description="Style patterns common in hoaxes and scams" />
          <div className="p-5">
            {signals.length === 0 ? (
              <p className="flex items-center gap-2 text-sm text-zinc-500"><ShieldCheck className="size-4 text-emerald-500" />No typical warning signals found.</p>
            ) : (
              <ul className="space-y-3">
                {signals.map(([k, n]) => {
                  const s = SIGNALS[k] ?? { label: k, icon: Hash, why: "" };
                  const Icon = s.icon;
                  return (
                    <li key={k} className="flex items-start gap-3">
                      <span className="grid size-8 shrink-0 place-items-center rounded-lg bg-amber-50 text-amber-700 dark:bg-amber-500/10 dark:text-amber-300"><Icon className="size-4" /></span>
                      <div className="min-w-0 flex-1"><p className="text-sm font-medium">{s.label}</p><p className="text-xs text-zinc-500">{s.why}</p></div>
                      <Badge>×{n}</Badge>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        </Card>

        <Card>
          <CardHeader icon={<FileSearch />} title="Previously debunked" description="Similar claims already rated false" />
          <div className="p-5">
            {r.matches.length === 0 ? (
              <p className="text-sm text-zinc-500">No similar claim in the database. That doesn't mean the post is true.</p>
            ) : (
              <ul className="space-y-4">
                {r.matches.map((m, i) => (
                  <li key={i} className="space-y-2">
                    <div className="flex flex-wrap items-center gap-2">
                      {m.same_story ? <Badge tone="red">Likely same story</Badge> : <Badge>Related</Badge>}
                      <span className="text-xs text-zinc-500">{m.verdict}</span>
                      {m.link && <a href={m.link} target="_blank" rel="noreferrer" className="ml-auto inline-flex items-center gap-1 text-xs font-medium text-brand-600 hover:underline dark:text-blue-400">Fact-check<ExternalLink className="size-3" /></a>}
                    </div>
                    <p className={cn("line-clamp-2 text-sm text-zinc-700 dark:text-zinc-300", isKhmer(m.claim) && "font-khmer leading-relaxed")}>{m.claim}</p>
                    <div className="flex items-center gap-3"><Meter value={m.similarity} tone={m.same_story ? "red" : "zinc"} /><span className="w-10 text-right text-xs tabular-nums text-zinc-500">{pct(m.similarity)}</span></div>
                  </li>
                ))}
              </ul>
            )}
          </div>
        </Card>
      </div>

      <p className="flex items-start gap-2 text-xs text-zinc-500"><Info className="mt-px size-3.5 shrink-0" />A risk hint for human reviewers, not a verdict. A text model learns what misleading posts usually look like; it cannot check facts by itself.</p>
    </>
  );
}

function EmptyState() {
  return (
    <Card className="grid min-h-[420px] place-items-center border-dashed p-10 text-center">
      <div className="max-w-sm">
        <div className="mx-auto mb-5 grid size-14 place-items-center rounded-2xl bg-brand-50 text-brand-600 ring-8 ring-brand-50/50 dark:bg-brand-700/20 dark:text-blue-300 dark:ring-brand-700/10"><ScanSearch className="size-6" /></div>
        <h2 className="text-base font-semibold">Results appear here</h2>
        <p className="mt-1.5 text-sm text-zinc-500">Paste a post or pick an example, then press <span className="font-medium text-zinc-700 dark:text-zinc-300">Analyze</span>.</p>
        <ol className="mt-6 space-y-2 text-left text-sm text-zinc-600 dark:text-zinc-400">
          {["Risk score with the decision threshold", "Words that pushed the score up or down", "Warning signals and matching fact-checks"].map((s, i) => (
            <li key={s} className="flex items-center gap-3"><span className="grid size-5 place-items-center rounded-full bg-zinc-100 text-[11px] font-semibold dark:bg-zinc-800">{i + 1}</span>{s}<ArrowRight className="ml-auto size-3.5 text-zinc-300" /></li>
          ))}
        </ol>
      </div>
    </Card>
  );
}

function ResultSkeleton() {
  return (
    <>
      <Card className="flex gap-6 p-6"><Skeleton className="h-28 w-52" /><div className="flex-1 space-y-3"><Skeleton className="h-5 w-24" /><Skeleton className="h-6 w-3/4" /><Skeleton className="h-4 w-full" /></div></Card>
      <Card className="space-y-3 p-6"><Skeleton className="h-4 w-40" /><Skeleton className="h-20 w-full" /></Card>
    </>
  );
}
