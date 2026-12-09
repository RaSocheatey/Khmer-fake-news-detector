import { useEffect, useState } from "react";
import { ChartColumn, Database, FlaskConical, Grid2x2, Languages, Scale, TrendingUp, TriangleAlert } from "lucide-react";
import { api, type BenchmarkReport, type KhmerReport } from "../lib/api";
import { cn, num, pct } from "../lib/utils";
import { Alert, Badge, Card, CardHeader, PageHeader, Segmented, Skeleton, Stat } from "../components/ui";

type Tab = "benchmark" | "khmer";

export function PerformancePage() {
  const [tab, setTab] = useState<Tab>("benchmark");
  const [bench, setBench] = useState<BenchmarkReport | null>(null);
  const [khmer, setKhmer] = useState<KhmerReport | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.benchmark().then(setBench).catch((e) => setError(e.message));
    api.khmer().then(setKhmer).catch(() => setKhmer(null));
  }, []);

  return (
    <>
      <PageHeader
        title="Model performance"
        description="Measured results, with baselines, confidence intervals and the bias checks behind them."
        action={<Segmented<Tab> label="Report" value={tab} onChange={setTab}
          options={[{ value: "benchmark", label: <><FlaskConical />LIAR2 benchmark</> }, { value: "khmer", label: <><Languages />Khmer</> }]} />}
      />
      {tab === "benchmark" ? (
        error ? <Alert tone="error" title="Benchmark report not found">{error}. Run <code>kfn benchmark</code> and reload.</Alert>
          : bench ? <Benchmark b={bench} /> : <div className="grid gap-4 sm:grid-cols-4">{[0, 1, 2, 3].map((i) => <Skeleton key={i} className="h-28" />)}</div>
      ) : <Khmer k={khmer} />}
    </>
  );
}

function Benchmark({ b }: { b: BenchmarkReport }) {
  const sel = b.comparison.find((r) => r.model === b.selected_model)!;
  const base = b.comparison[0];
  const ci = sel.test_ci95!;
  return (
    <div className="space-y-6">
      <Alert tone="info">
        <span className="font-medium">LIAR2</span>: 22,962 claims rated by PolitiFact fact-checkers (Apache-2.0). Pants-on-fire, false and barely-true count as <span className="font-medium">fake</span>; half-true, mostly-true and true count as <span className="font-medium">real</span>. Models are trained on <em>train</em>, tuned on <em>validation</em>, and scored once on <em>test</em>.
      </Alert>

      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Stat label="Macro-F1 (test)" value={num(sel.test.macro_f1)} hint={<>95% CI {num(ci.macro_f1[0])}–{num(ci.macro_f1[1])} · baseline {num(base.test.macro_f1)}</>} />
        <Stat label="ROC-AUC (test)" value={num(sel.test.roc_auc)} hint={<>95% CI {num(ci.roc_auc[0])}–{num(ci.roc_auc[1])} · chance 0.500</>} />
        <Stat label="Accuracy (test)" value={pct(sel.test.accuracy, 1)} hint={<>"always fake" gets {pct(base.test.accuracy, 1)}</>} />
        <Stat label="Test claims" value={b.rows.test.toLocaleString()} hint={<>{b.rows.train.toLocaleString()} train · {b.rows.valid.toLocaleString()} validation</>} />
      </div>

      <div className="grid gap-6 xl:grid-cols-[minmax(0,7fr)_minmax(0,5fr)]">
        <Card>
          <CardHeader icon={<ChartColumn />} title="Models vs baselines" description="Test macro-F1; whiskers show the 95% bootstrap confidence interval" action={<Badge tone="brand">Selected: {b.selected_model}</Badge>} />
          <ul className="space-y-4 p-5">
            {b.comparison.map((r) => {
              const isSel = r.model === b.selected_model;
              const lo = r.test_ci95?.macro_f1[0], hi = r.test_ci95?.macro_f1[1];
              return (
                <li key={r.model}>
                  <div className="mb-1.5 flex items-baseline justify-between gap-3 text-sm">
                    <span className={cn("font-medium", isSel && "text-brand-700 dark:text-blue-300")}>{r.model.replace(" (always fake)", "")}
                      {r.params && <span className="ml-2 text-xs font-normal text-zinc-400">{Object.entries(r.params).map(([k, v]) => `${k}=${v}`).join(", ")}</span>}
                      {r.kind === "baseline" && <span className="ml-2 text-xs font-normal text-zinc-400">baseline</span>}
                    </span>
                    <span className="tabular-nums font-semibold">{num(r.test.macro_f1)}</span>
                  </div>
                  <div className="relative h-2.5 rounded-full bg-zinc-100 dark:bg-zinc-800">
                    <div className={cn("h-full rounded-full", isSel ? "bg-brand-600" : r.kind === "baseline" ? "bg-zinc-300 dark:bg-zinc-600" : "bg-brand-500/45")} style={{ width: `${r.test.macro_f1 * 100}%` }} />
                    {lo !== undefined && hi !== undefined && (
                      <div className="absolute -top-1 h-[18px] border-x-2 border-zinc-700/70 dark:border-zinc-200/70" style={{ left: `${lo * 100}%`, width: `${(hi - lo) * 100}%` }}>
                        <div className="absolute inset-x-0 top-1/2 h-px bg-zinc-700/70 dark:bg-zinc-200/70" />
                      </div>
                    )}
                  </div>
                </li>
              );
            })}
          </ul>
          <p className="border-t border-zinc-100 px-5 py-3 text-xs text-zinc-500 dark:border-zinc-800">The three models' intervals overlap: on short claims, the features matter more than the algorithm.</p>
        </Card>

        <Card>
          <CardHeader icon={<TrendingUp />} title="ROC curve" description={`${b.selected_model} · AUC ${num(sel.test.roc_auc)}`} />
          <div className="p-5"><RocCurve points={b.roc_curve} /></div>
        </Card>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card>
          <CardHeader icon={<Grid2x2 />} title="Confusion matrix" description={`Test set at threshold ${b.threshold}`} />
          <div className="p-5"><Confusion c={b.confusion} /></div>
        </Card>
        <Card>
          <CardHeader icon={<TriangleAlert />} title="Data leakage found in the dataset" description={`Speaker history includes the claim's own rating in ${pct(b.leakage.own_rating_in_history_rate)} of rows`} />
          <div className="space-y-4 p-5">
            {[
              ["Text only", b.leakage.text_only.roc_auc!, "bg-brand-600"],
              ["+ speaker history (leaky)", b.leakage.text_plus_leaky_history.roc_auc!, "bg-red-500"],
              ["+ speaker history (corrected)", b.leakage.text_plus_corrected_history.roc_auc!, "bg-emerald-500"],
            ].map(([label, v, color]) => (
              <div key={label as string}>
                <div className="mb-1.5 flex justify-between text-sm"><span>{label}</span><span className="font-semibold tabular-nums">{num(v as number)}</span></div>
                <div className="h-2.5 rounded-full bg-zinc-100 dark:bg-zinc-800"><div className={cn("h-full rounded-full", color as string)} style={{ width: `${(((v as number) - 0.5) / 0.5) * 100}%` }} /></div>
              </div>
            ))}
            <p className="text-xs text-zinc-500">ROC-AUC, axis from 0.5 (chance) to 1.0. The leaky columns would inflate the result; the corrected gain is real but modest.</p>
          </div>
        </Card>
      </div>

      <div className="grid gap-6 lg:grid-cols-[minmax(0,7fr)_minmax(0,5fr)]">
        <Card>
          <CardHeader icon={<Scale />} title="Selection bias by source" description="Fact-checkers pick suspicious posts, so base rates differ by platform" />
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="text-xs text-zinc-500"><tr className="border-b border-zinc-100 dark:border-zinc-800">
                <th className="px-5 py-2.5 text-left font-medium">Where the claim appeared</th><th className="px-3 py-2.5 text-right font-medium">Claims</th>
                <th className="px-3 py-2.5 text-right font-medium">Rated fake</th><th className="px-3 py-2.5 text-right font-medium">Accuracy</th><th className="px-5 py-2.5 text-right font-medium">Macro-F1</th>
              </tr></thead>
              <tbody>
                {b.by_context.map((c) => (
                  <tr key={c.context} className="border-b border-zinc-50 last:border-0 dark:border-zinc-800/60">
                    <td className="px-5 py-2.5 capitalize">{c.context.replace(/^(a|an) /, "")}</td>
                    <td className="px-3 py-2.5 text-right tabular-nums text-zinc-500">{c.rows}</td>
                    <td className="px-3 py-2.5 text-right tabular-nums"><span className={cn(c.fake_share > 0.85 && "font-semibold text-red-600 dark:text-red-400")}>{pct(c.fake_share)}</span></td>
                    <td className="px-3 py-2.5 text-right tabular-nums">{pct(c.accuracy)}</td>
                    <td className="px-5 py-2.5 text-right tabular-nums font-medium">{num(c.macro_f1, 2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
        <Card>
          <CardHeader icon={<TrendingUp />} title="Drift over time" description="Share of claims rated fake by period" />
          <div className="p-5">
            <div className="flex h-44 items-end justify-around gap-6">
              {[[b.drift.train_period, b.drift.fake_share_train_period, "bg-zinc-300 dark:bg-zinc-600"], [b.drift.test_period, b.drift.fake_share_test_period, "bg-red-500"]].map(([label, v, color]) => (
                <div key={label as string} className="flex h-full w-24 flex-col items-center justify-end gap-2">
                  <span className="text-lg font-semibold tabular-nums">{pct(v as number)}</span>
                  <div className={cn("w-full rounded-t-md", color as string)} style={{ height: `${(v as number) * 100}%` }} />
                  <span className="text-xs text-zinc-500">{(label as string).replace("<=", "≤").replace(">=", "≥")}</span>
                </div>
              ))}
            </div>
            <p className="mt-4 text-xs text-zinc-500">A model trained on claims up to 2020 reaches {pct(b.drift.future_period.accuracy)} accuracy on 2022–23, but only because the base rate moved. Its macro-F1 is {num(b.drift.future_period.macro_f1, 2)}.</p>
          </div>
        </Card>
      </div>

      <Card>
        <CardHeader icon={<Database />} title="What the model relies on" description="Top weighted words. Names and topics reflect which claims fact-checkers selected (topic bias), not facts about any person or party." />
        <div className="grid gap-6 p-5 md:grid-cols-2">
          {[["Towards fake", b.top_fake_words, "red"], ["Towards real", b.top_real_words, "green"]].map(([title, words, tone]) => (
            <div key={title as string}>
              <p className="mb-2 text-xs font-medium text-zinc-500">{title as string}</p>
              <div className="flex flex-wrap gap-1.5">{(words as string[]).slice(0, 18).map((w) => <Badge key={w} tone={tone as "red" | "green"}>{w}</Badge>)}</div>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}

function RocCurve({ points }: { points: [number, number][] }) {
  const W = 320, H = 240, P = 32;
  const x = (v: number) => P + v * (W - P - 8), y = (v: number) => H - P - v * (H - P - 8);
  const d = points.map(([fx, ty], i) => `${i ? "L" : "M"}${x(fx).toFixed(1)},${y(ty).toFixed(1)}`).join(" ");
  const area = `${d} L${x(1)},${y(0)} L${x(0)},${y(0)} Z`;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="ROC curve">
      {[0, 0.25, 0.5, 0.75, 1].map((t) => (
        <g key={t}>
          <line x1={x(0)} x2={x(1)} y1={y(t)} y2={y(t)} className="stroke-zinc-100 dark:stroke-zinc-800" />
          <text x={P - 6} y={y(t) + 3} textAnchor="end" className="fill-zinc-400 text-[9px]">{t}</text>
          <text x={x(t)} y={H - P + 14} textAnchor="middle" className="fill-zinc-400 text-[9px]">{t}</text>
        </g>
      ))}
      <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} strokeDasharray="4 4" className="stroke-zinc-300 dark:stroke-zinc-600" />
      <path d={area} className="fill-brand-500/10" />
      <path d={d} fill="none" strokeWidth="2.5" className="stroke-brand-600 dark:stroke-blue-400" />
      <text x={x(0.5)} y={H - 4} textAnchor="middle" className="fill-zinc-500 text-[10px]">False positive rate</text>
      <text x={10} y={y(0.5)} textAnchor="middle" transform={`rotate(-90 10 ${y(0.5)})`} className="fill-zinc-500 text-[10px]">True positive rate</text>
      <text x={x(0.62)} y={y(0.5)} className="fill-zinc-400 text-[9px]">chance</text>
    </svg>
  );
}

function Confusion({ c }: { c: BenchmarkReport["confusion"] }) {
  const total = c.tn + c.fp + c.fn + c.tp;
  const cell = (v: number, label: string, good: boolean) => (
    <div className={cn("rounded-lg p-4", good ? "bg-emerald-50 dark:bg-emerald-500/10" : "bg-red-50 dark:bg-red-500/10")}>
      <p className="text-2xl font-semibold tabular-nums">{v.toLocaleString()}</p>
      <p className="text-xs text-zinc-500">{label} · {pct(v / total)}</p>
    </div>
  );
  return (
    <div className="grid grid-cols-[auto_minmax(0,1fr)_minmax(0,1fr)] gap-2 text-sm">
      <div /><p className="pb-1 text-center text-xs font-medium text-zinc-500">Rated fake</p><p className="pb-1 text-center text-xs font-medium text-zinc-500">Rated real</p>
      <p className="self-center pr-2 text-right text-xs font-medium text-zinc-500">Flagged<br />fake</p>{cell(c.tp, "caught", true)}{cell(c.fp, "false alarm", false)}
      <p className="self-center pr-2 text-right text-xs font-medium text-zinc-500">Passed<br />as real</p>{cell(c.fn, "missed", false)}{cell(c.tn, "correct", true)}
    </div>
  );
}

function Khmer({ k }: { k: KhmerReport | null }) {
  if (!k) return <Alert tone="error" title="Khmer report not found">Run <code>kfn demo</code> and reload.</Alert>;
  return (
    <div className="space-y-6">
      {k.demo_data && (
        <Alert tone="warning" title="Labelled Khmer dataset in progress">
          No public labelled Khmer fake-news dataset exists, so the Khmer model currently trains on Khmer Times news plus synthetic demo posts. Its scores prove that the pipeline works and are deliberately not reported. Real metrics will appear here once 150+ fact-checked Khmer posts are labelled.
        </Alert>
      )}
      <div className="grid gap-4 sm:grid-cols-3">
        <Stat label="Training posts" value={k.rows.total} hint={`${k.rows.fake} fake · ${k.rows.real} real`} />
        <Stat label="Model" value={<span className="text-xl">{k.best_model}</span>} hint={`Threshold ${k.threshold} · chosen by 5-fold CV`} />
        <Stat label="Status" value={<span className="text-xl">{k.demo_data ? "Demo data" : "Real data"}</span>} hint={`Trained ${k.trained_at.replace("T", " ")}`} />
      </div>
      <Card className="p-5 text-sm text-zinc-600 dark:text-zinc-400">
        <p className="mb-2 font-semibold text-zinc-900 dark:text-zinc-100">Lessons from the benchmark applied to Khmer data</p>
        <ul className="list-disc space-y-1 pl-5">
          <li>Label a post fake only with fact-check evidence, and keep the link.</li>
          <li>Collect real posts from the same platforms as fake ones, so the source cannot give the answer away.</li>
          <li>Remove invisible characters and trim news to post length (leakage checks).</li>
          <li>Date every row and report macro-F1 with confidence intervals against a majority baseline.</li>
        </ul>
      </Card>
    </div>
  );
}
