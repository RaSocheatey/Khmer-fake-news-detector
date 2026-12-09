import type { Risk } from "../lib/api";

const COLOR: Record<Risk, string> = { high: "#ef4444", medium: "#f59e0b", low: "#10b981" };

/** Semicircle gauge (0–100%) with the decision threshold marked. */
export function Gauge({ value, risk, threshold }: { value: number; risk: Risk; threshold: number }) {
  const r = 80, cx = 100, cy = 96, len = Math.PI * r;
  const point = (v: number, rr = r) => {
    const a = Math.PI * (1 - v);
    return [cx + rr * Math.cos(a), cy - rr * Math.sin(a)];
  };
  const [tx1, ty1] = point(threshold, r - 14);
  const [tx2, ty2] = point(threshold, r + 8);
  return (
    <svg viewBox="0 0 200 112" className="w-full max-w-[240px]" role="img" aria-label={`Fake-news risk ${Math.round(value * 100)} percent`}>
      <path d={`M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`} fill="none" strokeWidth="14" strokeLinecap="round" className="stroke-zinc-100 dark:stroke-zinc-800" />
      <path
        d={`M ${cx - r} ${cy} A ${r} ${r} 0 0 1 ${cx + r} ${cy}`} fill="none" stroke={COLOR[risk]} strokeWidth="14" strokeLinecap="round"
        strokeDasharray={len} strokeDashoffset={len * (1 - value)} style={{ transition: "stroke-dashoffset .7s ease" }}
      />
      <line x1={tx1} y1={ty1} x2={tx2} y2={ty2} strokeWidth="2" className="stroke-zinc-400 dark:stroke-zinc-500" />
      <text x={cx} y={cy - 4} textAnchor="middle" className="fill-zinc-900 text-[28px] font-semibold tabular-nums dark:fill-zinc-50">{Math.round(value * 100)}%</text>
      <text x={cx - r} y={cy + 14} textAnchor="middle" className="fill-zinc-400 text-[10px]">0</text>
      <text x={cx + r} y={cy + 14} textAnchor="middle" className="fill-zinc-400 text-[10px]">100</text>
    </svg>
  );
}
