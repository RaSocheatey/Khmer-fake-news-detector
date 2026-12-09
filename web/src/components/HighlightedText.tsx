import { cn, isKhmer } from "../lib/utils";

/** The post with every word tinted by its effect: red pushes towards fake, green towards real. */
export function HighlightedText({ tokens }: { tokens: { text: string; impact: number }[] }) {
  const khmer = tokens.some((t) => isKhmer(t.text));
  return (
    <p className={cn("leading-[2.1]", khmer ? "font-khmer text-[17px]" : "text-[15px]")}>
      {tokens.map((t, i) => {
        const a = Math.min(1, Math.abs(t.impact));
        const strong = a > 0.12;
        const bg = !strong ? "transparent"
          : t.impact > 0 ? `rgba(239, 68, 68, ${0.12 + a * 0.38})` : `rgba(16, 185, 129, ${0.1 + a * 0.32})`;
        return (
          <span key={i}>
            <span
              title={strong ? `${t.impact > 0 ? "Towards fake" : "Towards real"} · ${Math.round(a * 100)}% of the strongest word` : undefined}
              className={cn("rounded px-0.5 py-0.5 transition-colors", strong && "cursor-help font-medium")}
              style={{ backgroundColor: bg }}
            >{t.text}</span>
            {khmer ? " " : " "}
          </span>
        );
      })}
    </p>
  );
}
