import { useRef, useState } from "react";
import { MoveHorizontal } from "lucide-react";

/** Drag to compare the original photo with its ELA heatmap. */
export function CompareSlider({ before, after, labels }: { before: string; after: string; labels: [string, string] }) {
  const [pos, setPos] = useState(50);
  const box = useRef<HTMLDivElement>(null);
  const move = (clientX: number) => {
    const r = box.current?.getBoundingClientRect();
    if (r) setPos(Math.max(0, Math.min(100, ((clientX - r.left) / r.width) * 100)));
  };
  return (
    <div
      ref={box}
      className="relative select-none overflow-hidden rounded-lg bg-zinc-100 dark:bg-zinc-800"
      onPointerDown={(e) => { (e.target as HTMLElement).setPointerCapture(e.pointerId); move(e.clientX); }}
      onPointerMove={(e) => { if (e.buttons) move(e.clientX); }}
    >
      <img src={after} alt={labels[1]} className="block w-full" draggable={false} />
      <img src={before} alt={labels[0]} className="absolute inset-0 block h-full w-full object-cover" draggable={false}
        style={{ clipPath: `inset(0 ${100 - pos}% 0 0)` }} />
      <div className="pointer-events-none absolute inset-y-0" style={{ left: `${pos}%` }}>
        <div className="absolute inset-y-0 -ml-px w-0.5 bg-white shadow" />
        <div className="absolute top-1/2 -ml-4 -mt-4 grid size-8 place-items-center rounded-full bg-white text-zinc-700 shadow-md"><MoveHorizontal className="size-4" /></div>
      </div>
      <span className="absolute left-2 top-2 rounded bg-black/60 px-2 py-0.5 text-xs font-medium text-white">{labels[0]}</span>
      <span className="absolute right-2 top-2 rounded bg-black/60 px-2 py-0.5 text-xs font-medium text-white">{labels[1]}</span>
      <input
        type="range" min={0} max={100} value={Math.round(pos)} onChange={(e) => setPos(+e.target.value)}
        aria-label="Compare original and heatmap" className="absolute inset-x-0 bottom-0 h-8 w-full cursor-ew-resize opacity-0"
      />
    </div>
  );
}
