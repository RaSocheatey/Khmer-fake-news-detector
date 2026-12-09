import { useCallback, useEffect, useRef, useState } from "react";
import { CircleCheck, Fingerprint, ImageUp, Info, LoaderCircle, Microscope, ShieldAlert, Upload } from "lucide-react";
import { api, type ImageResult } from "../lib/api";
import { cn } from "../lib/utils";
import { Alert, Badge, Card, CardHeader, Meter, PageHeader } from "../components/ui";
import { CompareSlider } from "../components/CompareSlider";

const EXAMPLE_LABELS: Record<string, string> = {
  "reposted_copy_of_known_image.jpg": "Re-posted copy",
  "edited_photo_with_pasted_area.jpg": "Edited photo",
  "unedited_photo.jpg": "Unedited photo",
};

export function ImagePage() {
  const [examples, setExamples] = useState<string[]>([]);
  const [result, setResult] = useState<ImageResult | null>(null);
  const [name, setName] = useState<string>("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [drag, setDrag] = useState(false);
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => { api.examples().then(setExamples).catch(() => setExamples([])); }, []);

  const check = useCallback(async (file: Blob, label: string) => {
    if (file.size > 8 * 1024 * 1024) { setError("Image larger than 8 MB"); return; }
    setLoading(true); setError(null); setName(label);
    try { setResult(await api.image(file, label)); }
    catch (e) { setError(e instanceof Error ? e.message : "Upload failed"); setResult(null); }
    finally { setLoading(false); }
  }, []);

  const loadExample = async (ex: string) => {
    const blob = await (await fetch(api.exampleUrl(ex))).blob();
    check(blob, ex);
  };

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault(); setDrag(false);
    const f = e.dataTransfer.files?.[0];
    if (f) check(f, f.name);
  };

  const match = result?.matches[0];

  return (
    <>
      <PageHeader title="Image forensics" description="Many false posts reuse an old photo with a new caption, or paste in an edited area. Upload a photo to check both." />

      <div className="grid gap-6 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
        <div className="space-y-6">
          <Card>
            <div
              onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)} onDrop={onDrop}
              onClick={() => input.current?.click()} role="button" tabIndex={0}
              onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") input.current?.click(); }}
              className={cn(
                "m-2 grid cursor-pointer place-items-center rounded-lg border-2 border-dashed px-6 py-12 text-center transition",
                drag ? "border-brand-500 bg-brand-50/60 dark:bg-brand-700/10" : "border-zinc-200 hover:border-zinc-300 hover:bg-zinc-50 dark:border-zinc-700 dark:hover:bg-zinc-800/40",
              )}
            >
              <span className="mb-4 grid size-12 place-items-center rounded-xl bg-white shadow-sm ring-1 ring-zinc-200 dark:bg-zinc-800 dark:ring-zinc-700">
                {loading ? <LoaderCircle className="size-5 animate-spin text-brand-600" /> : <Upload className="size-5 text-zinc-600 dark:text-zinc-300" />}
              </span>
              <p className="text-sm font-medium">{loading ? "Analyzing…" : <><span className="text-brand-600 dark:text-blue-400">Click to upload</span> or drag and drop</>}</p>
              <p className="mt-1 text-xs text-zinc-500">JPG, PNG or WEBP · up to 8 MB</p>
              <input ref={input} type="file" accept="image/jpeg,image/png,image/webp" className="sr-only"
                onChange={(e) => { const f = e.target.files?.[0]; if (f) check(f, f.name); e.target.value = ""; }} />
            </div>
          </Card>

          {examples.length > 0 && (
            <Card>
              <CardHeader icon={<ImageUp />} title="Example photos" description="Synthetic test images included in the repository" />
              <div className="grid grid-cols-3 gap-3 p-4">
                {examples.map((ex) => (
                  <button key={ex} onClick={() => loadExample(ex)} className={cn("group overflow-hidden rounded-lg border text-left transition hover:border-brand-500", name === ex ? "border-brand-500 ring-2 ring-brand-500/20" : "border-zinc-200 dark:border-zinc-700")}>
                    <img src={api.exampleUrl(ex)} alt="" className="aspect-[4/3] w-full object-cover" />
                    <span className="block truncate px-2 py-1.5 text-xs font-medium text-zinc-600 dark:text-zinc-300">{EXAMPLE_LABELS[ex] ?? ex}</span>
                  </button>
                ))}
              </div>
            </Card>
          )}

          <Card className="p-5 text-sm text-zinc-600 dark:text-zinc-400">
            <p className="mb-3 font-semibold text-zinc-900 dark:text-zinc-100">How the checks work</p>
            <p className="mb-2"><span className="font-medium text-zinc-800 dark:text-zinc-200">Perceptual hash.</span> A 64-bit fingerprint of the photo's overall structure (grey 32×32 → DCT → 8×8 low frequencies). It survives resizing and re-compression. 10 or fewer differing bits means the same photo.</p>
            <p><span className="font-medium text-zinc-800 dark:text-zinc-200">Error Level Analysis.</span> The photo is re-saved and compared with itself. Pasted regions often re-compress differently and appear as a sharp outline or a block.</p>
          </Card>
        </div>

        <div className="space-y-6" aria-live="polite">
          {error && <Alert tone="error" title="Could not check this image">{error}</Alert>}
          {!result && !error && (
            <Card className="grid min-h-[420px] place-items-center border-dashed p-10 text-center">
              <div className="max-w-xs">
                <div className="mx-auto mb-5 grid size-14 place-items-center rounded-2xl bg-brand-50 text-brand-600 dark:bg-brand-700/20 dark:text-blue-300"><Microscope className="size-6" /></div>
                <h2 className="text-base font-semibold">No photo checked yet</h2>
                <p className="mt-1.5 text-sm text-zinc-500">Upload a photo or try one of the examples.</p>
              </div>
            </Card>
          )}
          {result && (
            <>
              <Card>
                <CardHeader icon={<Fingerprint />} title="Known image match" description={`Compared with ${result.known_images} photo${result.known_images === 1 ? "" : "s"} already proven fake or misused`} />
                <div className="flex flex-col gap-4 p-5 sm:flex-row sm:items-center">
                  {match ? (
                    <div className="flex flex-1 items-start gap-3">
                      <ShieldAlert className="mt-0.5 size-5 shrink-0 text-red-500" />
                      <div><p className="font-semibold">Matches a known fake image</p><p className="text-sm text-zinc-500">{match.name} · {match.distance} of 64 bits differ</p></div>
                    </div>
                  ) : (
                    <div className="flex flex-1 items-start gap-3">
                      <CircleCheck className="mt-0.5 size-5 shrink-0 text-emerald-500" />
                      <div><p className="font-semibold">No match found</p><p className="text-sm text-zinc-500">Not one of the known fake images. It may still be misleading.</p></div>
                    </div>
                  )}
                  <div className="w-full sm:w-56">
                    <div className="mb-1 flex justify-between text-xs text-zinc-500"><span>Similarity</span><span className="tabular-nums">{match ? `${64 - match.distance}/64 bits` : "below threshold"}</span></div>
                    <Meter value={match ? (64 - match.distance) / 64 : 0} tone={match ? "red" : "zinc"} />
                  </div>
                </div>
                <div className="border-t border-zinc-100 px-5 py-3 text-xs text-zinc-500 dark:border-zinc-800">Fingerprint <code className="rounded bg-zinc-100 px-1.5 py-0.5 font-mono text-zinc-700 dark:bg-zinc-800 dark:text-zinc-300">{result.phash}</code> · {result.width}×{result.height}px</div>
              </Card>

              <Card>
                <CardHeader icon={<Microscope />} title="Error Level Analysis" description="Drag the handle to compare the photo with its compression heatmap" action={<Badge>score {result.ela_score}</Badge>} />
                <div className="p-5">
                  <CompareSlider before={result.preview_image} after={result.ela_image} labels={["Original", "ELA heatmap"]} />
                  <p className="mt-4 flex items-start gap-2 text-xs text-zinc-500"><Info className="mt-px size-3.5 shrink-0" />Look for a sharp rectangle or a region brighter or darker than its surroundings. Text, edges and screenshots also glow, so ELA is a hint for a person, never proof.</p>
                </div>
              </Card>
            </>
          )}
        </div>
      </div>
    </>
  );
}
