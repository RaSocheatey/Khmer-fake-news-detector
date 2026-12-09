import {
  Binary, BookOpen, Brain, CodeXml, Database, ExternalLink, FileSearch, Fingerprint, Gauge,
  ListChecks, Scale, ScanText, ShieldCheck, SplitSquareHorizontal, Workflow,
} from "lucide-react";
import { Badge, Card, CardHeader, PageHeader } from "../components/ui";
import { REPO_URL } from "../components/Layout";

const PIPELINE = [
  { icon: ScanText, title: "Clean & segment", text: "Remove invisible zero-width characters (a leakage risk), normalise Khmer digits and links, and split Khmer into words with khmer-nltk." },
  { icon: Binary, title: "Turn text into numbers", text: "Word 1–2-gram TF-IDF, character 2–4-gram TF-IDF (robust to typos), and 9 interpretable style signals." },
  { icon: Brain, title: "Compare models", text: "Naive Bayes, Logistic Regression and Linear SVM, tuned on validation data and compared with majority and bag-of-words baselines." },
  { icon: Gauge, title: "Calibrate the decision", text: "The threshold is chosen on held-out predictions, never on the test set. Risk bands: ≥70% high, 40–70% medium." },
  { icon: SplitSquareHorizontal, title: "Explain", text: "Leave-one-word-out in log-odds: each word is removed to measure its effect, shown as red and green highlights." },
  { icon: FileSearch, title: "Find evidence", text: "Character n-gram cosine similarity against claims already rated false. A similarity of 40% or more usually means the same story." },
];

const SOURCES = [
  { name: "LIAR2", what: "22,962 claims rated by PolitiFact fact-checkers", license: "Apache-2.0", href: "https://huggingface.co/datasets/chengxuphd/liar2" },
  { name: "KhmerTimes-Summary", what: "Khmer-language news articles (real class)", license: "MIT", href: "https://huggingface.co/datasets/Zedthecodex/KhmerTimes-Summary" },
  { name: "Fact Crescendo Cambodia", what: "Fact-checked Cambodian claims and images", license: "Credited, research use", href: "https://cambodia.factcrescendo.com" },
  { name: "khmer-nltk", what: "Khmer word segmentation", license: "Apache-2.0", href: "https://github.com/VietHoang1512/khmer-nltk" },
];

export function MethodologyPage() {
  return (
    <>
      <PageHeader title="Methodology" description="How Sachak turns a post into a risk score, and the limits you should know before trusting it." />
      <div className="space-y-6">
        <Card>
          <CardHeader icon={<Workflow />} title="Text pipeline" description="Shared by the Khmer model and the English benchmark model" />
          <ol className="grid gap-px bg-zinc-100 sm:grid-cols-2 lg:grid-cols-3 dark:bg-zinc-800">
            {PIPELINE.map(({ icon: Icon, title, text }, i) => (
              <li key={title} className="bg-white p-5 dark:bg-zinc-900">
                <div className="mb-3 flex items-center gap-3">
                  <span className="grid size-9 place-items-center rounded-lg bg-brand-50 text-brand-600 dark:bg-brand-700/20 dark:text-blue-300"><Icon className="size-[18px]" /></span>
                  <span className="text-xs font-medium text-zinc-400">Step {i + 1}</span>
                </div>
                <h3 className="font-semibold tracking-tight">{title}</h3>
                <p className="mt-1 text-sm text-zinc-500 dark:text-zinc-400">{text}</p>
              </li>
            ))}
          </ol>
        </Card>

        <div className="grid gap-6 lg:grid-cols-2">
          <Card>
            <CardHeader icon={<Fingerprint />} title="Image forensics" />
            <div className="space-y-3 p-5 text-sm text-zinc-600 dark:text-zinc-400">
              <p><span className="font-medium text-zinc-900 dark:text-zinc-100">Perceptual hashing</span> finds recycled photos after resizing, re-compression, grayscale and small crops (≤ 2 of 64 bits changed in tests). Mirroring and rotation still defeat it, a documented limitation.</p>
              <p><span className="font-medium text-zinc-900 dark:text-zinc-100">Error Level Analysis</span> highlights regions that re-compress differently, a common trace of pasted edits.</p>
            </div>
          </Card>
          <Card>
            <CardHeader icon={<ListChecks />} title="Evaluation protocol" />
            <ul className="space-y-2 p-5 text-sm text-zinc-600 dark:text-zinc-400">
              {["Official train / validation / test splits; test scored once", "Macro-F1 and ROC-AUC (fake is the majority class)", "1,000-sample bootstrap 95% confidence intervals", "Leakage audit of every feature column", "Per-source and temporal drift analysis", "30 automated tests and CI on every push"].map((t) => (
                <li key={t} className="flex gap-2"><ShieldCheck className="mt-0.5 size-4 shrink-0 text-emerald-500" />{t}</li>
              ))}
            </ul>
          </Card>
        </div>

        <Card>
          <CardHeader icon={<Database />} title="Data sources" />
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <tbody>
                {SOURCES.map((s) => (
                  <tr key={s.name} className="border-b border-zinc-100 last:border-0 dark:border-zinc-800">
                    <td className="px-5 py-3 font-medium"><a href={s.href} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 hover:text-brand-600">{s.name}<ExternalLink className="size-3" /></a></td>
                    <td className="px-3 py-3 text-zinc-500">{s.what}</td>
                    <td className="px-5 py-3 text-right"><Badge>{s.license}</Badge></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>

        <Card className="border-amber-200 dark:border-amber-500/30">
          <CardHeader icon={<Scale />} title="Limitations and responsible use" />
          <ul className="grid gap-3 p-5 text-sm text-zinc-600 sm:grid-cols-2 dark:text-zinc-400">
            <li>A text model cannot know what is true. It learns what claims rated false usually look like, including topic and selection biases.</li>
            <li>It targets verifiable false factual claims. It must not be used to label opinions, satire or criticism.</li>
            <li>LIAR2 is English and US-political; its numbers do not transfer directly to Khmer social media.</li>
            <li>Outputs are hints for a human reviewer. Nothing is removed or blocked automatically.</li>
          </ul>
        </Card>

        <div className="flex flex-wrap gap-3">
          <a href={REPO_URL} target="_blank" rel="noreferrer" className="inline-flex h-10 items-center gap-2 rounded-lg bg-zinc-900 px-4 text-sm font-medium text-white hover:bg-zinc-800 dark:bg-white dark:text-zinc-900"><CodeXml className="size-4" />Source code</a>
          <a href="/docs" className="inline-flex h-10 items-center gap-2 rounded-lg border border-zinc-200 bg-white px-4 text-sm font-medium hover:bg-zinc-50 dark:border-zinc-700 dark:bg-zinc-900"><BookOpen className="size-4" />API reference</a>
        </div>
      </div>
    </>
  );
}
