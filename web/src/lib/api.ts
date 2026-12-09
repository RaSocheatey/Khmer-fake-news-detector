// Typed client for the FastAPI backend (src/khmer_fakenews/api.py).

export type ModelId = "khmer" | "liar2";
export type Risk = "high" | "medium" | "low";

export interface Metrics {
  f1: number; macro_f1: number; precision: number; recall: number;
  accuracy: number; roc_auc?: number; pr_auc?: number;
}

export interface ModelCard {
  id: ModelId; label: string; language: string; available: boolean; error?: string | null;
  model_name?: string; threshold?: number; trained_at?: string; demo_data?: boolean;
  metrics?: Metrics; version?: string;
}

export interface Match {
  claim: string; verdict: string; link: string; origin: string; similarity: number; same_story: boolean;
}

export interface Analysis {
  model: ModelId; model_name: string; demo_data: boolean;
  probability: number; risk: Risk; is_fake: boolean; threshold: number;
  risk_levels: { high: number; medium: number };
  tokens: { text: string; impact: number }[];
  top_words: { text: string; share: number }[];
  signals: Record<string, number>;
  matches: Match[];
  latency_ms: number;
}

export interface ImageResult {
  width: number; height: number; phash: string;
  matches: { name: string; distance: number }[];
  max_distance: number; known_images: number;
  ela_score: number; ela_image: string; preview_image: string;
}

export interface Health { status: string; version: string; models: ModelId[]; known_claims: number; known_images: number }

export interface ComparisonRow {
  model: string; kind: "baseline" | "model"; threshold: number | null;
  params?: Record<string, number>; valid: Metrics | null; test: Metrics;
  test_ci95?: { macro_f1: [number, number]; roc_auc: [number, number] };
}

export interface BenchmarkReport {
  dataset: string; trained_at: string; version: string;
  rows: { train: number; valid: number; test: number };
  fake_share_train: number; selected_model: string; threshold: number;
  params: Record<string, number>;
  confusion: { tn: number; fp: number; fn: number; tp: number };
  roc_curve: [number, number][];
  comparison: ComparisonRow[];
  leakage: {
    own_rating_in_history_rate: number; text_only: Metrics;
    text_plus_leaky_history: Metrics; text_plus_corrected_history: Metrics;
  };
  by_context: { context: string; rows: number; fake_share: number; accuracy: number; macro_f1: number; roc_auc: number }[];
  drift: {
    train_period: string; test_period: string; fake_share_train_period: number;
    fake_share_test_period: number; same_period_random_split: Metrics; future_period: Metrics; rows_future: number;
  };
  top_fake_words: string[]; top_real_words: string[];
}

export interface KhmerReport {
  trained_at: string; demo_data: boolean;
  rows: { total: number; fake: number; real: number; test: number };
  best_model: string; threshold: number; test: Metrics;
}

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, init);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch { /* keep statusText */ }
    throw new ApiError(res.status, detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<Health>("/api/health"),
  models: () => request<ModelCard[]>("/api/models"),
  analyze: (text: string, model: ModelId) =>
    request<Analysis>("/api/analyze", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, model }),
    }),
  image: (file: Blob, name = "upload.jpg") => {
    const body = new FormData();
    body.append("file", file, name);
    return request<ImageResult>("/api/image", { method: "POST", body });
  },
  examples: () => request<string[]>("/api/examples"),
  exampleUrl: (name: string) => `/api/examples/${encodeURIComponent(name)}`,
  benchmark: () => request<BenchmarkReport>("/api/reports/benchmark"),
  khmer: () => request<KhmerReport>("/api/reports/khmer"),
};
