"""OPTIONAL deep-learning baseline: fine-tune XLM-RoBERTa on your labelled posts.

XLM-RoBERTa was pre-trained on 100 languages including Khmer, so it starts
with knowledge of the language. It needs a GPU; use the Colab notebook
notebooks/04_xlmr_finetune_colab.ipynb (free T4 GPU).

    pip install -e ".[dl]"
    python -m khmer_fakenews.modeling.transformer --epochs 4

It uses the SAME train/test split (same seed) as the classic models, so the
numbers are directly comparable in your report.

Note: written for transformers>=4.44; not run in the project's CI (no GPU).
Expect it to need real data. 40 demo posts are far too few for deep learning.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import load_config
from .evaluate import best_threshold, scores


def main(model_name: str = "xlm-roberta-base", epochs: int = 4, lr: float = 2e-5,
         batch: int = 16, max_len: int = 128) -> dict:
    import torch
    from datasets import Dataset
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
    )

    cfg = load_config()
    seed = cfg["seed"]
    df = pd.read_csv(cfg.path("dataset"))
    df["text"] = df["text"].astype(str)
    train_df, test_df = train_test_split(df, test_size=cfg["training"]["test_size"],
                                         stratify=df["label"], random_state=seed)
    train_df, val_df = train_test_split(train_df, test_size=0.15, stratify=train_df["label"],
                                        random_state=seed)

    tok = AutoTokenizer.from_pretrained(model_name)

    def encode(d: pd.DataFrame) -> Dataset:
        ds = Dataset.from_pandas(d[["text", "label"]].reset_index(drop=True))
        return ds.map(lambda b: tok(b["text"], truncation=True, max_length=max_len,
                                    padding="max_length"), batched=True)

    # class weights: fake posts are the minority
    counts = np.bincount(train_df["label"], minlength=2)
    weights = torch.tensor(len(train_df) / (2 * counts), dtype=torch.float)

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            out = model(**inputs)
            loss = torch.nn.functional.cross_entropy(
                out.logits, labels, weight=weights.to(out.logits.device))
            return (loss, out) if return_outputs else loss

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    out_dir = cfg.path("models_dir") / "xlmr"
    args = TrainingArguments(
        output_dir=str(out_dir), num_train_epochs=epochs, learning_rate=lr,
        per_device_train_batch_size=batch, per_device_eval_batch_size=batch * 2,
        eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="eval_loss", weight_decay=0.01, warmup_ratio=0.1,
        seed=seed, report_to="none", fp16=torch.cuda.is_available(),
    )
    trainer = WeightedTrainer(model=model, args=args, train_dataset=encode(train_df),
                              eval_dataset=encode(val_df))
    trainer.train()

    def proba(d: pd.DataFrame) -> np.ndarray:
        logits = trainer.predict(encode(d)).predictions
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return (e / e.sum(axis=1, keepdims=True))[:, 1]

    thr = best_threshold(val_df["label"].to_numpy(), proba(val_df))
    result = {"model": model_name, "threshold": thr,
              "test": scores(test_df["label"].to_numpy(), proba(test_df), thr)}
    trainer.save_model(str(out_dir / "best"))
    tok.save_pretrained(str(out_dir / "best"))
    (cfg.path("reports_dir") / "metrics_xlmr.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="xlm-roberta-base")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    main(a.model, a.epochs, a.lr, a.batch)
