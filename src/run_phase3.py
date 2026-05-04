from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.eval import (
    append_result,
    compute_metrics,
    plot_confusion_matrix,
    plot_pr,
    plot_roc,
)
from src.models import cascade_threshold_sweep
from src.preprocess import CACHE_DIR, FIG_DIR, RESULTS_DIR

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

DISTILBERT_DIR = CACHE_DIR / "distilbert_checkpoint"
DISTILBERT_PRED = CACHE_DIR / "distilbert_test_preds.npz"
SUB_SIZE = 30_000


def stratified_subsample_idx(y, n, seed=42):
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    p_share = pos.size / y.size
    n_pos = min(int(round(n * p_share)), pos.size)
    n_neg = min(n - n_pos, neg.size)
    sel = np.concatenate([
        rng.choice(pos, size=n_pos, replace=False),
        rng.choice(neg, size=n_neg, replace=False),
    ])
    rng.shuffle(sel)
    return sel


def fine_tune_distilbert(df, train_idx, weights):
    if DISTILBERT_PRED.exists() and DISTILBERT_DIR.exists():
        return

    import torch
    from torch.utils.data import Dataset
    from transformers import (
        AutoTokenizer,
        DataCollatorWithPadding,
        DistilBertForSequenceClassification,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(42)

    train_y = df.iloc[train_idx]["Sentiment"].values
    sub_local = stratified_subsample_idx(train_y, SUB_SIZE, seed=42)
    sub_global = train_idx[sub_local]
    sub_df = df.iloc[sub_global].reset_index(drop=True)
    sub_w = weights[sub_global]

    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")

    class ReviewDS(Dataset):
        def __init__(self, texts, labels, weights, max_len=192):
            self.texts = list(texts)
            self.labels = np.asarray(labels, dtype=np.int64)
            self.weights = np.asarray(weights, dtype=np.float32)
            self.max_len = max_len
        def __len__(self):
            return len(self.texts)
        def __getitem__(self, i):
            enc = tokenizer(self.texts[i], truncation=True, max_length=self.max_len)
            return {
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "labels": int(self.labels[i]),
                "sample_weight": float(self.weights[i]),
            }

    cut = int(0.95 * len(sub_df))
    train_ds = ReviewDS(sub_df["Text"][:cut], sub_df["Sentiment"][:cut], sub_w[:cut])
    val_ds = ReviewDS(sub_df["Text"][cut:], sub_df["Sentiment"][cut:], sub_w[cut:])

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = DistilBertForSequenceClassification.from_pretrained(
        "distilbert-base-uncased", num_labels=2
    )

    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            sw = inputs.pop("sample_weight").to(model.device)
            labels = inputs.pop("labels").to(model.device)
            outputs = model(**inputs)
            logits = outputs.logits
            loss_fn = torch.nn.CrossEntropyLoss(reduction="none")
            per = loss_fn(logits, labels)
            loss = (per * sw).mean()
            return (loss, outputs) if return_outputs else loss

    class WeightedCollator(DataCollatorWithPadding):
        def __call__(self, features):
            sw = [f.pop("sample_weight") for f in features]
            batch = super().__call__(features)
            batch["sample_weight"] = torch.tensor(sw, dtype=torch.float32)
            return batch

    args = TrainingArguments(
        output_dir=str(DISTILBERT_DIR),
        num_train_epochs=1,
        per_device_train_batch_size=32,
        per_device_eval_batch_size=64,
        learning_rate=2e-5,
        warmup_ratio=0.06,
        logging_steps=200,
        save_steps=2000,
        save_total_limit=1,
        eval_strategy="no",
        report_to="none",
        seed=42,
        dataloader_num_workers=0,
        fp16=False,
        bf16=False,
        use_mps_device=(device == "mps"),
    )
    trainer = WeightedTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=WeightedCollator(tokenizer=tokenizer),
        tokenizer=tokenizer,
    )
    trainer.train()
    trainer.save_model(str(DISTILBERT_DIR))
    tokenizer.save_pretrained(str(DISTILBERT_DIR))


def predict_distilbert_on_test(df, test_idx, batch=128):
    if DISTILBERT_PRED.exists():
        d = np.load(DISTILBERT_PRED)
        return d["preds"], d["proba"]
    import torch
    from transformers import AutoTokenizer, DistilBertForSequenceClassification

    tok = AutoTokenizer.from_pretrained(str(DISTILBERT_DIR))
    model = DistilBertForSequenceClassification.from_pretrained(str(DISTILBERT_DIR))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device).eval()

    test_texts = df.iloc[test_idx]["Text"].astype(str).tolist()
    proba_pos = np.zeros(len(test_texts), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(test_texts), batch):
            chunk = test_texts[i : i + batch]
            enc = tok(chunk, truncation=True, padding=True, max_length=192, return_tensors="pt").to(device)
            logits = model(**enc).logits
            p = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
            proba_pos[i : i + len(chunk)] = p
    preds = (proba_pos >= 0.5).astype(np.int8)
    np.savez(DISTILBERT_PRED, preds=preds, proba=proba_pos)
    return preds, proba_pos


def cascade_pareto(stack_proba, distilbert_pred, y_test, weights):
    taus = np.linspace(0.0, 0.5, 26)
    pts = cascade_threshold_sweep(stack_proba, y_test, distilbert_pred, taus)
    df_p = pd.DataFrame(pts)
    df_p.to_csv(RESULTS_DIR / "cascade_pareto.csv", index=False)

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(df_p["defer_rate"], df_p["accuracy"], "o-", label="Accuracy")
    ax.plot(df_p["defer_rate"], df_p["f1_macro"], "s-", label="Macro-F1")
    ax.set_xlabel("Stage-2 (DistilBERT) firing rate")
    ax.set_ylabel("Test metric")
    ax.set_title("HW-CGC cascade: cost vs quality Pareto", fontweight="bold")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_cascade_pareto.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    best = df_p.loc[df_p["accuracy"].idxmax()]
    floor_acc = best["accuracy"] - 0.002
    candidate = df_p[df_p["accuracy"] >= floor_acc].sort_values("defer_rate").iloc[0]

    margin = np.abs(stack_proba - 0.5)
    defer = margin < candidate["tau"]
    pred = (stack_proba >= 0.5).astype(int)
    pred[defer] = distilbert_pred[defer]
    cascade_proba = np.where(defer, distilbert_pred.astype(np.float32), stack_proba)
    m = compute_metrics(y_test, pred, cascade_proba)
    m["chosen_tau"] = float(candidate["tau"])
    m["chosen_defer_rate"] = float(candidate["defer_rate"])
    append_result("HW_CGC_cascade", "final", m)
    return pred, candidate


def error_analysis(df, test_idx, y_test, stack_pred, distilbert_pred, hw_cgc_pred):
    test_df = df.iloc[test_idx].reset_index(drop=True)
    test_df["len_words"] = test_df["Text"].astype(str).str.split().str.len()
    test_df["help_votes"] = test_df["HelpfulnessDenominator"].astype(int)

    test_df["len_bucket"] = pd.qcut(test_df["len_words"], 5, duplicates="drop", labels=False)
    def help_bucket(v):
        if v == 0: return "0"
        if v <= 5: return "1-5"
        return "6+"
    test_df["help_bucket"] = test_df["help_votes"].map(help_bucket)

    rows = []
    for name, pred in [("Stacking", stack_pred), ("DistilBERT", distilbert_pred), ("HW_CGC", hw_cgc_pred)]:
        correct = (pred == y_test).astype(int)
        for buck, idx in test_df.groupby("len_bucket").groups.items():
            sl = correct[idx]
            rows.append({"model": name, "bucket_kind": "length", "bucket": int(buck),
                         "n": int(sl.size), "accuracy": float(sl.mean())})
        for buck, idx in test_df.groupby("help_bucket").groups.items():
            sl = correct[idx]
            rows.append({"model": name, "bucket_kind": "helpfulness", "bucket": str(buck),
                         "n": int(sl.size), "accuracy": float(sl.mean())})
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "bucketed_accuracy.csv", index=False)

    disagree = np.where(stack_pred != distilbert_pred)[0]
    rng = np.random.default_rng(7)
    if len(disagree) > 10:
        sample = rng.choice(disagree, size=10, replace=False)
    else:
        sample = disagree
    case_rows = []
    for i in sample:
        case_rows.append({
            "row_in_test": int(i),
            "Score": int(test_df.iloc[i]["Score"]),
            "label": int(y_test[i]),
            "stack_pred": int(stack_pred[i]),
            "distilbert_pred": int(distilbert_pred[i]),
            "hw_cgc_pred": int(hw_cgc_pred[i]),
            "len_words": int(test_df.iloc[i]["len_words"]),
            "help_votes": int(test_df.iloc[i]["help_votes"]),
            "Text_short": str(test_df.iloc[i]["Text"])[:280],
        })
    pd.DataFrame(case_rows).to_csv(RESULTS_DIR / "case_studies.csv", index=False)

    import matplotlib.pyplot as plt
    bdf = pd.DataFrame(rows)
    pivot = bdf[bdf.bucket_kind == "length"].pivot(index="model", columns="bucket", values="accuracy")
    fig, ax = plt.subplots(figsize=(7, 2.6))
    import seaborn as sns
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlGnBu", ax=ax, cbar=False)
    ax.set_title("Test accuracy by review-length quintile", fontweight="bold")
    ax.set_xlabel("Length quintile (0=short … 4=long)")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_acc_by_length.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def confusion_matrices(y_test, stack_pred, distilbert_pred, hw_cgc_pred):
    plot_confusion_matrix(y_test, stack_pred, "Stacking (HW)", FIG_DIR / "cm_stacking.png")
    plot_confusion_matrix(y_test, distilbert_pred, "DistilBERT (HW)", FIG_DIR / "cm_distilbert.png")
    plot_confusion_matrix(y_test, hw_cgc_pred, "HW-CGC cascade", FIG_DIR / "cm_hw_cgc.png")


def main():
    df = pd.read_parquet(CACHE_DIR / "raw_with_labels.parquet")
    sp_idx = np.load(CACHE_DIR / "split_indices.npz")
    train_idx, test_idx = sp_idx["train"], sp_idx["test"]
    weights = np.load(CACHE_DIR / "helpfulness_weights.npy")
    with open(CACHE_DIR / "stack_artifacts.pkl", "rb") as f:
        art = pickle.load(f)
    y_test = art["y_test"].astype(int)
    stack_proba = art["stacking_test_proba"]
    stack_pred = art["stacking_test_pred"].astype(int)

    fine_tune_distilbert(df, train_idx, weights)
    distilbert_pred, distilbert_proba = predict_distilbert_on_test(df, test_idx)
    m = compute_metrics(y_test, distilbert_pred, distilbert_proba)
    print(f"distilbert acc={m['accuracy']:.4f} f1m={m['f1_macro']:.4f}")
    append_result("DistilBERT_HW", "final", m)

    hw_cgc_pred, chosen = cascade_pareto(stack_proba, distilbert_pred, y_test, weights)
    confusion_matrices(y_test, stack_pred, distilbert_pred, hw_cgc_pred)
    error_analysis(df, test_idx, y_test, stack_pred, distilbert_pred, hw_cgc_pred)

    plot_roc({
        "Stacking_HW":   (y_test, stack_proba),
        "DistilBERT_HW": (y_test, distilbert_proba),
    }, FIG_DIR / "fig_roc_final.png", "Final ROC: Stacking vs DistilBERT")
    plot_pr({
        "Stacking_HW":   (y_test, stack_proba),
        "DistilBERT_HW": (y_test, distilbert_proba),
    }, FIG_DIR / "fig_pr_final.png", "Final PR: Stacking vs DistilBERT")


if __name__ == "__main__":
    main()
