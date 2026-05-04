from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.eval import (
    append_result,
    compute_metrics,
    disagreement_rate,
    plot_pr,
    plot_roc,
    q_statistic,
)
from src.models import baseline_factories, stack_learners
from src.preprocess import CACHE_DIR, FIG_DIR, RESULTS_DIR


HANDCRAFTED_NUMERIC_COLS = [
    "len_words", "len_chars", "excl_count", "q_count", "caps_ratio",
    "neg_count", "help_ratio", "help_votes",
    "vader_compound", "vader_pos", "vader_neu", "vader_neg",
]


def load_caches(train_subsample=50_000):
    df = pd.read_parquet(CACHE_DIR / "raw_with_labels.parquet")
    sp_idx = np.load(CACHE_DIR / "split_indices.npz")
    train_idx, test_idx = sp_idx["train"], sp_idx["test"]
    weights = np.load(CACHE_DIR / "helpfulness_weights.npy")
    X_tfidf_train = sp.load_npz(CACHE_DIR / "tfidf_train.npz")
    X_tfidf_test = sp.load_npz(CACHE_DIR / "tfidf_test.npz")
    sbert = np.load(CACHE_DIR / "sbert_embeddings.npy", mmap_mode="r")
    hand_full = pd.read_parquet(CACHE_DIR / "handcrafted.parquet")

    y_train_full = df.iloc[train_idx]["Sentiment"].values
    if train_subsample is not None and train_subsample < len(train_idx):
        sub = stratified_subsample(y_train_full, train_subsample, seed=42)
        train_idx = train_idx[sub]
        X_tfidf_train = X_tfidf_train[sub]

    return {
        "df": df,
        "train_idx": train_idx,
        "test_idx": test_idx,
        "weights": weights,
        "y_train": df.iloc[train_idx]["Sentiment"].values,
        "y_test": df.iloc[test_idx]["Sentiment"].values,
        "X_tfidf_train": X_tfidf_train,
        "X_tfidf_test": X_tfidf_test,
        "sbert": sbert,
        "hand_full": hand_full,
    }


def supports_sample_weight(name):
    return name in {"DecisionTree", "RandomForest", "AdaBoost",
                    "MultinomialNB", "LogisticRegression", "LinearSVC"}


def fit_predict(model, X_train, y_train, X_test, sample_weight=None):
    if sample_weight is not None:
        try:
            model.fit(X_train, y_train, sample_weight=sample_weight)
        except TypeError:
            model.fit(X_train, y_train)
    else:
        model.fit(X_train, y_train)
    pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        s = model.decision_function(X_test)
        proba = 1.0 / (1.0 + np.exp(-s))
    else:
        proba = pred.astype(float)
    return pred, proba


def evaluate_baselines(C, weights):
    factories = baseline_factories()
    y_train, y_test = C["y_train"], C["y_test"]

    knn_train_idx = stratified_subsample(y_train, 50_000, seed=42)
    knn_X_train_tfidf = C["X_tfidf_train"][knn_train_idx]
    knn_y_train = y_train[knn_train_idx]
    knn_w_train = weights[C["train_idx"]][knn_train_idx]

    train_w_full = weights[C["train_idx"]]

    rows = []
    for name, fac in factories.items():
        for variant in ("unweighted", "helpfulness_weighted"):
            t0 = time.time()
            model = fac()
            if name == "kNN":
                X_tr, y_tr, w_tr = knn_X_train_tfidf, knn_y_train, knn_w_train
            else:
                X_tr, y_tr, w_tr = C["X_tfidf_train"], y_train, train_w_full
            sw = w_tr if (variant == "helpfulness_weighted" and supports_sample_weight(name)) else None
            try:
                pred, proba = fit_predict(model, X_tr, y_tr, C["X_tfidf_test"], sample_weight=sw)
            except Exception as e:
                print(f"{name} {variant}: failed ({e})")
                continue
            m = compute_metrics(y_test, pred, proba)
            m["wall_seconds"] = round(time.time() - t0, 2)
            print(f"{name:22s} {variant:22s} acc={m['accuracy']:.4f} f1m={m['f1_macro']:.4f}")
            append_result(name, variant, m)
            rows.append((name, variant, pred, proba))
    return rows


def stratified_subsample(y, n, seed):
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    p_share = pos.size / y.size
    n_pos = int(round(n * p_share))
    n_neg = n - n_pos
    sel_pos = rng.choice(pos, size=min(n_pos, pos.size), replace=False)
    sel_neg = rng.choice(neg, size=min(n_neg, neg.size), replace=False)
    out = np.concatenate([sel_pos, sel_neg])
    rng.shuffle(out)
    return out


def build_handcrafted_view(C):
    hand_full = C["hand_full"]
    X_tr = hand_full.iloc[C["train_idx"]][HANDCRAFTED_NUMERIC_COLS].values.astype(np.float32)
    X_te = hand_full.iloc[C["test_idx"]][HANDCRAFTED_NUMERIC_COLS].values.astype(np.float32)
    return X_tr, X_te


def build_sbert_view(C):
    sbert = np.asarray(C["sbert"])
    return sbert[C["train_idx"]].astype(np.float32), sbert[C["test_idx"]].astype(np.float32)


def stacking_pipeline(C, weights):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    y_train = C["y_train"]
    y_test = C["y_test"]
    train_w = weights[C["train_idx"]]

    X_hand_train, X_hand_test = build_handcrafted_view(C)
    X_sbert_train, X_sbert_test = build_sbert_view(C)

    base_specs = {
        "tfidf_LR":  ("tfidf", "logreg"),
        "tfidf_NB":  ("tfidf", "mnb"),
        "hand_GB":   ("hand",  "gb"),
        "sbert_LR":  ("sbert", "logreg"),
    }

    def _new(kind):
        if kind == "logreg":
            return LogisticRegression(solver="saga", max_iter=2000, n_jobs=-1,
                                       class_weight="balanced", random_state=42)
        if kind == "mnb":
            from sklearn.naive_bayes import MultinomialNB
            return MultinomialNB()
        if kind == "gb":
            from sklearn.ensemble import GradientBoostingClassifier
            return GradientBoostingClassifier(n_estimators=200, max_depth=4, random_state=42)
        raise ValueError(kind)

    def _view_train(view):
        if view == "tfidf": return C["X_tfidf_train"]
        if view == "hand":  return X_hand_train
        if view == "sbert": return X_sbert_train
    def _view_test(view):
        if view == "tfidf": return C["X_tfidf_test"]
        if view == "hand":  return X_hand_test
        if view == "sbert": return X_sbert_test

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    n_train = len(y_train)
    oof = {name: np.zeros(n_train, dtype=np.float32) for name in base_specs}
    test_proba = {name: np.zeros(len(y_test), dtype=np.float32) for name in base_specs}

    for fold_idx, (tr, va) in enumerate(skf.split(np.zeros(n_train), y_train), 1):
        for name, (view, kind) in base_specs.items():
            model = _new(kind)
            X = _view_train(view)
            X_tr = X[tr]; X_va = X[va]
            y_tr = y_train[tr]; w_tr = train_w[tr]
            sw = w_tr if kind != "mnb" else None
            try:
                model.fit(X_tr, y_tr, sample_weight=sw)
            except TypeError:
                model.fit(X_tr, y_tr)
            if hasattr(model, "predict_proba"):
                p = model.predict_proba(X_va)[:, 1]
            else:
                s = model.decision_function(X_va)
                p = 1.0 / (1.0 + np.exp(-s))
            oof[name][va] = p

    base_models = {}
    for name, (view, kind) in base_specs.items():
        t0 = time.time()
        model = _new(kind)
        X_tr = _view_train(view)
        try:
            model.fit(X_tr, y_train, sample_weight=train_w if kind != "mnb" else None)
        except TypeError:
            model.fit(X_tr, y_train)
        base_models[name] = model
        if hasattr(model, "predict_proba"):
            p = model.predict_proba(_view_test(view))[:, 1]
        else:
            s = model.decision_function(_view_test(view))
            p = 1.0 / (1.0 + np.exp(-s))
        test_proba[name] = p.astype(np.float32)
        m = compute_metrics(y_test, (p >= 0.5).astype(int), p)
        m["wall_seconds"] = round(time.time() - t0, 2)
        append_result(f"base_{name}", "stack_view", m)

    names = list(base_specs.keys())
    Q = pd.DataFrame(index=names, columns=names, dtype=float)
    Disagree = pd.DataFrame(index=names, columns=names, dtype=float)
    for a in names:
        pa = (test_proba[a] >= 0.5).astype(int)
        for b in names:
            pb = (test_proba[b] >= 0.5).astype(int)
            Q.loc[a, b] = q_statistic(pa, pb, y_test)
            Disagree.loc[a, b] = disagreement_rate(pa, pb)
    Q.to_csv(RESULTS_DIR / "diversity_q.csv")
    Disagree.to_csv(RESULTS_DIR / "diversity_disagreement.csv")

    meta_X_train = np.column_stack([oof[n] for n in names])
    meta_X_test = np.column_stack([test_proba[n] for n in names])
    meta = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)
    meta.fit(meta_X_train, y_train, sample_weight=train_w)
    meta_pred = meta.predict(meta_X_test)
    meta_proba = meta.predict_proba(meta_X_test)[:, 1]
    m = compute_metrics(y_test, meta_pred, meta_proba)
    print(f"stacking_meta          acc={m['accuracy']:.4f} f1m={m['f1_macro']:.4f}")
    append_result("Stacking_HW_meta", "final", m)

    view_to_bases = {"tfidf": ["tfidf_LR", "tfidf_NB"],
                     "hand": ["hand_GB"],
                     "sbert": ["sbert_LR"]}
    ablation_rows = []
    for drop_view in ("tfidf", "hand", "sbert"):
        keep = [n for n in names if n not in view_to_bases[drop_view]]
        meta2 = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)
        Xtr = np.column_stack([oof[n] for n in keep])
        Xte = np.column_stack([test_proba[n] for n in keep])
        meta2.fit(Xtr, y_train, sample_weight=train_w)
        ppred = meta2.predict(Xte)
        pproba = meta2.predict_proba(Xte)[:, 1]
        mm = compute_metrics(y_test, ppred, pproba)
        append_result(f"Stacking_drop_{drop_view}", "ablation", mm)
        ablation_rows.append((drop_view, mm))

    artifacts = {
        "base_specs": base_specs,
        "oof_proba": oof,
        "test_proba": test_proba,
        "meta_coef": meta.coef_.tolist(),
        "meta_intercept": meta.intercept_.tolist(),
        "stacking_test_proba": meta_proba.astype(np.float32),
        "stacking_test_pred": meta_pred.astype(np.int8),
        "y_test": y_test.astype(np.int8),
        "names": names,
    }
    with open(CACHE_DIR / "stack_artifacts.pkl", "wb") as f:
        pickle.dump(artifacts, f)

    curves = {
        "Stacking_HW": (y_test, meta_proba),
        "tfidf_LR":     (y_test, test_proba["tfidf_LR"]),
        "sbert_LR":     (y_test, test_proba["sbert_LR"]),
    }
    plot_roc(curves, FIG_DIR / "fig_roc_stack.png", "ROC: Stacking vs base views")
    plot_pr(curves, FIG_DIR / "fig_pr_stack.png", "PR: Stacking vs base views")

    return artifacts


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    rcsv = RESULTS_DIR / "final_results.csv"
    if rcsv.exists():
        rcsv.unlink()

    C = load_caches()
    weights = C["weights"]
    evaluate_baselines(C, weights)
    stacking_pipeline(C, weights)


if __name__ == "__main__":
    main()
