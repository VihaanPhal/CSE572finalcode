from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42


def baseline_factories():
    return {
        "DecisionTree":   lambda: DecisionTreeClassifier(max_depth=30, class_weight="balanced", random_state=RANDOM_STATE),
        "RandomForest":   lambda: RandomForestClassifier(n_estimators=200, max_depth=30, n_jobs=-1, class_weight="balanced", random_state=RANDOM_STATE),
        "AdaBoost":       lambda: AdaBoostClassifier(n_estimators=100, random_state=RANDOM_STATE, algorithm="SAMME"),
        "LinearSVC":      lambda: CalibratedClassifierCV(LinearSVC(class_weight="balanced", random_state=RANDOM_STATE, dual="auto"), cv=3),
        "MultinomialNB":  lambda: MultinomialNB(),
        "LogisticRegression": lambda: LogisticRegression(solver="saga", max_iter=2000, n_jobs=-1, class_weight="balanced", random_state=RANDOM_STATE),
        "kNN":            lambda: KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    }


def stack_learners():
    return {
        "tfidf_LR":   lambda: LogisticRegression(solver="saga", max_iter=2000, n_jobs=-1, class_weight="balanced", random_state=RANDOM_STATE),
        "tfidf_NB":   lambda: MultinomialNB(),
        "hand_GB":    lambda: GradientBoostingClassifier(n_estimators=200, max_depth=4, random_state=RANDOM_STATE),
        "sbert_LR":   lambda: LogisticRegression(solver="lbfgs", max_iter=2000, n_jobs=-1, class_weight="balanced", random_state=RANDOM_STATE),
    }


def cascade_predict(p_stage1, stage2_predict_fn, gate_idx):
    pred = (p_stage1 >= 0.5).astype(int)
    if gate_idx.any():
        pred[gate_idx] = stage2_predict_fn(np.where(gate_idx)[0])
    return pred


def cascade_threshold_sweep(p_stage1, y_true, stage2_pred, taus):
    margin = np.abs(p_stage1 - 0.5)
    base_pred = (p_stage1 >= 0.5).astype(int)
    out = []
    for tau in taus:
        defer = margin < tau
        pred = base_pred.copy()
        pred[defer] = stage2_pred[defer]
        out.append({
            "tau": float(tau),
            "defer_rate": float(defer.mean()),
            "accuracy": float((pred == y_true).mean()),
            "f1_macro": _f1_macro(y_true, pred),
        })
    return out


def _f1_macro(y_true, y_pred):
    from sklearn.metrics import f1_score
    return float(f1_score(y_true, y_pred, average="macro"))
