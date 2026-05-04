from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.preprocess import (
    CACHE_DIR,
    handcrafted_features,
    helpfulness_weights,
    load_reviews_dedup,
    make_split,
    preprocess_text,
    vader_features,
)


def step_load_and_split():
    out_parquet = CACHE_DIR / "raw_with_labels.parquet"
    out_split = CACHE_DIR / "split_indices.npz"
    out_weights = CACHE_DIR / "helpfulness_weights.npy"
    if out_parquet.exists() and out_split.exists() and out_weights.exists():
        df = pd.read_parquet(out_parquet)
        sp_idx = np.load(out_split)
        return df, sp_idx["train"], sp_idx["test"], np.load(out_weights)

    df = load_reviews_dedup()
    df = df[["Id", "ProductId", "UserId", "HelpfulnessNumerator",
             "HelpfulnessDenominator", "Score", "Summary", "Text", "Sentiment"]].reset_index(drop=True)
    df.to_parquet(out_parquet, index=False)
    train_idx, test_idx = make_split(df)
    np.savez(out_split, train=train_idx, test=test_idx)
    weights = helpfulness_weights(df)
    np.save(out_weights, weights)
    return df, train_idx, test_idx, weights


def step_preprocess(df):
    out = CACHE_DIR / "processed_text.parquet"
    if out.exists():
        return pd.read_parquet(out)["processed"].tolist()
    from tqdm import tqdm
    proc = []
    for t in tqdm(df["Text"].astype(str).values, desc="preprocess"):
        proc.append(preprocess_text(t))
    pd.DataFrame({"processed": proc}).to_parquet(out, index=False)
    return proc


def step_tfidf(proc, train_idx, test_idx):
    out_train =CACHE_DIR / "tfidf_train.npz"
    out_test= CACHE_DIR / "tfidf_test.npz"
    out_vec =CACHE_DIR / "tfidf_vectorizer.pkl"
    if out_train.exists() and out_test.exists() and out_vec.exists():
        return sp.load_npz(out_train), sp.load_npz(out_test), pickle.load(open(out_vec, "rb"))
    from sklearn.feature_extraction.text import TfidfVectorizer
    proc_arr = np.asarray(proc, dtype=object)
    train_texts = proc_arr[train_idx]
    test_texts =proc_arr[test_idx]

    word_vec =TfidfVectorizer(max_features=5000, min_df=5, max_df=0.95, ngram_range=(1, 2))
    Xw_train = word_vec.fit_transform(train_texts)
    Xw_test =word_vec.transform(test_texts)

    char_vec = TfidfVectorizer(max_features=5000, min_df=5, max_df=0.95,
                                analyzer="char_wb", ngram_range=(3, 5))
    Xc_train =char_vec.fit_transform(train_texts)
    Xc_test =char_vec.transform(test_texts)

    X_train =sp.hstack([Xw_train, Xc_train], format="csr")
    X_test= sp.hstack([Xw_test, Xc_test], format="csr")
    sp.save_npz(out_train, X_train)
    sp.save_npz(out_test, X_test)
    with open(out_vec, "wb") as f:
        pickle.dump({"word": word_vec, "char": char_vec}, f)
    return X_train, X_test, {"word": word_vec, "char": char_vec}


def step_sbert(df):
    out = CACHE_DIR / "sbert_embeddings.npy"
    if out.exists():
        return np.load(out, mmap_mode="r")
    import torch
    from sentence_transformers import SentenceTransformer

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    model.max_seq_length = 256

    texts =df["Text"].astype(str).tolist()
    emb = model.encode(
        texts,
        batch_size=128,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)
    np.save(out, emb)
    return np.load(out, mmap_mode="r")


def step_handcrafted(df):
    out =CACHE_DIR / "handcrafted.parquet"
    if out.exists():
        return pd.read_parquet(out)
    hand= handcrafted_features(df)
    vader =vader_features(df["Text"].values)
    out_df = pd.concat([hand.reset_index(drop=True), vader.reset_index(drop=True)], axis=1)
    out_df.to_parquet(out, index=False)
    return out_df


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df, train_idx, test_idx, weights = step_load_and_split()
    proc = step_preprocess(df)
    X_train, X_test, vecs = step_tfidf(proc, train_idx, test_idx)
    sbert= step_sbert(df)
    hand =step_handcrafted(df)
    print(f"done. rows={len(df):,} train={len(train_idx):,} test={len(test_idx):,} tfidf_dim={X_train.shape[1]} sbert_dim={sbert.shape[1]} hand_dim={hand.shape[1]}")


if __name__ == "__main__":
    main()
