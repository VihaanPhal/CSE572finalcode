from __future__ import annotations

import hashlib
import re
from pathlib import Path

import nltk
import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split

PROJECT_ROOT =Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR =DATA_DIR / "cache"
RESULTS_DIR =DATA_DIR / "results"
FIG_DIR =RESULTS_DIR / "figures"
RAW_CSV =DATA_DIR / "Reviews.csv"

RANDOM_STATE = 42

FOOD_LEX = {
    "stale": -2.5, "fresh": 1.8, "bland": -1.6, "rancid": -3.0, "moldy": -3.0,
    "mushy": -1.7, "savory": 1.6, "tasty": 2.0, "yummy": 2.2, "delicious": 2.5,
    "disgusting": -3.0, "inedible": -3.0, "scrumptious": 2.4, "flavorful": 1.8,
    "overpriced": -1.5, "watery": -1.2, "burnt": -1.6, "crisp": 1.2,
    "addictive": 1.6, "expired": -2.6,
}


def ensure_nltk():
    for pkg in ["punkt", "stopwords", "wordnet", "punkt_tab"]:
        try:
            nltk.data.find(f"tokenizers/{pkg}" if "punkt" in pkg else f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)


_STOPWORDS =None
_LEMMATIZER= None


def _get_stopwords():
    global _STOPWORDS
    if _STOPWORDS is None:
        ensure_nltk()
        _STOPWORDS = set(stopwords.words("english"))
    return _STOPWORDS


def _get_lemmatizer():
    global _LEMMATIZER
    if _LEMMATIZER is None:
        ensure_nltk()
        _LEMMATIZER = WordNetLemmatizer()
    return _LEMMATIZER


def preprocess_text(text):
    if pd.isna(text):
        return ""
    text= str(text)
    text =re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    text = text.lower()
    tokens = word_tokenize(text)
    sw= _get_stopwords()
    lem = _get_lemmatizer()
    tokens = [lem.lemmatize(t) for t in tokens if t not in sw and len(t) > 2]
    return " ".join(tokens)


def load_reviews_dedup():
    df = pd.read_csv(RAW_CSV)
    initial = len(df)
    df = df[df[ "Score"] != 3].copy()
    after_neutral = len(df)
    df["text_hash"] = df["Text"].astype(str).map(
        lambda s: hashlib.md5(s.encode("utf-8", errors="replace")).hexdigest()
    )
    df = df.drop_duplicates(subset="text_hash", keep="first").reset_index(drop=True)
    after_dedup = len(df)
    df["Sentiment"] = (df["Score"] >= 4).astype(int)
    df = df.drop(columns=["text_hash"])
    print(f"raw={initial:,} after_neutral={after_neutral:,} after_dedup={after_dedup:,} pos%={df.Sentiment.mean()*100:.1f}")
    return df


def make_split(df, test_size=0.20):
    idx = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        idx,
        test_size=test_size,
        stratify=df["Sentiment"].values,
        random_state=RANDOM_STATE,
    )
    return np.sort(train_idx), np.sort(test_idx)


def helpfulness_weights(df):
    h = df["HelpfulnessNumerator"].astype(float).values
    return 1.0 + np.log1p(np.maximum(h, 0.0))


def handcrafted_features(df):
    txt = df["Text"].astype(str)
    out = pd.DataFrame(index=df.index)
    out["len_words"]= txt.str.split().str.len().fillna(0).astype(np.int32)
    out["len_chars"]= txt.str.len().astype(np.int32)
    out["excl_count"] = txt.str.count("!").astype(np.int32)
    out["q_count"] = txt.str.count(r"\?").astype(np.int32)
    char_len_safe  = np.maximum(out["len_chars"].values, 1)
    upper = txt.map(lambda s: sum(1 for c in s if c.isupper()))
    out["caps_ratio"] = (upper / char_len_safe).astype(np.float32)
    neg_words = {"not", "no", "never", "none", "nothing", "neither", "nor", "without",
                 "isn't", "wasn't", "don't", "didn't", "won't", "wouldn't", "couldn't",
                 "shouldn't", "can't", "cannot", "doesn't"}
    def neg_count(s):
        s_low = s.lower()
        return sum(s_low.count(w) for w in neg_words)
    out["neg_count"] = txt.map(neg_count).astype(np.int32)
    denom = np.maximum(df["HelpfulnessDenominator"].astype(float).values, 1.0)
    out ["help_ratio"] = (df["HelpfulnessNumerator"].astype(float).values / denom).astype(np.float32)
    out["help_votes"] = df["HelpfulnessDenominator"].astype(np.int32).values
    return  out


def vader_features(texts):
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    sia = SentimentIntensityAnalyzer()
    sia.lexicon.update(FOOD_LEX)
    rows =[]
    for t in texts:
        s = sia.polarity_scores(str(t) if t is not None else "")
        rows.append((s["compound"], s["pos"], s["neu"], s["neg"]))
    arr = np.asarray(rows, dtype=np.float32)
    return pd.DataFrame(arr, columns=["vader_compound", "vader_pos", "vader_neu", "vader_neg"])
