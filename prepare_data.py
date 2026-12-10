"""
prepare_data.py
    all

Usage:
    python prepare_data.py GoogleReview_XX.csv out_dir

Outputs (in out_dir):
    clean_all.csv, train.csv, test.csv
Columns: review, rating, label (0 = negative, 1 = positive), restaurant, has_negation
"""
import os
import re
import sys
import glob

import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
TEST_SIZE = 0.20

# ---------- simple heuristics ----------
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")

# Common Malay words/slang that are NOT also common English words
MALAY = {
    "sedap", "makanan", "makan", "tak", "tidak", "sangat", "sgt", "harga", "mahal",
    "murah", "ramai", "pelayan", "kedai", "bagus", "sikit", "banyak", "boleh", "nak",
    "dan", "yang", "dengan", "untuk", "memang", "lagi", "kat", "tempat", "syok",
    "cpt", "cepat", "lambat", "sedap2", "kurang", "layanan", "pekerja", "murah",
    "air", "minuman", "enak", "mantap", "terbaik", "puas", "hati", "tapi", "je",
}
ENGLISH = {
    "the", "is", "was", "and", "a", "to", "of", "it", "not", "very", "good", "for",
    "with", "but", "i", "we", "my", "are", "this", "that", "food", "service", "great",
    "nice", "bad", "place", "too", "so", "in", "on", "be", "have", "had", "no",
}

NEGATION_CUES = re.compile(
    r"\b(?:not|no|never|none|nothing|nobody|neither|nor|without|hardly|barely|scarcely|"
    r"cannot|cant|dont|doesnt|didnt|isnt|wasnt|arent|werent|wont|wouldnt|couldnt|shouldnt)\b"
    r"|n't|n’t",
    flags=re.IGNORECASE,
)


def parse_rating(s):
    m = re.search(r"(\d+(?:\.\d+)?)", str(s))
    return float(m.group(1)) if m else None


def strip_translation(text):
    """Keep the English (translated) part of '(Translated by Google) ... (Original) ...'."""
    if "(Translated by Google)" in text:
        # some reviews repeat the block ("(Translated...) X ...More(Translated...) X(Original)Y"),
        # so take the LAST translated segment
        text = text.rsplit("(Translated by Google)", 1)[1]
        text = text.split("(Original)", 1)[0]
    elif "(Original)" in text:
        text = text.split("(Original)", 1)[1]
    return text


def clean_text(text):
    text = strip_translation(str(text))
    # Google "…More" truncation: "<preview> …More<full text>" -> keep the full text
    # (or the preview if nothing follows the marker)
    parts = re.split(r"\s*(?:…|\.\.\.)\s*More(?![a-z])", text, maxsplit=1)
    if len(parts) == 2:
        text = parts[1] if len(parts[1].strip()) >= 3 else parts[0]
    text = re.sub(r"\s*(?:…|\.\.\.)\s*More(?![a-z])", " ", text)   # any leftover markers
    text = re.sub(r"http\S+|www\.\S+", " ", text)                   # urls
    text = text.replace("’", "'")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def is_english_like(text):
    if CJK.search(text):
        return False
    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    if not tokens:
        return False
    malay_hits = sum(t in MALAY for t in tokens)
    english_hits = sum(t in ENGLISH for t in tokens)
    if malay_hits >= 2:
        return False
    if malay_hits >= 1 and english_hits == 0:
        return False
    return True


def load_one(path):
    """Read one raw CSV and tag every row with its source (GoogleReview_JB.csv -> 'JB')."""
    df = pd.read_csv(path)
    df["source"] = re.sub(r"(?i)^googlereview_|\.csv$", "", os.path.basename(path))
    return df


def main(srcs, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.concat([load_one(s) for s in srcs], ignore_index=True)
    log = [("raw rows (all sources)", len(df))]

    df["rating"] = df["Rating"].map(parse_rating)
    df = df.dropna(subset=["Review", "rating"])
    log.append(("after dropping empty reviews / bad ratings", len(df)))

    df["review"] = df["Review"].map(clean_text)
    df = df[df["review"].str.len() >= 3]
    log.append(("after cleaning (translation blocks, '...More', urls)", len(df)))

    df = df[df["review"].map(is_english_like)]
    log.append(("after English-only filter (no Chinese, no mostly-Malay)", len(df)))

    df = df[df["rating"] != 3.0]
    log.append(("after dropping 3-star (neutral) reviews", len(df)))

    df["label"] = (df["rating"] >= 4).astype(int)      # 1 = positive, 0 = negative

    # duplicates removed ACROSS all sources before splitting, so a review can
    # never be in both train and test (the first source in the list keeps it)
    df["_key"] = df["review"].str.lower()
    df = df.drop_duplicates(subset="_key").drop(columns="_key")
    log.append(("after removing duplicate reviews (across all sources)", len(df)))

    df["has_negation"] = df["review"].str.contains(NEGATION_CUES, regex=True).astype(int)
    df = df.rename(columns={"Restaurant": "restaurant"})
    df = df[["review", "rating", "label", "restaurant", "has_negation", "source"]].reset_index(drop=True)

    # stratify on label, has_negation AND source, so every source is split 80/20
    # with the same class balance and the same share of negated reviews
    strat = (df["label"].astype(str) + "_" + df["has_negation"].astype(str)
             + "_" + df["source"])
    train, test = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=strat
    )

    df.to_csv(os.path.join(out_dir, "clean_all.csv"), index=False)
    train.to_csv(os.path.join(out_dir, "train.csv"), index=False)
    test.to_csv(os.path.join(out_dir, "test.csv"), index=False)

    print("=== Cleaning log ===")
    for step, n in log:
        print(f"{n:>8,}  {step}")
    print("\n=== Reviews per source (after cleaning) ===")
    print(df["source"].value_counts())
    print("\n=== Label distribution (all) ===")
    print(df["label"].value_counts().rename({1: "positive", 0: "negative"}))
    print("\n=== Negation cue present ===")
    print(pd.crosstab(df["label"].map({1: "positive", 0: "negative"}), df["has_negation"]))
    print(f"\nTrain: {len(train):,}   Test: {len(test):,}")
    print("Test reviews with a negation cue:", int(test["has_negation"].sum()))
    print("Test reviews per source:\n", test["source"].value_counts().to_string())



RAW_FILES = sorted(glob.glob("GoogleReview_*.csv"))   # drop a new GoogleReview_XX.csv in the folder to include it
print("merging:", RAW_FILES)
main(RAW_FILES, "data_all")