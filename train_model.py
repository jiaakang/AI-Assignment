"""
train_model.py
Trains every (classifier x feature set x negation preprocessing) pipeline on the
training split(s), evaluates on the test split(s), and saves everything to
models/ so the Streamlit app can load it.

Usage:
    python train_model.py                      # JB + KL (data/ and data_KL/)
    python train_model.py --data-dirs data     # JB only
"""
import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from negation_features import antonym_negation, nwn

PREPROCESS = {
    "baseline": lambda s: str(s).lower(),
    "nwn_prefix": nwn,
    "contextual_opposite": antonym_negation,
}
# NOTE: no stop_words="english": it would delete "not" / "no" / "never".
FEATURES = {
    "BoW": lambda: CountVectorizer(min_df=2),
    "TF-IDF": lambda: TfidfVectorizer(min_df=2),
    "TF-IDF+ngrams": lambda: TfidfVectorizer(ngram_range=(1, 2), min_df=2),
}
MODELS = {
    "LR": lambda: LogisticRegression(max_iter=10000, class_weight="balanced"),
    "SVM": lambda: LinearSVC(class_weight="balanced", max_iter=10000),
    "NB": lambda: MultinomialNB(),
}


def model_path(model_dir, model, features, prep):
    return Path(model_dir) / f"{model}__{features.replace('+', '_')}__{prep}.joblib"


def load_splits(data_dirs):
    train = pd.concat([pd.read_csv(Path(d) / "train.csv") for d in data_dirs], ignore_index=True)
    test = pd.concat([pd.read_csv(Path(d) / "test.csv") for d in data_dirs], ignore_index=True)
    # no review may appear in both train and test (e.g. a short "Good food" in both cities)
    train["_k"] = train["review"].str.lower()
    test["_k"] = test["review"].str.lower()
    test = test.drop_duplicates("_k")
    train = train[~train["_k"].isin(set(test["_k"]))].drop_duplicates("_k")
    return (train.drop(columns="_k").reset_index(drop=True),
            test.drop(columns="_k").reset_index(drop=True))


def main(data_dirs, model_dir):
    Path(model_dir).mkdir(exist_ok=True)
    train, test = load_splits(data_dirs)
    print(f"train: {len(train):,}   test: {len(test):,}")

    for prep, fn in PREPROCESS.items():
        t0 = time.time()
        train[prep] = train["review"].map(fn)
        test[prep] = test["review"].map(fn)
        print(f"preprocessed with {prep:<20} ({time.time() - t0:.0f}s)")

    y = test["label"].values
    neg = (test["has_negation"] == 1).values
    rows, cm_rows = [], []
    for prep in PREPROCESS:
        for fname, fmake in FEATURES.items():
            for mname, mmake in MODELS.items():
                pipe = make_pipeline(fmake(), mmake()).fit(train[prep], train["label"])
                pred = pipe.predict(test[prep])
                joblib.dump(pipe, model_path(model_dir, mname, fname, prep), compress=3)
                rows.append({
                    "model": mname, "features": fname, "preprocess": prep,
                    "f1_all": f1_score(y, pred, average="macro"),
                    "f1_negated": f1_score(y[neg], pred[neg], average="macro"),
                    "n_test": len(y), "n_test_negated": int(neg.sum()),
                })
                for subset, mask in [("all", np.ones(len(y), bool)), ("negated", neg)]:
                    tn, fp, fn, tp = confusion_matrix(y[mask], pred[mask], labels=[0, 1]).ravel()
                    cm_rows.append({
                        "preprocess": prep, "model": mname, "features": fname, "subset": subset,
                        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
                        "neg_recall": tn / (tn + fp) if tn + fp else np.nan,
                        "neg_precision": tn / (tn + fn) if tn + fn else np.nan,
                        "pos_recall": tp / (tp + fn) if tp + fn else np.nan,
                    })
                print(f"saved {mname:<4} {fname:<14} {prep:<20} "
                      f"F1(negated)={rows[-1]['f1_negated']:.4f}")

    pd.DataFrame(rows).to_csv(Path(model_dir) / "metrics.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(Path(model_dir) / "confusion_counts.csv", index=False)
    print(f"\nDone. {len(rows)} models saved to {model_dir}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dirs", nargs="+", default=["data", "data_KL"])
    ap.add_argument("--model-dir", default="models")
    args = ap.parse_args()
    main(args.data_dirs, args.model_dir)