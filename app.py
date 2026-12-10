"""
app.py  -  Streamlit prototype: negation-aware sentiment classification
Run with:   streamlit run app.py
(train the models first with:  python train_model.py)
"""
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from cm_plots import SUBSETS, plot_cm_grid, plot_cm_row, recall_table
from cv_plots import cv_ttests, plot_cv_gains, plot_cv_means
from negation_features import explain_negations
from train_model import FEATURES, MODELS, PREPROCESS, model_path

BASE = Path(__file__).parent
MODEL_DIR = BASE / "models"
LABELS = {1: "Positive", 0: "Negative"}
NAMES = {
    "baseline": "No negation handling",
    "nwn_prefix": "Next-word negation (paper)",
    "contextual_opposite": "Contextual opposite (ours)",
}
EXAMPLES = [
    "The food was not good.",
    "The staff were not very friendly",
    "I didn't like the service",
    "Not bad at all, will come again",
    "The place was not expensive and the portions were big",
    "Never again, the food was not worth the wait",
    "Great food and great service!",
]

st.set_page_config(page_title="Negation-aware sentiment", page_icon="", layout="wide")


# ---------------------------------------------------------------- helpers
@st.cache_resource
def load_pipe(model, features, prep):
    path = model_path(MODEL_DIR, model, features, prep)
    return joblib.load(path) if path.exists() else None


@st.cache_data(show_spinner=False)
def transform(prep, text):
    return PREPROCESS[prep](text)


def predict(pipe, text):
    """Return (label, score, score_name). SVM has no probabilities, so use its margin."""
    label = int(pipe.predict([text])[0])
    if hasattr(pipe, "predict_proba"):
        return label, float(pipe.predict_proba([text])[0][1]), "P(positive)"
    return label, float(pipe.decision_function([text])[0]), "Margin (>0 = positive)"


# ---------------------------------------------------------------- layout
st.title(" Negation-Aware Sentiment Classifier")
st.caption("Google restaurant reviews (Johor Bahru + Kuala Lumpur) · Logistic Regression / SVM / "
           "Naive Bayes · TF-IDF / BoW / n-grams · contextual opposite of the word after a negation")

if not any(MODEL_DIR.glob("*.joblib")):
    st.error("No trained models found. Run `python train_model.py` first, then reload this page.")
    st.stop()

with st.sidebar:
    st.header("Settings")
    model = st.selectbox("Classifier", list(MODELS), index=list(MODELS).index("SVM"))
    features = st.selectbox("Features", list(FEATURES), index=list(FEATURES).index("TF-IDF+ngrams"))
    st.markdown("---")
    st.markdown(
        "**Negation methods compared**\n\n"
        "- *No handling*: plain text\n"
        "- *Next-word negation*: `not good` → `not not_good`\n"
        "- *Contextual opposite*: `not good` → `bad`"
    )

tab_try, tab_batch, tab_results, tab_cm = st.tabs(
    ["Try a review", "Batch (CSV)", "Experiment results", "Confusion matrices"])

# ---------------------------------------------------------------- tab 1
with tab_try:
    choice = st.selectbox("Pick an example or write your own", ["(write your own)"] + EXAMPLES)
    text = st.text_area("Review", value="" if choice == "(write your own)" else choice,
                        height=110, placeholder="Type a restaurant review in English...")

    if text.strip():
        results = []
        for prep in PREPROCESS:
            pipe = load_pipe(model, features, prep)
            if pipe is None:
                st.error(f"Missing model file for {model} / {features} / {prep}. "
                         "Re-run `python train_model.py`.")
                st.stop()
            processed = transform(prep, text)
            label, score, score_name = predict(pipe, processed)
            results.append((prep, processed, label, score, score_name))

        st.subheader("Prediction by method")
        for col, (prep, processed, label, score, score_name) in zip(st.columns(3), results):
            with col:
                st.markdown(f"**{NAMES[prep]}**")
                (st.success if label == 1 else st.error)(LABELS[label])
                st.metric(score_name, f"{score:.2f}")
                st.caption("Text the model saw:")
                st.code(processed, language=None)

        if len({r[2] for r in results}) > 1:
            st.info("The methods disagree on this review: negation handling changed the prediction.")

        found = explain_negations(text)
        st.subheader("Negations detected")
        if found:
            st.dataframe(pd.DataFrame(found), hide_index=True)
        else:
            st.write("No negation cue followed by an adjective, verb or adverb was found.")

# ---------------------------------------------------------------- tab 2
with tab_batch:
    st.write("Upload a CSV with a review column to classify many reviews at once.")
    up = st.file_uploader("CSV file", type="csv")
    method = st.selectbox("Negation method", list(PREPROCESS), index=2,
                          format_func=lambda k: NAMES[k])
    if up is not None:
        df = pd.read_csv(up)
        col = st.selectbox("Column containing the review text", df.columns,
                           index=list(df.columns).index("review") if "review" in df.columns else 0)
        if len(df) > 2000:
            st.warning("Only the first 2000 rows are processed to keep the demo fast.")
            df = df.head(2000)
        if st.button("Classify"):
            pipe = load_pipe(model, features, method)
            with st.spinner("Classifying..."):
                processed = df[col].astype(str).map(lambda t: PREPROCESS[method](t))
                df["processed_text"] = processed
                df["prediction"] = [LABELS[int(p)] for p in pipe.predict(processed)]
            st.dataframe(df)
            st.download_button("Download results", df.to_csv(index=False).encode("utf-8"),
                               "predictions.csv", "text/csv")

# ---------------------------------------------------------------- tab 3
with tab_results:
    metrics_file = MODEL_DIR / "metrics.csv"
    if not metrics_file.exists():
        st.info("Run `python train_model.py` to generate metrics.")
    else:
        m = pd.read_csv(metrics_file)
        st.write(f"Held-out test set: {int(m['n_test'].iloc[0]):,} reviews, "
                 f"{int(m['n_test_negated'].iloc[0]):,} containing a negation cue.")
        metric = st.radio("Metric", ["f1_negated", "f1_all"], horizontal=True,
                          format_func=lambda k: "Macro-F1, negated reviews only" if k == "f1_negated"
                          else "Macro-F1, all reviews")
        pv = (m.pivot_table(index=["model", "features"], columns="preprocess", values=metric)
               [list(PREPROCESS)].rename(columns=NAMES).round(4))
        st.dataframe(pv)
        fig, ax = plt.subplots(figsize=(10, 4.5))
        pv.plot(kind="bar", ax=ax, width=0.8)
        ax.set_xticklabels([f"{a}\n{b}" for a, b in pv.index], rotation=0, fontsize=8)
        ax.set_xlabel("")
        ax.set_ylabel("macro-F1")
        ax.set_ylim(0.4, 1.0)          # truncated axis so small differences are visible
        ax.legend(title="Negation method", fontsize=8)
        plt.tight_layout()
        st.pyplot(fig)
        st.caption("The y-axis starts at 0.4, so small differences look larger than they are. NB with TF-IDF scores poorly in every setting: Multinomial NB has no class "
                   "weighting and the data is imbalanced.")

    cv_file = BASE / "results_cv.csv"
    if cv_file.exists():
        cv = pd.read_csv(cv_file)
        st.subheader(f"{cv['fold'].nunique()}-fold cross-validation (negated reviews)")
        fig = plot_cv_means(cv)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Bars show the mean over folds, error bars one standard deviation. "
                   "The y-axis starts at 0.4, so differences look larger than they are.")
        tt = cv_ttests(cv)
        fig = plot_cv_gains(tt)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Green = contextual opposite is better on average; red = worse. "
                   "Stars show whether the difference is statistically significant (paired t-test). "
                   "Many comparisons are run, so single p-values near 0.05 should be treated with caution.")
        with st.expander("Mean ± std table"):
            summ = (cv.groupby(["model", "features", "preprocess"])["f1_negated"]
                      .agg(["mean", "std"]).round(4).unstack("preprocess"))
            st.dataframe(summ)
        with st.expander("Paired t-test table"):
            st.dataframe(tt.round(4), hide_index=True)
    else:
        st.info("Copy `results_cv.csv` (from the cross-validation cell) into this folder to see the "
                "cross-validation charts here.")

# ---------------------------------------------------------------- tab 4
with tab_cm:
    cm_file = next((p for p in [MODEL_DIR / "confusion_counts.csv", BASE / "confusion_counts.csv"]
                    if p.exists()), None)
    if cm_file is None:
        st.info("No confusion counts found. Re-run `python train_model.py`, or copy "
                "`confusion_counts.csv` from the notebook into this folder.")
    else:
        cmdf = pd.read_csv(cm_file)
        subset = st.radio("Reviews to evaluate", list(SUBSETS), horizontal=True,
                          format_func=lambda k: SUBSETS[k].capitalize())
        st.write("Rows are the true label and columns the prediction. Each cell shows the count and "
                 "the share of that true class, so the top-right cell is negative reviews wrongly "
                 "called positive.")
        fig = plot_cm_row(cmdf, model, features, subset)   # uses the sidebar selection
        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Share of negative reviews caught")
        st.caption("Negative-class recall: of all truly negative reviews, how many were predicted "
                   "negative. Higher is better.")
        st.dataframe(recall_table(cmdf, subset))

        with st.expander("All classifier and feature combinations for one method"):
            prep = st.selectbox("Negation method", list(PREPROCESS), index=2,
                                format_func=lambda k: NAMES[k], key="cm_prep")
            fig = plot_cm_grid(cmdf, prep, subset)
            st.pyplot(fig)
            plt.close(fig)