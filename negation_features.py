"""
negation_features.py
Two negation-handling text transforms for sentiment classification.

  nwn(text)                -> paper baseline (Das & Chakraborty): "not good" -> "not not_good"
  antonym_negation(text)   -> "contextual opposite": "not good" -> "bad"

Both are rule-based (nothing is fitted), so they can be applied to train and
test independently without leakage.

Needs:  pip install nltk
        (WordNet + POS tagger data are downloaded automatically on first use)
"""
import re
from collections import Counter

import nltk
from nltk.corpus import wordnet as wn
from nltk.stem import WordNetLemmatizer
from nltk.wsd import lesk


def _ensure_nltk():
    try:
        wn.synsets("good")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
    try:
        nltk.pos_tag(["good"])
    except LookupError:
        nltk.download("averaged_perceptron_tagger_eng", quiet=True)  # newer NLTK
        nltk.download("averaged_perceptron_tagger", quiet=True)      # older NLTK


_ensure_nltk()
_lemmatizer = WordNetLemmatizer()

TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|[.,;:!?]")

# ---- negation cues -------------------------------------------------------
# Cues that flip the NEXT adjective/verb/adverb. "no", "nothing", "without" are
# deliberately excluded: they are followed by nouns ("no problem"), which have
# no meaningful antonym. Edit this set if you want to include them.
CORE_CUES = {"not", "never", "cannot", "hardly", "barely", "scarcely", "cant",
             "dont", "doesnt", "didnt", "isnt", "wasnt", "arent", "werent",
             "wont", "wouldnt", "couldnt", "shouldnt", "won't", "can't", "shan't"}


def is_cue(tok):
    return tok in CORE_CUES or tok.endswith("n't")


# Fillers allowed between the cue and the word to flip:
# "not VERY good", "was not A good experience", "did not REALLY like"
SKIP = {"very", "really", "so", "too", "quite", "that", "a", "an", "the", "at", "all",
        "even", "just", "much", "particularly", "overly", "exactly", "be", "been",
        "being", "is", "was", "are", "were", "am", "do", "does", "did", "have",
        "has", "had", "to", "as"}
MAX_SKIP = 3

PENN2WN = {"J": wn.ADJ, "V": wn.VERB, "R": wn.ADV}  # nouns are not flipped

# Domain overrides for review text, checked first (keyed by lemma). Extend freely.
OVERRIDES = {
    "good": "bad", "bad": "good", "great": "terrible", "nice": "unpleasant",
    "amazing": "terrible", "delicious": "bland", "tasty": "bland",
    "like": "dislike", "love": "hate", "enjoy": "dislike", "recommend": "avoid",
    "impress": "disappoint", "satisfy": "disappoint", "friendly": "rude",
    "helpful": "unhelpful", "fresh": "stale", "clean": "dirty",
    "expensive": "cheap", "cheap": "expensive", "slow": "fast", "fast": "slow",
    "happy": "unhappy", "satisfied": "dissatisfied", "worth": "worthless",
}


def _clean(name):
    """Single-word antonyms only (keeps one token per substitution)."""
    return None if ("_" in name or "-" in name) else name.lower()


def _synset_antonyms(syn, lemma):
    out = []
    for lm in syn.lemmas():
        if lm.name().lower() == lemma:
            out += [a.name() for a in lm.antonyms()]
    if not out and syn.pos() == "s":           # adjective satellite -> use head adjective
        for head in syn.similar_tos():
            for lm in head.lemmas():
                out += [a.name() for a in lm.antonyms()]
    return out


DO_SUPPORT = {"didn't", "doesn't", "don't", "didnt", "doesnt", "dont"}


def contextual_antonym(word, penn_tag, context_tokens, force_verb=False):
    """Return the antonym of `word` that fits this sentence, or None."""
    # domain overrides first, regardless of the tagger (it often mis-tags words
    # that follow a negation, e.g. "didn't like" -> like/IN)
    for p in (wn.ADJ, wn.VERB, wn.ADV):
        l = _lemmatizer.lemmatize(word, p)
        if l in OVERRIDES:
            return OVERRIDES[l]
    pos = wn.VERB if force_verb else PENN2WN.get(penn_tag[0])
    if pos is None:
        return None
    lemma = _lemmatizer.lemmatize(word, pos)
    if lemma in OVERRIDES:
        return OVERRIDES[lemma]

    # 1) word-sense disambiguation with the sentence as context
    sense = lesk(context_tokens, lemma, pos)
    cands = _synset_antonyms(sense, lemma) if sense else []

    # 2) fallback: antonyms over all senses, weighted by how often each sense is used
    if not cands:
        score = Counter()
        for lm in wn.lemmas(lemma, pos=pos):
            for a in lm.antonyms():
                score[a.name()] += lm.count() + 1
        cands = [n for n, _ in score.most_common()]

    for c in cands:
        c = _clean(c)
        if c and c != lemma:
            return c
    return None


# ---- transforms -----------------------------------------------------------
def nwn(text):
    """Paper baseline: keep the cue, prefix the very next word with not_."""
    tokens = TOKEN.findall(str(text).lower())
    out, i = [], 0
    while i < len(tokens):
        out.append(tokens[i])
        if is_cue(tokens[i]) and i + 1 < len(tokens) and tokens[i + 1][0].isalpha():
            out.append("not_" + tokens[i + 1])
            i += 2
        else:
            i += 1
    return " ".join(out)


def antonym_negation(text, log=None, keep_not=False):
    """'not good' -> 'bad'. Falls back to not_<word> if no usable antonym exists.

    log      : optional list; each substitution is appended as (cue, word, replacement)
    keep_not : if True also keep the not_<word> token ("bad not_good", hybrid variant)
    """
    tokens = TOKEN.findall(str(text).lower())
    if not any(is_cue(t) for t in tokens):
        return " ".join(tokens)
    tags = [t for _, t in nltk.pos_tag(tokens)]
    out, i = [], 0
    while i < len(tokens):
        if not is_cue(tokens[i]):
            out.append(tokens[i])
            i += 1
            continue
        j, skipped = i + 1, []
        while j < len(tokens) and tokens[j] in SKIP and j - i <= MAX_SKIP:
            skipped.append(tokens[j])
            j += 1
        if j >= len(tokens) or not tokens[j][0].isalpha() or is_cue(tokens[j]):
            out.append(tokens[i])          # nothing to flip, keep the cue
            i += 1
            continue
        force_verb = tokens[i] in DO_SUPPORT or any(w in {"do", "does", "did"} for w in skipped)
        ant = contextual_antonym(tokens[j], tags[j], tokens, force_verb)
        out += skipped
        out.append(ant if ant else "not_" + tokens[j])
        if keep_not and ant:
            out.append("not_" + tokens[j])
        if log is not None:
            log.append((tokens[i], tokens[j], ant if ant else "not_" + tokens[j]))
        i = j + 1
    return " ".join(out)


def antonym_hybrid(text):
    """Optional variant: 'not good' -> 'bad not_good'."""
    return antonym_negation(text, keep_not=True)


def explain_negations(text):
    """List every negation found, for display in the app."""
    log = []
    antonym_negation(text, log=log)
    return [{"negation cue": c, "next word": w, "replaced with": r,
             "antonym found": not r.startswith("not_")} for c, w, r in log]


if __name__ == "__main__":
    for s in ["The food was not good.", "Not bad at all", "I didn't like the service",
              "The staff were not very friendly", "wasn't expensive", "no problem here",
              "The bird is not flying in the sky", "Never again, not worth the wait"]:
        print(f"{s!r}\n   nwn: {nwn(s)}\n   opp: {antonym_negation(s)}")
