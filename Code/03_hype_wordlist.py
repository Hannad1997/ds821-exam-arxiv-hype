"""
Step 3: Baseline hype measure with a word list (lexicon).

Follows the course's word-list sentiment (Lecture 2, Simple_sentiment.py
with AFINN): clean the text with spaCy, look up each word in a list and
count. Instead of AFINN's positive/negative words we use a list of
promotional words, split into STRONG and MILD terms.

Prediction rule (the same rule I used when labelling by hand):
    hype = 1 if the abstract has at least 1 STRONG term
           or at least 2 MILD terms, otherwise 0

Lemmas are used, so "outperforms", "outperformed" and "outperforming"
all count as "outperform" (Lecture 2: lemmatization). The parser and NER
are switched off to make spaCy fast on 36,000 abstracts (Lecture 4:
working with very large data).

Run from the project folder:  python Code/03_hype_wordlist.py
Output:  Data/scores_wordlist.csv
"""
import os
import re

import pandas as pd
import spacy

DATA_DIR = "Data"

# Single words, matched on spaCy lemmas (lowercase)
STRONG_WORDS = {
    "unprecedented", "groundbreaking", "revolutionary", "revolutionize", "revolutionise",
    "breakthrough", "remarkable", "remarkably", "dramatic", "dramatically", "unparalleled",
    "extraordinary", "transformative", "game-changing", "paradigm-shifting",
}
MILD_WORDS = {
    "novel", "innovative", "superior", "outperform", "powerful", "promising",
    "significantly", "substantially", "excellent", "outstanding", "impressive",
    "crucial", "pioneer", "pioneering", "first-ever", "robust", "efficient",
}
# Multi-word phrases, matched on the lowercased text
STRONG_PHRASES = [r"paradigm shift", r"new era", r"game chang"]
MILD_PHRASES = [r"state[- ]of[- ]the[- ]art", r"pave[sd]? the way", r"for the first time",
                r"opens? (up )?new (avenues|possibilities|directions)", r"important step"]
# Technical uses that are NOT hype (Lecture 2: context matters)
NOT_HYPE = [r"novel coronavirus", r"novel (sars|virus|covid)"]


def hype_counts(doc, text):
    """Count strong and mild hype terms in one abstract."""
    lower = text.lower()
    for pattern in NOT_HYPE:
        lower = re.sub(pattern, " ", lower)
    lemmas = [t.lemma_.lower() for t in doc if t.is_alpha or "-" in t.text]
    # 'novel' inside an excluded phrase must not count as a lemma either
    n_novel_excluded = sum(len(re.findall(p, text.lower())) for p in NOT_HYPE)

    strong = sum(l in STRONG_WORDS for l in lemmas)
    mild = sum(l in MILD_WORDS for l in lemmas) - n_novel_excluded
    strong += sum(len(re.findall(p, lower)) for p in STRONG_PHRASES)
    mild += sum(len(re.findall(p, lower)) for p in MILD_PHRASES)
    n_words = sum(t.is_alpha for t in doc)
    return strong, max(mild, 0), n_words


if __name__ == "__main__":
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

    sample = pd.read_csv(os.path.join(DATA_DIR, "arxiv_sample_with_fields.csv"), dtype={"id": str})
    texts = sample["text"].str.split().str.join(" ").tolist()

    rows = []
    for i, (doc, text) in enumerate(zip(nlp.pipe(texts, batch_size=200), texts)):
        rows.append(hype_counts(doc, text))
        if i % 2000 == 0:
            print(f"{i} of {len(texts)} abstracts")

    scores = pd.DataFrame(rows, columns=["n_strong", "n_mild", "n_words"])
    scores.insert(0, "id", sample["id"].values)
    scores["hype_per_100_words"] = 100 * (scores["n_strong"] + scores["n_mild"]) / scores["n_words"].clip(lower=1)
    scores["hype_wordlist"] = ((scores["n_strong"] >= 1) | (scores["n_mild"] >= 2)).astype(int)
    scores.to_csv(os.path.join(DATA_DIR, "scores_wordlist.csv"), index=False)

    # Quick first look (the real results come in a later step)
    out = sample[["id", "year", "field"]].merge(scores, on="id")
    print("\nShare of abstracts classified as hype by the word list:")
    print(round(out["hype_wordlist"].mean(), 3))
    print("\nBy field:")
    print(out.groupby("field")["hype_wordlist"].mean().round(3).sort_values())
    print("\nBy year:")
    print(out.groupby("year")["hype_wordlist"].mean().round(3))