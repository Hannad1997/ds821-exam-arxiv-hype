"""
Step 5: Validate both hype measures against my hand labels.

Follows the course's emphasis on validation (Lecture 1: human labels are
the benchmark; Lecture 3: accuracy is not everything; Lecture 7: hand-label
a sample and measure performance).

Two hand-labelled samples:
  A  random sample, stratified by year (blind to year and field)
  B  enriched sample: random recent computer science abstracts (2018-2024)

For each method we report accuracy, precision, recall and F1, and for the
continuous scores ROC-AUC (how well the score ranks hype above non-hype,
without choosing a threshold). We also compare clear and unsure cases and
save every disagreement for error analysis.

Run from the project folder:  python Code/05_validate.py
Output:  Data/validation_results.csv, Data/disagreements.csv
"""
import os

import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

DATA_DIR = "Data"
SHEET_A = "labelling_sheet version 1.xlsx"  # my 100 hand labels
SHEET_B = "labelling_sheet_extra_cs.xlsx"


def read_labels(filename, sample_name):
    """Read a labelling sheet and keep only rows that have a hype label."""
    df = pd.read_excel(os.path.join(DATA_DIR, filename), sheet_name="Label", dtype={"id": str})
    df = df[pd.to_numeric(df["hype"], errors="coerce").notna()].copy()
    df["hype"] = df["hype"].astype(int)
    df["unsure"] = pd.to_numeric(df["unsure"], errors="coerce").fillna(0).astype(int)
    df["sample"] = sample_name
    return df[["id", "abstract", "hype", "unsure", "sample"]]


def metrics(y, pred, score=None):
    """Classification metrics; AUC only if a continuous score is given."""
    out = {
        "n": len(y),
        "n_hype_hand": int(y.sum()),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
    }
    out["auc"] = roc_auc_score(y, score) if score is not None and y.nunique() == 2 else None
    return out


if __name__ == "__main__":
    labels = pd.concat([read_labels(SHEET_A, "A random"), read_labels(SHEET_B, "B recent CS")])
    words = pd.read_csv(os.path.join(DATA_DIR, "scores_wordlist.csv"), dtype={"id": str})
    emb = pd.read_csv(os.path.join(DATA_DIR, "scores_embedding.csv"), dtype={"id": str})
    df = labels.merge(words, on="id", how="left").merge(emb, on="id", how="left")
    print(f"Hand-labelled abstracts: {len(df)}  (missing scores: {df['hype_wordlist'].isna().sum()})")
    print(df.groupby("sample")["hype"].agg(["count", "sum", "mean"]).rename(
        columns={"count": "n", "sum": "hype", "mean": "share_hype"}).round(3))

    methods = {
        "Word list": ("hype_wordlist", "hype_per_100_words"),
        "Embedding zero-shot": ("hype_embedding", "hype_embedding_score"),
    }
    rows = []
    for subset_name, subset in [("All", df), ("A random", df[df["sample"] == "A random"]),
                                ("B recent CS", df[df["sample"] == "B recent CS"]),
                                ("Clear cases", df[df["unsure"] == 0]),
                                ("Unsure cases", df[df["unsure"] == 1])]:
        if len(subset) == 0:
            continue
        for method, (pred_col, score_col) in methods.items():
            m = metrics(subset["hype"], subset[pred_col], subset[score_col])
            rows.append({"subset": subset_name, "method": method, **m})
    results = pd.DataFrame(rows)
    pd.set_option("display.width", 140)
    print("\nPerformance against my hand labels:")
    print(results.round(3).to_string(index=False))
    results.to_csv(os.path.join(DATA_DIR, "validation_results.csv"), index=False)

    print("\nConfusion matrices on all labelled abstracts (rows = my label 0/1, columns = method 0/1):")
    for method, (pred_col, _) in methods.items():
        print(method)
        print(confusion_matrix(df["hype"], df[pred_col], labels=[0, 1]))

    # Error analysis: every abstract where a method disagrees with me
    dis = df[(df["hype"] != df["hype_wordlist"]) | (df["hype"] != df["hype_embedding"])].copy()
    dis["abstract_start"] = dis["abstract"].str[:300]
    dis[["id", "sample", "hype", "unsure", "hype_wordlist", "n_strong", "n_mild",
         "hype_embedding", "hype_embedding_score", "abstract_start"]].to_csv(
        os.path.join(DATA_DIR, "disagreements.csv"), index=False)
    print(f"\n{len(dis)} disagreements saved to Data/disagreements.csv for error analysis")