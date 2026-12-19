"""
Step 6: Results - calibration, trends, fields, ChatGPT and novelty.

1. Calibrate the embedding method. The zero-shot cut-off (score > 0) marks
   far too many abstracts as hype (Step 5). We choose the cut-off with
   5-fold cross-validation on my 150 hand labels: in each fold the cut-off
   that maximises F1 on the other 4 folds is applied to the held-out fold,
   so the reported performance is out-of-sample (no cheating).
2. Main hype measure = the word list (best F1 in validation, fully
   transparent). The calibrated embedding measure is a robustness check.
3. Trends over time, raw and with the FIELD MIX HELD FIXED (direct
   standardisation): arXiv moved from physics to computer science, so a
   raw trend could reflect composition (Lecture 5: control for confounders,
   like month fixed effects in the ice cream example).
4. Before vs after ChatGPT (30 Nov 2022), within fields. Descriptive only:
   before/after is not a causal estimate (Lecture 5).
5. Hype vs novelty (Lecture 4): are abstracts that SAY they are new
   actually more novel? Novelty is compared within field and year.

Run from the project folder:  python Code/06_results.py
Output:  Figures/*.png and Data/results_*.csv
"""
import importlib.util
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

DATA_DIR, FIG_DIR = "Data", "Figures"
CHATGPT = pd.Timestamp("2022-11-30")
BIG_FIELDS = ["Computer science", "Physics", "Mathematics"]
SEED = 42

# Reuse the label reader and sheet names from Step 5
spec = importlib.util.spec_from_file_location("step5", os.path.join("Code", "05_validate.py"))
step5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step5)


def best_threshold(scores, y):
    """Cut-off on a continuous score that maximises F1."""
    candidates = np.unique(scores)
    f1s = [f1_score(y, (scores >= c).astype(int), zero_division=0) for c in candidates]
    return candidates[int(np.argmax(f1s))]


def share_ci(x):
    """Share of 1s with a normal-approximation 95% confidence interval."""
    n, p = len(x), x.mean()
    se = np.sqrt(p * (1 - p) / n) if n > 0 else np.nan
    return pd.Series({"share": p, "low": p - 1.96 * se, "high": p + 1.96 * se, "n": n})


def standardised_share(df, col, weights):
    """Share per year with the field mix held fixed at `weights`."""
    cell = df.groupby(["year", "field"])[col].mean().unstack()
    w = weights.reindex(cell.columns).fillna(0)
    return (cell.fillna(0) * w).sum(axis=1) / (cell.notna() * w).sum(axis=1)


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    sample = pd.read_csv(os.path.join(DATA_DIR, "arxiv_sample_with_fields.csv"), dtype={"id": str})
    words = pd.read_csv(os.path.join(DATA_DIR, "scores_wordlist.csv"), dtype={"id": str})
    emb = pd.read_csv(os.path.join(DATA_DIR, "scores_embedding.csv"), dtype={"id": str})
    df = sample[["id", "created", "year", "field"]].merge(words, on="id").merge(emb, on="id")
    df["created"] = pd.to_datetime(df["created"])

    # ---------- 1. Calibrate the embedding cut-off with cross-validation ----------
    labels = pd.concat([step5.read_labels(step5.SHEET_A, "A random"),
                        step5.read_labels(step5.SHEET_B, "B recent CS")])
    lab = labels.merge(df, on="id")
    y, s = lab["hype"].values, lab["hype_embedding_score"].values
    oof = np.zeros(len(lab), dtype=int)
    for train, test in StratifiedKFold(5, shuffle=True, random_state=SEED).split(s, y):
        c = best_threshold(s[train], y[train])
        oof[test] = (s[test] >= c).astype(int)
    final_cut = best_threshold(s, y)
    df["hype_embedding_cal"] = (df["hype_embedding_score"] >= final_cut).astype(int)
    lab["hype_embedding_cal_oof"] = oof

    rows = []
    for name, pred in [("Word list", lab["hype_wordlist"]),
                       ("Embedding zero-shot (cut-off 0)", lab["hype_embedding"]),
                       ("Embedding calibrated (5-fold CV)", lab["hype_embedding_cal_oof"])]:
        rows.append({"method": name, "accuracy": (pred == y).mean(),
                     "precision": precision_score(y, pred, zero_division=0),
                     "recall": recall_score(y, pred, zero_division=0),
                     "f1": f1_score(y, pred, zero_division=0)})
    calib = pd.DataFrame(rows)
    calib.to_csv(os.path.join(DATA_DIR, "results_calibration.csv"), index=False)
    print(f"Calibrated embedding cut-off: {final_cut:.3f}")
    print(calib.round(3).to_string(index=False))
    print("AUC word list:", round(roc_auc_score(y, lab["hype_per_100_words"]), 3),
          "| AUC embedding:", round(roc_auc_score(y, s), 3))

    # ---------- 2-3. Trends over time ----------
    weights = df["field"].value_counts(normalize=True)
    trend = df.groupby("year")["hype_wordlist"].apply(share_ci).unstack()
    trend["standardised"] = standardised_share(df, "hype_wordlist", weights)
    trend["embedding_standardised"] = standardised_share(df, "hype_embedding_cal", weights)
    trend.to_csv(os.path.join(DATA_DIR, "results_trend.csv"))
    print("\nShare of hype abstracts by year (word list):")
    print(trend[["share", "standardised", "embedding_standardised", "n"]].round(3).to_string())

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.fill_between(trend.index, trend["low"], trend["high"], alpha=0.2, color="tab:blue")
    ax.plot(trend.index, trend["share"], "o-", color="tab:blue", label="Raw share (95% CI)")
    ax.plot(trend.index, trend["standardised"], "s--", color="tab:orange",
            label="Field mix held fixed")
    ax.axvline(2022.9, color="grey", ls=":", lw=1)
    ax.text(2022.95, ax.get_ylim()[1] * 0.95, "ChatGPT", fontsize=8, color="grey")
    ax.set_xlabel("Year of submission")
    ax.set_ylabel("Share of abstracts classified as hype")
    ax.set_title("Promotional language in arXiv abstracts, 2007-2024 (word list)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_trend_overall.png"), dpi=200)

    by_field_year = (df[df["field"].isin(BIG_FIELDS)]
                     .groupby(["field", "year"])["hype_wordlist"].mean().unstack(0))
    by_field_year.to_csv(os.path.join(DATA_DIR, "results_trend_by_field.csv"))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for f in BIG_FIELDS:
        ax.plot(by_field_year.index, by_field_year[f], "o-", label=f)
    ax.axvline(2022.9, color="grey", ls=":", lw=1)
    ax.set_xlabel("Year of submission")
    ax.set_ylabel("Share classified as hype")
    ax.set_title("Hype within fields (word list)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_trend_by_field.png"), dpi=200)

    # ---------- Fields ----------
    fields = (df.groupby("field")["hype_wordlist"].apply(share_ci).unstack()
                .sort_values("share"))
    fields.to_csv(os.path.join(DATA_DIR, "results_fields.csv"))
    print("\nShare of hype abstracts by field (word list, all years):")
    print(fields.round(3).to_string())
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(fields.index, fields["share"], xerr=[fields["share"] - fields["low"],
                                                  fields["high"] - fields["share"]],
            color="tab:blue", alpha=0.8, capsize=3)
    ax.set_xlabel("Share classified as hype (95% CI)")
    ax.set_title("Hype by field, 2007-2024 (word list)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_fields.png"), dpi=200)

    # ---------- 4. Before vs after ChatGPT ----------
    win = df[(df["created"] >= "2021-01-01")].copy()
    win["period"] = np.where(win["created"] < CHATGPT, "Before (2021 - Nov 2022)",
                    np.where(win["created"] >= "2023-01-01", "After (2023-2024)", None))
    win = win.dropna(subset=["period"])
    gpt = (win[win["field"].isin(BIG_FIELDS)]
           .groupby(["field", "period"])["hype_wordlist"].apply(share_ci).unstack())
    gpt.to_csv(os.path.join(DATA_DIR, "results_chatgpt.csv"))
    print("\nBefore vs after ChatGPT (word list), within fields:")
    print(gpt.round(3).to_string())

    # ---------- 5. Hype vs novelty ----------
    nov = df.dropna(subset=["novelty"]).copy()
    nov["novelty_within"] = nov["novelty"] - nov.groupby(["field", "year"])["novelty"].transform("mean")
    hv = nov.groupby("hype_wordlist")["novelty_within"].agg(["mean", "std", "count"])
    hv["se"] = hv["std"] / np.sqrt(hv["count"])
    hv.to_csv(os.path.join(DATA_DIR, "results_novelty.csv"))
    rho = nov[["hype_per_100_words", "novelty_within"]].corr(method="spearman").iloc[0, 1]
    print("\nNovelty (relative to same field and year) for non-hype (0) vs hype (1) abstracts:")
    print(hv.round(4).to_string())
    print(f"Spearman correlation, hype words per 100 words vs novelty: {rho:.3f}")

    nov["hype_bin"] = pd.cut(nov["hype_per_100_words"], [-0.01, 0, 0.5, 1, 2, 100],
                             labels=["0", "0-0.5", "0.5-1", "1-2", ">2"])
    binned = nov.groupby("hype_bin", observed=True)["novelty_within"].agg(["mean", "std", "count"])
    binned["se"] = binned["std"] / np.sqrt(binned["count"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(range(len(binned)), binned["mean"], yerr=1.96 * binned["se"], fmt="o-", capsize=3)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xticks(range(len(binned)))
    ax.set_xticklabels([f"{b}\n(n={n})" for b, n in zip(binned.index, binned["count"])])
    ax.set_xlabel("Hype words per 100 words")
    ax.set_ylabel("Novelty vs. same field and year")
    ax.set_title("Do abstracts that sound new actually differ from earlier work?")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig4_hype_vs_novelty.png"), dpi=200)

    print(f"\nFigures saved in {FIG_DIR}/, tables in {DATA_DIR}/results_*.csv")