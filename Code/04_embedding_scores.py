"""
Step 4: Embedding-based hype score (zero-shot) and novelty.

Follows Lecture 4 (tokenization and embeddings) and the Lecture 4 coding
challenge (a zero-shot classifier with cosine similarity):
  * Model: sentence-transformers/all-MiniLM-L6-v2, loaded with plain
    `transformers`, mean pooling over tokens and length-1 vectors, exactly
    as in the lecture's Innovation_index_news.py.
  * Zero-shot hype score: each SENTENCE of an abstract is compared with
    label descriptions of "promotional" and "neutral" sentences:
        score(sentence) = cos(sentence, hype) - cos(sentence, neutral)
    The abstract's score is its most promotional sentence (the maximum),
    because hype usually sits in one or two sentences.
    Zero-shot prediction: hype = 1 if the score is above 0.
  * Novelty (Lecture 4):  novelty = 1 - f_k(abstract, previous 2 years),
    f_k = mean cosine similarity to the k = 10 most similar abstracts.
    Every pool has the same size (2 x 2000 abstracts), as in the lecture.

Run from the project folder:  python Code/04_embedding_scores.py
Output:  Data/scores_embedding.csv, Data/embeddings.npy
Runs on a CPU in about 20-40 minutes.
"""
import os
import re

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer

DATA_DIR = "Data"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
K = 10          # neighbours in f_k
TAU = 2         # years in the novelty window
BATCH = 128

HYPE_DESCRIPTIONS = [
    "We present a novel, groundbreaking method that dramatically outperforms the state of the art.",
    "Our remarkable results pave the way for a new era in this field.",
    "This is the first work to achieve unprecedented performance, far superior to all existing approaches.",
    "Our powerful and highly efficient framework significantly improves on previous methods.",
]
NEUTRAL_DESCRIPTIONS = [
    "We measure the quantity and report the values obtained in the experiment.",
    "We derive an expression for the parameter and compare it with previous calculations.",
    "The data are described and the method is applied to two examples.",
    "We study the properties of the model and discuss its limitations.",
]

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL)
model.eval()


def embed(texts, max_length=128):
    """Mean-pooled, length-1 embeddings (Lecture 4, 'the core in 15 lines')."""
    out = []
    for start in range(0, len(texts), BATCH):
        batch = tok(texts[start:start + BATCH], padding=True, truncation=True,
                    max_length=max_length, return_tensors="pt")
        with torch.no_grad():
            h = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        v = (h * mask).sum(1) / mask.sum(1)
        out.append(torch.nn.functional.normalize(v, dim=1))
    return torch.cat(out)


def split_sentences(text):
    """Simple sentence split on '. ', '? ' and '! '."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if len(p.split()) >= 3] or [text]


def f_k(Q, P, k=K):
    """Mean of the k highest cosine similarities (Lecture 4)."""
    return (Q @ P.T).topk(k, dim=1).values.mean(1)


if __name__ == "__main__":
    torch.set_num_threads(os.cpu_count() or 4)
    sample = pd.read_csv(os.path.join(DATA_DIR, "arxiv_sample_with_fields.csv"), dtype={"id": str})
    texts = sample["text"].str.split().str.join(" ").tolist()

    # 1. Label descriptions -> one "hype" and one "neutral" direction
    hype_vec = torch.nn.functional.normalize(embed(HYPE_DESCRIPTIONS).mean(0), dim=0)
    neutral_vec = torch.nn.functional.normalize(embed(NEUTRAL_DESCRIPTIONS).mean(0), dim=0)

    # 2. Split every abstract into sentences and embed all sentences
    sentences, owner = [], []
    for i, t in enumerate(texts):
        for s in split_sentences(t):
            sentences.append(s)
            owner.append(i)
    owner = np.array(owner)
    print(f"{len(texts)} abstracts, {len(sentences)} sentences. Embedding (this takes a while)...")

    S = []
    for start in range(0, len(sentences), 20 * BATCH):
        S.append(embed(sentences[start:start + 20 * BATCH], max_length=64))
        print(f"  {min(start + 20 * BATCH, len(sentences))} of {len(sentences)} sentences")
    S = torch.cat(S)

    # 3. Zero-shot hype score per sentence, max per abstract
    sent_score = (S @ hype_vec - S @ neutral_vec).numpy()
    hype_score = pd.Series(sent_score).groupby(owner).max().reindex(range(len(texts))).values

    # 4. Abstract embedding = mean of its sentence embeddings (length 1)
    E = torch.zeros(len(texts), S.shape[1])
    E.index_add_(0, torch.from_numpy(owner), S)
    E = torch.nn.functional.normalize(E, dim=1)
    np.save(os.path.join(DATA_DIR, "embeddings.npy"), E.numpy())

    # 5. Novelty: compare each year's abstracts with the previous TAU years
    years = sample["year"].values
    novelty = np.full(len(texts), np.nan)
    for y in sorted(set(years)):
        now = np.where(years == y)[0]
        past = np.where((years >= y - TAU) & (years < y))[0]
        if len(set(years[past])) < TAU:      # first years have no full past window
            continue
        novelty[now] = 1 - f_k(E[now], E[past]).numpy()

    scores = pd.DataFrame({
        "id": sample["id"].values,
        "hype_embedding_score": hype_score,
        "hype_embedding": (hype_score > 0).astype(int),
        "novelty": novelty,
    })
    scores.to_csv(os.path.join(DATA_DIR, "scores_embedding.csv"), index=False)

    out = sample[["id", "year", "field"]].merge(scores, on="id")
    print("\nShare classified as hype by the embedding zero-shot:", round(out["hype_embedding"].mean(), 3))
    print("\nBy field:")
    print(out.groupby("field")["hype_embedding"].mean().round(3).sort_values())
    print("\nMean novelty by year:")
    print(out.groupby("year")["novelty"].mean().round(3))