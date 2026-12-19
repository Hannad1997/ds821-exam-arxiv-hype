"""
Step 1: Load arXiv abstracts, draw a stratified sample and add fields.

Data: common-pile/arxiv_abstracts_filtered (Hugging Face), 2007-2024.
Sample: N_PER_YEAR abstracts per year, so every year is measured with the
same precision even though arXiv grows over time.
Fields and titles: fetched from the arXiv API (max 1 request per 3 seconds).

Run from the project folder:  python Code/01_load_data.py
Output:  Data/arxiv_sample_with_fields.csv
"""
import json
import os
import re
import time
import xml.etree.ElementTree as ET

import pandas as pd
import requests
from datasets import load_dataset

N_PER_YEAR = 2000
YEARS = (2007, 2024)
SEED = 42
DATA_DIR = "Data"
CACHE = os.path.join(DATA_DIR, "categories.json")
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
PHYSICS = ("astro-ph", "cond-mat", "gr-qc", "hep-", "math-ph", "nlin", "nucl-", "physics", "quant-ph")


def draw_sample(ds):
    """Stratified random sample: N_PER_YEAR abstracts per year."""
    meta = ds.select_columns(["id", "created"]).to_pandas()
    meta["year"] = pd.to_datetime(meta["created"]).dt.year
    print(meta["year"].value_counts().sort_index())
    keep = meta[meta["year"].between(*YEARS)]
    idx = (keep.groupby("year", group_keys=False)
               .apply(lambda g: g.sample(min(len(g), N_PER_YEAR), random_state=SEED))
               .index.to_numpy())
    sample = ds.select(idx).to_pandas()
    sample["year"] = pd.to_datetime(sample["created"]).dt.year
    return sample


def fetch_categories(ids, batch=100):
    """Primary category and title from the arXiv API. Saves progress to CACHE."""
    cats = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
    todo = [i for i in ids if i not in cats]
    print("Still to fetch:", len(todo))
    for n, start in enumerate(range(0, len(todo), batch)):
        chunk = todo[start:start + batch]
        params = {"id_list": ",".join(chunk), "max_results": len(chunk)}
        for _ in range(5):
            try:
                r = requests.get("http://export.arxiv.org/api/query", params=params, timeout=60)
                if r.status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(15)
        root = ET.fromstring(r.content)
        for e in root.findall("a:entry", NS):
            arxiv_id = re.sub(r"v\d+$", "", e.find("a:id", NS).text.split("/abs/")[-1])
            pc = e.find("arxiv:primary_category", NS)
            cats[arxiv_id] = {"category": pc.attrib["term"] if pc is not None else None,
                              "title": " ".join(e.find("a:title", NS).text.split())}
        time.sleep(3)  # arXiv's rate limit
        if n % 20 == 0:
            json.dump(cats, open(CACHE, "w"))
            print(f"{len(cats)} of {len(ids)} done")
    json.dump(cats, open(CACHE, "w"))
    return cats


def broad_field(cat):
    """Map an arXiv category (e.g. 'cs.CL') to a broad field."""
    if cat is None:
        return None
    archive = cat.split(".")[0]
    if archive.startswith(PHYSICS):
        return "Physics"
    return {"cs": "Computer science", "math": "Mathematics", "stat": "Statistics",
            "q-bio": "Biology", "q-fin": "Finance", "econ": "Economics",
            "eess": "Electrical engineering"}.get(archive, "Other")


if __name__ == "__main__":
    os.makedirs(DATA_DIR, exist_ok=True)

    ds = load_dataset("common-pile/arxiv_abstracts_filtered", split="train")
    ds = ds.remove_columns(["added", "metadata", "source"])
    print(ds)

    sample = draw_sample(ds)
    sample.to_csv(os.path.join(DATA_DIR, "arxiv_sample.csv"), index=False)
    print("Sample:", sample.shape)

    cats = fetch_categories(sample["id"].tolist())
    sample["category"] = sample["id"].map(lambda i: cats.get(i, {}).get("category"))
    sample["title"] = sample["id"].map(lambda i: cats.get(i, {}).get("title"))
    sample["field"] = sample["category"].map(broad_field)

    print("Missing category:", sample["category"].isna().sum())
    print(pd.crosstab(sample["year"], sample["field"]))
    sample.to_csv(os.path.join(DATA_DIR, "arxiv_sample_with_fields.csv"), index=False)