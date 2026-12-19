"""
Step 2b: An extra labelling sheet with recent computer science abstracts.

Why: in the random labelling sample, hype is rare (8 of 100).
With so few hype cases we cannot measure precision and recall well.
Recent computer science abstracts are where hype is most likely, so we
label an extra random sample from that group ("enriched sample").

The selection uses only field and year, NOT any hype words, so it does
not favour any of the methods we test later.

Run from the project folder:  python Code/02b_make_extra_cs_sheet.py
Output:  Data/labelling_sheet_extra_cs.xlsx
         Data/labelling_key_extra_cs.csv
"""
import importlib.util
import os

import pandas as pd

DATA_DIR = "Data"
N_EXTRA = 50
SEED = 2027

# Reuse write_sheet() from the Step 2 script, so both sheets look the same
spec = importlib.util.spec_from_file_location("step2", os.path.join("Code", "02_make_labelling_sheet.py"))
step2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step2)

if __name__ == "__main__":
    sample = pd.read_csv(os.path.join(DATA_DIR, "arxiv_sample_with_fields.csv"), dtype={"id": str})
    already = set(pd.read_csv(os.path.join(DATA_DIR, "labelling_key.csv"), dtype={"id": str})["id"])

    pool = sample[(sample["field"] == "Computer science")
                  & (sample["year"] >= 2018)
                  & (~sample["id"].isin(already))]
    print("Recent CS abstracts available:", len(pool))
    picked = pool.sample(n=N_EXTRA, random_state=SEED)

    sheet = pd.DataFrame({
        "nr": range(1, N_EXTRA + 1),
        "id": picked["id"].values,
        "abstract": picked["text"].str.split().str.join(" ").values,
        "hype": "",
        "unsure": "",
        "comment": "",
    })
    step2.write_sheet(sheet, os.path.join(DATA_DIR, "labelling_sheet_extra_cs.xlsx"), "Extra CS sheet")
    picked[["id", "year", "field", "category"]].to_csv(
        os.path.join(DATA_DIR, "labelling_key_extra_cs.csv"), index=False)
    print(picked["year"].value_counts().sort_index())