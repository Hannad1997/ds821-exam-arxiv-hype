"""
Step 2: Make a blind labelling sheet for hand-labelling hype.

Draws a random sample of abstracts for validation, stratified by year,
and writes them to an Excel file in random order. Year and field are
NOT shown, so they cannot influence the labels (blind labelling).

The first N_SECOND rows also go into a separate sheet for a second
labeller, so we can measure agreement between two humans.

Run from the project folder:  python Code/02_make_labelling_sheet.py
Output:  Data/labelling_sheet.xlsx
         Data/labelling_sheet_second_labeller.xlsx
         Data/labelling_key.csv   (id -> year, field; used later to merge)
"""
import os

import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

DATA_DIR = "Data"
N_LABEL = 200    # abstracts I label myself
N_SECOND = 50    # of those, also labelled by a second person
SEED = 2026

GUIDE = [
    ("What to label", "Is this abstract PROMOTIONAL (hype)? Read the whole abstract once, then decide."),
    ("hype = 1", "The abstract sells the work instead of only describing it: claims of being novel, "
                 "first, groundbreaking, unprecedented, remarkable, state-of-the-art, superior, "
                 "significantly outperforms, paves the way, revolutionise, etc. - used as praise of "
                 "its OWN contribution."),
    ("hype = 0", "Neutral description of what was done and found, even if the result is strong "
                 "(e.g. 'accuracy improves from 81% to 85%')."),
    ("Edge case 1", "A technical term is not hype: 'novel' in 'novel coronavirus', "
                    "'state' in 'ground state', 'significant' in a statistical test."),
    ("Edge case 2", "One mild word in an otherwise neutral abstract ('we propose a new method') = 0. "
                    "Two or more promotional claims, or one strong claim ('unprecedented') = 1."),
    ("unsure", "Put 1 in the 'unsure' column if you hesitated. Still give your best label."),
    ("Pace", "About 30-45 seconds per abstract. Take a break every 50."),
]


def write_sheet(df, path, title):
    """Write abstracts to an Excel file with a dropdown for the label and a guide tab."""
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="Label", index=False)
        pd.DataFrame(GUIDE, columns=["Rule", "Explanation"]).to_excel(
            xw, sheet_name="Guide", index=False)

        ws = xw.sheets["Label"]
        widths = {"A": 6, "B": 14, "C": 110, "D": 8, "E": 8, "F": 30}
        for col, w in widths.items():
            ws.column_dimensions[col].width = w
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        for cell in ws[1]:
            cell.font = Font(bold=True)
            cell.fill = PatternFill("solid", fgColor="DDEBF7")
        ws.freeze_panes = "C2"

        dv = DataValidation(type="list", formula1='"0,1"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"D2:E{len(df) + 1}")

        g = xw.sheets["Guide"]
        g.column_dimensions["A"].width = 16
        g.column_dimensions["B"].width = 110
        for row in g.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
    print(f"{title}: {len(df)} abstracts -> {path}")


if __name__ == "__main__":
    sample = pd.read_csv(os.path.join(DATA_DIR, "arxiv_sample_with_fields.csv"), dtype={"id": str})

    # Stratified by year: the same number of abstracts from every year
    per_year = N_LABEL // sample["year"].nunique() + 1
    picked = sample.groupby("year").sample(n=per_year, random_state=SEED)
    picked = picked.sample(n=N_LABEL, random_state=SEED)   # random order, exactly N_LABEL

    sheet = pd.DataFrame({
        "nr": range(1, N_LABEL + 1),
        "id": picked["id"].astype(str).values,
        "abstract": picked["text"].str.split().str.join(" ").values,
        "hype": "",
        "unsure": "",
        "comment": "",
    })
    write_sheet(sheet, os.path.join(DATA_DIR, "labelling_sheet.xlsx"), "My sheet")
    write_sheet(sheet.head(N_SECOND), os.path.join(DATA_DIR, "labelling_sheet_second_labeller.xlsx"),
                "Second labeller")

    # Key to merge labels back to year and field later
    picked[["id", "year", "field", "category"]].to_csv(
        os.path.join(DATA_DIR, "labelling_key.csv"), index=False)
    print("Year counts in the labelling sample:")
    print(picked["year"].value_counts().sort_index())