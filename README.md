# Hype in Science: Promotional Language in arXiv Abstracts, 2007–2024

Exam project for DS821 News and Market Sentiment Analytics (SDU, December 2026), by Hannad Hassan.

**Question:** Has promotional language ("novel", "unprecedented", "state-of-the-art") in arXiv abstracts increased over time, does it differ between fields, and are abstracts that sound new actually more novel?

## How to run

Install the packages and the spaCy model:
```
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Run the scripts from the project folder, in this order:

| Script | What it does |
|---|---|
| `Code/01_load_data.py` | Loads the abstracts, draws 2,000 per year (2007–2024), fetches fields from the arXiv API |
| `Code/02_make_labelling_sheet.py` | Makes a blind, year-stratified labelling sheet (sample A) |
| `Code/02b_make_extra_cs_sheet.py` | Makes an extra sheet with recent computer science abstracts (sample B) |
| `Code/03_hype_wordlist.py` | Word-list hype measure with spaCy (Lecture 2) |
| `Code/04_embedding_scores.py` | Embedding zero-shot hype score and novelty (Lecture 4), about 30 min on a CPU |
| `Code/05_validate.py` | Compares both measures with the hand labels |
| `Code/06_results.py` | Calibration, trends, fields, ChatGPT and novelty; makes all figures |

## Folders

- `Code/` – all scripts
- `Data/` – hand labels, scores and result tables. The large sample files and embeddings are not included; scripts 01 and 04 recreate them.
- `Figures/` – the figures in the paper

## Data

Abstracts: [common-pile/arxiv_abstracts_filtered](https://huggingface.co/datasets/common-pile/arxiv_abstracts_filtered) (Hugging Face). Fields and titles: [arXiv API](https://info.arxiv.org/help/api/).

## Use of AI

Claude (Anthropic) was used to guide and debug the code and to draft parts of the paper. See the AI declaration in the paper.