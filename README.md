# Human-Centric GA Recommender

This repository contains a small prototype of a human-centric recommendation
engine inspired by "Understanding human-centric AI in digital markets"
(Nature Portfolio, 2026).

Structure:
- `data_loader.py` — loads the Excel datasets (`users.xlsx`, `products.xlsx`, `ratings.xlsx`, `behavior.xlsx`) from `dataset/`.
- `ga_engine.py` — Genetic Algorithm engine implementing tournament selection, single-point crossover, and mutation with a discovery operator that encourages category diversity.
- `app.py` — Streamlit application to run the GA for a selected `user_id` and visualize recommendations and fitness evolution.
- `requirements.txt` — basic dependencies.

Quick start:

1. Place your Excel files in `dataset/` with the filenames `users.xlsx`, `products.xlsx`, `ratings.xlsx`, `behavior.xlsx`.
2. Create a virtualenv and install requirements:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

3. Run the Streamlit app:

```bash
streamlit run app.py
```

Notes for team developers:
- The GA combines explicit ratings and implicit behaviour signals (purchase/click/view) with a
  discovery bonus to reduce filter-bubble risk, as emphasised in the Nature 2026 paper.
- Code is intentionally modular (data loader, GA engine, UI). Tests and CI can be added by the team.
