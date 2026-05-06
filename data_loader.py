"""
Data loader for the Human-Centric GA recommender.

Loads Excel files from a dataset directory and provides small helpers
used by the GA and the Streamlit app.

Notes:
- Designed to tolerate missing files (returns empty DataFrames).
- The research context (Nature 2026) motivates combining explicit
  ratings and implicit behaviour signals when scoring recommendations.
"""
from typing import Dict
import os
import pandas as pd


def load_data(dataset_dir: str) -> Dict[str, pd.DataFrame]:
    """Load required Excel files from `dataset_dir`.

    Returns a dict with keys: 'users','products','ratings','behavior'. Each
    value is a pandas.DataFrame (empty if the file is missing).
    """
    files = {
        'users': 'users.xlsx',
        'products': 'products.xlsx',
        'ratings': 'ratings.xlsx',
        'behavior': 'behavior.xlsx',
    }

    out: Dict[str, pd.DataFrame] = {}
    for key, fname in files.items():
        path = os.path.join(dataset_dir, fname)
        if os.path.exists(path):
            try:
                out[key] = pd.read_excel(path)
            except Exception:
                out[key] = pd.DataFrame()
        else:
            out[key] = pd.DataFrame()

    return out


def get_user_ids(users_df: pd.DataFrame, ratings_df: pd.DataFrame) -> list:
    """Return a sensible list of user ids for the UI.

    Prefer explicit users file; fall back to ratings file.
    """
    if not users_df.empty and 'user_id' in users_df.columns:
        return users_df['user_id'].dropna().unique().tolist()
    if not ratings_df.empty and 'user_id' in ratings_df.columns:
        return ratings_df['user_id'].dropna().unique().tolist()
    return []


def get_product_catalog(products_df: pd.DataFrame) -> pd.DataFrame:
    """Return the products DataFrame (possibly empty) as the catalog."""
    return products_df.copy()
