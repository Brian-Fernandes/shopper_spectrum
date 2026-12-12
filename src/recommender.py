"""Item-based collaborative filtering recommender using cosine similarity."""

from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def build_item_similarity(
    df_clean: pd.DataFrame, min_item_interactions: int = 5
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build an item-to-item cosine similarity matrix from customer-product purchases.

    Filters out ultra-rare descriptions below `min_item_interactions` to reduce
    noise and memory footprint.
    """
    item_counts = df_clean.groupby("Description")["CustomerID"].nunique()
    active_items = item_counts[item_counts >= min_item_interactions].index
    filtered = df_clean[df_clean["Description"].isin(active_items)]

    # Customer x Product interaction matrix using purchased quantities
    user_item_matrix = filtered.pivot_table(
        index="CustomerID",
        columns="Description",
        values="Quantity",
        aggfunc="sum",
        fill_value=0.0,
    )

    # Transpose to Product x Customer so rows represent items
    item_user_matrix = user_item_matrix.T
    similarity_matrix = np.array(cosine_similarity(item_user_matrix), copy=True)
    np.fill_diagonal(similarity_matrix, -1.0)

    similarity_df = pd.DataFrame(
        similarity_matrix,
        index=item_user_matrix.index,
        columns=item_user_matrix.index,
    )

    return similarity_df, item_user_matrix


def recommend_similar_products(
    product_name: str,
    similarity_df: pd.DataFrame,
    top_n: int = 5,
) -> List[Tuple[str, float]]:
    """Return top-N most similar products for a given product description."""
    query = product_name.strip().lower()
    lookup = {item.lower(): item for item in similarity_df.index}

    matched_item = lookup.get(query)
    if matched_item is None:
        partial_matches = [item for lower_name, item in lookup.items() if query in lower_name]
        if not partial_matches:
            return []
        matched_item = partial_matches[0]

    scores = similarity_df.loc[matched_item].sort_values(ascending=False).head(top_n)
    return [(str(prod), float(score)) for prod, score in scores.items() if score > 0]


def evaluate_recommender(similarity_df: pd.DataFrame, top_n: int = 5) -> dict[str, float]:
    """Compute basic catalog coverage and average top-N similarity metrics."""
    catalog_size = len(similarity_df)
    if catalog_size == 0:
        return {"catalog_items": 0, "catalog_coverage_pct": 0.0, "mean_top_n_similarity": 0.0}

    recommended_items = set()
    top_scores = []

    for item in similarity_df.index:
        recs = recommend_similar_products(item, similarity_df, top_n=top_n)
        for rec_name, score in recs:
            recommended_items.add(rec_name)
            top_scores.append(score)

    coverage_pct = (len(recommended_items) / catalog_size) * 100.0
    mean_sim = float(np.mean(top_scores)) if top_scores else 0.0

    return {
        "catalog_items": float(catalog_size),
        "catalog_coverage_pct": round(coverage_pct, 2),
        "mean_top_n_similarity": round(mean_sim, 4),
    }


def fit_and_save_recommender(
    df_clean: pd.DataFrame,
    models_dir: str | Path = "models",
    min_item_interactions: int = 5,
) -> Tuple[pd.DataFrame, dict[str, float]]:
    """Compute item similarity matrix, evaluate metrics, and save for Streamlit."""
    similarity_df, _ = build_item_similarity(
        df_clean, min_item_interactions=min_item_interactions
    )
    metrics = evaluate_recommender(similarity_df, top_n=5)

    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(similarity_df, out_dir / "item_similarity.joblib")

    return similarity_df, metrics