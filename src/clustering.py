"""RFM feature engineering, clustering evaluation, and segment assignment."""

from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def build_rfm_table(df_clean: pd.DataFrame, reference_offset_days: int = 1) -> pd.DataFrame:
    """Compute Recency, Frequency, and Monetary features per customer.

    Recency is measured in days relative to the dataset's latest transaction date
    plus a small reference offset so active same-day buyers have positive recency.
    """
    reference_date = df_clean["InvoiceDate"].max() + pd.Timedelta(days=reference_offset_days)

    rfm = (
        df_clean.groupby("CustomerID", as_index=False)
        .agg(
            LastPurchaseDate=("InvoiceDate", "max"),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("TotalAmount", "sum"),
        )
    )
    rfm["Recency"] = (reference_date - rfm["LastPurchaseDate"]).dt.days.clip(lower=1)
    rfm = rfm[["CustomerID", "Recency", "Frequency", "Monetary"]].copy()
    return rfm


def evaluate_kmeans_clusters(
    rfm_df: pd.DataFrame,
    k_values: range | list[int] = range(2, 9),
    random_state: int = 42,
) -> Tuple[pd.DataFrame, StandardScaler]:
    """Scale skewed RFM metrics (log1p + StandardScaler) and evaluate candidate k values."""
    features = rfm_df[["Recency", "Frequency", "Monetary"]].copy()
    log_features = np.log1p(features)

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(log_features)

    metrics_rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        labels = model.fit_predict(scaled_features)
        sil_score = silhouette_score(scaled_features, labels)
        metrics_rows.append(
            {
                "k": k,
                "inertia": model.inertia_,
                "silhouette_score": sil_score,
            }
        )

    return pd.DataFrame(metrics_rows), scaler


def assign_segment_labels(cluster_summary: pd.DataFrame) -> dict[int, str]:
    """Rule-based labels for k=4, following the project spec.

    - High-Value: highest average Monetary
    - At-Risk: highest average Recency (longest since last purchase)
    - Occasional: of the remaining two, lower average Frequency
    - Regular: of the remaining two, higher average Frequency
    """
    s = cluster_summary.set_index("Cluster")

    high_value = int(s["Monetary"].idxmax())
    at_risk = int(s.drop(high_value)["Recency"].idxmax())

    remaining = s.drop([high_value, at_risk])
    occasional = int(remaining["Frequency"].idxmin())
    regular = int(remaining.drop(occasional).index[0])

    return {
        high_value: "High-Value",
        regular: "Regular",
        occasional: "Occasional",
        at_risk: "At-Risk",
    }


def fit_and_save_clustering(
    rfm_df: pd.DataFrame,
    n_clusters: int = 4,
    models_dir: str | Path = "models",
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict[int, str]]:
    """Fit final K-Means clustering model, summarize clusters, and persist artifacts."""
    metrics_df, scaler = evaluate_kmeans_clusters(rfm_df, random_state=random_state)
    scaled_features = scaler.transform(np.log1p(rfm_df[["Recency", "Frequency", "Monetary"]]))

    model = KMeans(n_clusters=n_clusters, n_init=20, random_state=random_state)
    clusters = model.fit_predict(scaled_features)

    segmented = rfm_df.copy()
    segmented["Cluster"] = clusters

    summary = (
        segmented.groupby("Cluster", as_index=False)
        .agg(
            customer_count=("CustomerID", "count"),
            Recency=("Recency", "mean"),
            Frequency=("Frequency", "mean"),
            Monetary=("Monetary", "mean"),
        )
        .sort_values("Cluster")
    )

    label_map = assign_segment_labels(summary)
    summary["Segment"] = summary["Cluster"].map(label_map)
    segmented["Segment"] = segmented["Cluster"].map(label_map)

    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, out_dir / "rfm_scaler.joblib")
    joblib.dump(model, out_dir / "kmeans_model.joblib")
    joblib.dump(label_map, out_dir / "cluster_label_map.joblib")

    return segmented, summary, metrics_df
