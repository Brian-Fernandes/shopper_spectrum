import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_PATH = BASE_DIR / "data" / "processed" / "cleaned_transactions.parquet"
MODELS_DIR = BASE_DIR / "models"
REQUIRED_ARTIFACTS = [
    "rfm_scaler.joblib",
    "kmeans_model.joblib",
    "cluster_label_map.joblib",
    "name_similarity.joblib",
]

RECOMMEND_COUNT = 5

SEGMENT_DESCRIPTIONS = {
    "High-Value": "Recent, frequent, and high-spending customers. Protect and reward them.",
    "Regular": "Steady buyers with moderate spend. Encourage them to move up.",
    "Occasional": "Infrequent buyers with lower spend. Nudge them with targeted offers.",
    "At-Risk": "Haven't purchased in a long time. Run win-back campaigns.",
}

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="wide")


# ---------- Data and model loading (cached) ----------

@st.cache_data(show_spinner="Loading cleaned transactions...")
def load_transactions() -> pd.DataFrame:
    return pd.read_parquet(PROCESSED_PATH)


@st.cache_data(show_spinner=False)
def get_item_popularity() -> pd.Series:
    """Number of distinct customers who bought each product."""
    return load_transactions().groupby("Description")["CustomerID"].nunique()


@st.cache_resource(show_spinner="Loading segmentation model...")
def load_segment_artifacts() -> dict:
    return {
        "scaler": joblib.load(MODELS_DIR / "rfm_scaler.joblib"),
        "kmeans": joblib.load(MODELS_DIR / "kmeans_model.joblib"),
        "labels": joblib.load(MODELS_DIR / "cluster_label_map.joblib"),
    }


@st.cache_resource(show_spinner="Loading product similarity...")
def load_name_similarity() -> pd.DataFrame:
    """Top name-based neighbours per product, built in the notebook."""
    return joblib.load(MODELS_DIR / "name_similarity.joblib")


# ---------- Core logic ----------

def predict_segment(recency: int, frequency: int, monetary: float, artifacts: dict) -> str:
    """Apply the same log1p -> scaler -> KMeans pipeline used in training."""
    features = pd.DataFrame(
        [[recency, frequency, monetary]], columns=["Recency", "Frequency", "Monetary"]
    )
    scaled = artifacts["scaler"].transform(np.log1p(features))
    cluster = int(artifacts["kmeans"].predict(scaled)[0])
    return artifacts["labels"].get(cluster, f"Cluster {cluster}")


def words_in_name(query: str, catalog: list[str]) -> list[str]:
    """Products whose names contain every word typed in the search."""
    words = re.findall(r"[a-z]+", query.lower())
    if not words:
        return []
    return [item for item in catalog if all(w in item.lower() for w in words)]


def rank_by_popularity(matches: list[str], popularity: pd.Series) -> list[str]:
    """Most-purchased products first."""
    return sorted(matches, key=lambda m: popularity.get(m, 0), reverse=True)


def get_recommendations(query: str, similarity: pd.DataFrame, popularity: pd.Series):
    """Return the best-matching product and five products similar to it by name."""
    catalog = sorted(similarity["item"].unique().tolist())
    matches = rank_by_popularity(words_in_name(query, catalog), popularity)
    if not matches:
        return None, []

    chosen = matches[0]
    top = similarity[similarity["item"] == chosen].nlargest(RECOMMEND_COUNT, "similarity")
    recs = top["neighbour"].tolist()

    # If fewer than five name neighbours exist, fill from other matches
    for m in matches[1:]:
        if len(recs) >= RECOMMEND_COUNT:
            break
        if m not in recs:
            recs.append(m)

    return chosen, recs[:RECOMMEND_COUNT]


# ---------- Pages ----------

def page_home() -> None:
    st.subheader("Welcome to Shopper Spectrum")
    st.write(
        "Shopper Spectrum analyses transactions from a UK online gift retailer. "
        "It groups customers by how recently, how often, and how much they buy, "
        "and it suggests products similar to the one you search for."
    )

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**Segment Predictor**")
            st.write(
                "Enter a customer's recency, frequency, and total spend to see which "
                "segment they belong to: High-Value, Regular, Occasional, or At-Risk."
            )
    with right:
        with st.container(border=True):
            st.markdown("**Product Recommender**")
            st.write(
                "Type a product name, such as 'tea light holder', and get five similar "
                "products from the catalogue."
            )

    st.subheader("How to use")
    st.write(
        "Choose a page from the sidebar, enter your values or product name, "
        "and press the button to see the results."
    )


def page_segment_predictor() -> None:
    st.subheader("Predict a Customer's RFM Segment")
    st.write("Enter a customer's RFM values to see which segment they belong to.")
    artifacts = load_segment_artifacts()

    with st.form("segment_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            recency = st.number_input(
                "Recency (days since last purchase)", min_value=1, value=30, step=1
            )
        with c2:
            frequency = st.number_input(
                "Frequency (number of purchases)", min_value=1, value=3, step=1
            )
        with c3:
            monetary = st.number_input(
                "Monetary (total spend, $)", min_value=0.01, value=500.0, step=10.0
            )
        submitted = st.form_submit_button("Predict Cluster")

    if submitted:
        segment = predict_segment(int(recency), int(frequency), float(monetary), artifacts)
        st.success(f"Predicted segment: **{segment}**")
        if segment in SEGMENT_DESCRIPTIONS:
            st.info(SEGMENT_DESCRIPTIONS[segment])


def page_recommender() -> None:
    st.subheader("Product Recommender")
    st.write("Type a product name and press Get Recommendations to see five similar products.")
    similarity = load_name_similarity()
    popularity = get_item_popularity()

    query = st.text_input("Product name", placeholder="e.g. tea light holder, mug, frame")
    if not st.button("Get Recommendations"):
        return

    if not query.strip():
        st.warning("Please type a product name first.")
        return

    chosen, recs = get_recommendations(query, similarity, popularity)
    if chosen is None:
        st.warning(f"No product found matching '{query}'. Try a different word.")
        return

    st.markdown("#### Recommended products")
    if len(recs) < RECOMMEND_COUNT:
        st.caption(f"Only {len(recs)} similar products were found.")

    for start in range(0, len(recs), 3):
        cols = st.columns(3)
        for col, name in zip(cols, recs[start : start + 3]):
            with col:
                with st.container(border=True):
                    st.markdown(f"**{name.title()}**")


# ---------- App entry point ----------

def main() -> None:
    st.title("🛒 Shopper Spectrum")
    st.caption("UK online gift retailer: customer segmentation and product recommendations")

    if not PROCESSED_PATH.exists():
        st.error(
            "Missing `data/processed/cleaned_transactions.parquet`. "
            "Run `notebooks/01_nb.ipynb` to generate it."
        )
        return

    missing = [f for f in REQUIRED_ARTIFACTS if not (MODELS_DIR / f).exists()]
    if missing:
        st.error(f"Missing model files in `models/`: {', '.join(missing)}")
        return

    page = st.sidebar.radio("View", ["Home", "Segment Predictor", "Product Recommender"])

    if page == "Home":
        page_home()
    elif page == "Segment Predictor":
        page_segment_predictor()
    else:
        page_recommender()


if __name__ == "__main__":
    main()