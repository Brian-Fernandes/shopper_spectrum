from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Adjust if your src/ modules or artifacts sit in a specific subdirectory
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "raw" / "online_retail.csv"
ARTIFACTS_DIR = BASE_DIR / "models"

st.set_page_config(
    page_title="Shopper Spectrum | Retail Analytics & Recommender",
    page_icon="🛒",
    layout="wide",
)


@st.cache_data(show_spinner="Loading and cleaning retail data...")
def load_clean_data(csv_path: Path) -> pd.DataFrame:
    """
    Loads raw transactions and applies standard cleaning rules:
    drops missing CustomerID, duplicates, 'C' cancellations, and non-positive Qty/Price.
    """
    df = pd.read_csv(csv_path, encoding="ISO-8859-1", low_memory=False)
    df["InvoiceNo"] = df["InvoiceNo"].astype(str).str.strip()
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df["Description"] = df["Description"].astype(str).str.strip()

    df = df.dropna(subset=["CustomerID", "Description"])
    df = df[~df["InvoiceNo"].str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]
    df = df.drop_duplicates()

    df["CustomerID"] = df["CustomerID"].astype(int)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]
    df["YearMonth"] = df["InvoiceDate"].dt.to_period("M").astype(str)
    return df


@st.cache_data(show_spinner="Computing customer RFM table...")
def build_rfm_table(df: pd.DataFrame) -> pd.DataFrame:
    snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = (
        df.groupby("CustomerID", as_index=False)
        .agg(
            Recency=("InvoiceDate", lambda s: (snapshot_date - s.max()).days),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("TotalAmount", "sum"),
        )
    )
    rfm["Recency"] = rfm["Recency"].clip(lower=1)
    return rfm


@st.cache_resource(show_spinner="Loading trained clustering and similarity artifacts...")
def load_artifacts(artifacts_dir: Path) -> dict:
    return {
        "scaler": joblib.load(artifacts_dir / "rfm_scaler.joblib"),
        "kmeans": joblib.load(artifacts_dir / "kmeans_model.joblib"),
        "label_map": joblib.load(artifacts_dir / "cluster_label_map.joblib"),
        "item_similarity": joblib.load(artifacts_dir / "item_similarity.joblib"),
    }


def assign_segments(rfm: pd.DataFrame, scaler, kmeans, label_map: dict) -> pd.DataFrame:
    features = pd.DataFrame(
        {
            "Recency": np.log1p(rfm["Recency"]),
            "Frequency": np.log1p(rfm["Frequency"]),
            "Monetary": np.log1p(rfm["Monetary"]),
        },
        index=rfm.index,
    )
    scaled = scaler.transform(features)
    clusters = kmeans.predict(scaled)

    out = rfm.copy()
    out["Cluster"] = clusters
    out["Segment"] = out["Cluster"].map(label_map).fillna(out["Cluster"].astype(str))
    return out


def get_similar_items(similarity_obj, query_item: str, top_n: int = 5) -> pd.DataFrame:
    """
    Supports either a pandas DataFrame (item-by-item similarity matrix)
    or a dict containing {'matrix': DataFrame, ...}.
    """
    sim_df = similarity_obj["matrix"] if isinstance(similarity_obj, dict) else similarity_obj

    if not isinstance(sim_df, pd.DataFrame) or query_item not in sim_df.index:
        return pd.DataFrame(columns=["Recommended Item", "Similarity"])

    scores = sim_df.loc[query_item].drop(labels=[query_item], errors="ignore")
    scores = scores.dropna().sort_values(ascending=False).head(top_n)

    return pd.DataFrame(
        {
            "Recommended Item": scores.index,
            "Similarity": np.round(scores.values, 4),
        }
    )


def main() -> None:
    st.title("🛒 Shopper Spectrum")
    st.caption("Customer RFM Segmentation & Item-to-Item Product Recommendations")

    if not DATA_PATH.exists():
        st.error(f"Dataset not found at `{DATA_PATH}`. Update `DATA_PATH` in `app.py`.")
        return

    missing_files = [
        name
        for name in [
            "rfm_scaler.joblib",
            "kmeans_model.joblib",
            "cluster_label_map.joblib",
            "item_similarity.joblib",
        ]
        if not (ARTIFACTS_DIR / name).exists()
    ]
    if missing_files:
        st.error(
            f"Missing artifacts in `{ARTIFACTS_DIR}`: {', '.join(missing_files)}. "
            "Run your training notebook or script first."
        )
        return

    df = load_clean_data(DATA_PATH)
    rfm_base = build_rfm_table(df)
    artifacts = load_artifacts(ARTIFACTS_DIR)
    rfm_seg = assign_segments(
        rfm_base,
        artifacts["scaler"],
        artifacts["kmeans"],
        artifacts["label_map"],
    )

    # Sidebar navigation & filters
    st.sidebar.header("Navigation")
    page = st.sidebar.radio(
        "View",
        ["Overview & EDA", "Customer Segments (RFM)", "Product Recommender"],
    )

    countries = ["All Countries"] + sorted(df["Country"].unique().tolist())
    selected_country = st.sidebar.selectbox("Country Filter", countries)

    filtered_df = (
        df if selected_country == "All Countries" else df[df["Country"] == selected_country]
    )

    if page == "Overview & EDA":
        total_rev = filtered_df["TotalAmount"].sum()
        total_orders = filtered_df["InvoiceNo"].nunique()
        total_customers = filtered_df["CustomerID"].nunique()
        avg_order_val = total_rev / max(total_orders, 1)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Revenue", f"${total_rev:,.2f}")
        c2.metric("Unique Orders", f"{total_orders:,}")
        c3.metric("Active Customers", f"{total_customers:,}")
        c4.metric("Avg Order Value", f"${avg_order_val:,.2f}")

        st.subheader("Monthly Revenue Trend")
        monthly_rev = (
            filtered_df.groupby("YearMonth", as_index=True)["TotalAmount"].sum().sort_index()
        )
        st.line_chart(monthly_rev)

        left, right = st.columns(2)
        with left:
            st.subheader("Top 10 Countries by Revenue")
            top_countries = (
                df.groupby("Country", as_index=False)["TotalAmount"]
                .sum()
                .sort_values("TotalAmount", ascending=False)
                .head(10)
            )
            st.dataframe(top_countries, use_container_width=True, hide_index=True)

        with right:
            st.subheader("Top 10 Products by Quantity")
            top_products = (
                filtered_df.groupby(["StockCode", "Description"], as_index=False)
                .agg(
                    total_quantity=("Quantity", "sum"),
                    total_revenue=("TotalAmount", "sum"),
                    orders=("InvoiceNo", "nunique"),
                )
                .sort_values("total_quantity", ascending=False)
                .head(10)
            )
            st.dataframe(top_products, use_container_width=True, hide_index=True)

    elif page == "Customer Segments (RFM)":
        st.subheader("RFM Segment Summary")
        seg_summary = (
            rfm_seg.groupby(["Cluster", "Segment"], as_index=False)
            .agg(
                customers=("CustomerID", "count"),
                avg_recency_days=("Recency", "mean"),
                avg_frequency=("Frequency", "mean"),
                avg_monetary=("Monetary", "mean"),
            )
            .sort_values("avg_monetary", ascending=False)
        )
        st.dataframe(
            seg_summary.style.format(
                {
                    "avg_recency_days": "{:.1f}",
                    "avg_frequency": "{:.2f}",
                    "avg_monetary": "${:,.2f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Customer Lookup")
        customer_ids = sorted(rfm_seg["CustomerID"].unique().tolist())
        chosen_id = st.selectbox("Select Customer ID", customer_ids)
        row = rfm_seg[rfm_seg["CustomerID"] == chosen_id].iloc[0]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Assigned Segment", str(row["Segment"]))
        m2.metric("Recency (days)", f"{int(row['Recency'])}")
        m3.metric("Frequency (orders)", f"{int(row['Frequency'])}")
        m4.metric("Monetary Spend", f"${row['Monetary']:,.2f}")

    elif page == "Product Recommender":
        st.subheader("Item-to-Item Similarity Lookup")
        sim_obj = artifacts["item_similarity"]
        sim_df = sim_obj["matrix"] if isinstance(sim_obj, dict) else sim_obj

        if not isinstance(sim_df, pd.DataFrame) or sim_df.empty:
            st.warning(
                "`item_similarity.joblib` was not stored as a non-empty pandas DataFrame. "
                "Check how it was saved in your notebook."
            )
            return

        catalog_items = sorted(sim_df.index.astype(str).tolist())
        default_idx = (
            catalog_items.index("10 COLOUR SPACEBOY PEN")
            if "10 COLOUR SPACEBOY PEN" in catalog_items
            else 0
        )
        selected_item = st.selectbox("Choose a Product", catalog_items, index=default_idx)
        top_n = st.slider("Number of Recommendations", min_value=3, max_value=15, value=5)

        recs = get_similar_items(sim_df, selected_item, top_n=top_n)
        if recs.empty:
            st.info("No similar items found for this selection.")
        else:
            st.dataframe(recs, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()