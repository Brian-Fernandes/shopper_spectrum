# Shopper Spectrum

A retail analytics project for a UK online gift retailer. It segments customers using RFM analysis and K-Means clustering, and it recommends products by matching product names with TF-IDF similarity. Both tools run in a Streamlit web app.

---

## Features

**Customer Segmentation.** Predicts whether a customer is High-Value, Regular, Occasional, or At-Risk, based on their recency, frequency, and total spend.

**Product Recommender.** Takes a product name, finds products whose names contain the words typed, and returns five similar products. The most popular match is used as the base.

---

## Project Structure

```text
shopper_spectrum/
├── .streamlit/
│   └── config.toml
├── app.py
├── data/
│   ├── processed/
│   │   └── cleaned_transactions.parquet
│   └── raw/
│       └── online_retail.csv
├── models/
│   ├── cluster_label_map.joblib
│   ├── kmeans_model.joblib
│   ├── name_similarity.joblib
│   └── rfm_scaler.joblib
├── notebooks/
│   └── 01_nb.ipynb
├── src/
│   ├── __init__.py
│   ├── clustering.py
│   ├── data_preprocessing.py
│   └── recommender.py
├── requirements.txt
└── README.md
```

---

## Dataset

The project uses the Online Retail dataset of UK transactions. The raw file has 541,909 rows and 8 columns. After cleaning, 392,692 rows remain.

Cleaning removes rows with no `CustomerID`, cancelled invoices (those starting with `C`), rows with zero or negative quantity or unit price, blank descriptions, and exact duplicates.

---

## Method

**Data preparation.** The notebook cleans the raw data, adds `TotalAmount` and `YearMonth` columns, and saves the result to `data/processed/cleaned_transactions.parquet`.

**Segmentation.** Recency, Frequency, and Monetary are calculated for 4,338 customers. Values are log-transformed, standardised, and clustered with K-Means at k = 4. Clusters are labelled by rule: highest spend is High-Value, longest time since purchase is At-Risk, and of the remaining two, lower purchase frequency is Occasional and higher is Regular. The elbow curve and silhouette scores were used to choose k.

**Product recommendation.** Product names are converted to TF-IDF vectors, and cosine similarity is computed between all product pairs. The top 15 most similar names for each product are saved to `models/name_similarity.joblib`. At search time, the app keeps products whose names contain every word typed, ranks them by how many customers bought them, and returns the five closest names to the most popular match.

---

## Setup

1. Clone the repository and install the requirements:

   ```bash
   git clone https://github.com/Brian-Fernandes/shopper_spectrum.git
   cd shopper_spectrum
   pip install -r requirements.txt
   ```

2. Place `online_retail.csv` in `data/raw/`.

3. Run `notebooks/01_nb.ipynb` from top to bottom. This creates the processed data and all files in `models/`.

4. Start the app:

   ```bash
   streamlit run app.py
   ```

The app opens at `http://localhost:8501`.
