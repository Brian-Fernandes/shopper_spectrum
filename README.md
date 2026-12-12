# Shopper Spectrum

An end-to-end retail analytics, RFM customer segmentation, and item-to-item product recommendation system built with Python, Scikit-learn, and Streamlit[cite: 7, 8, 9, 10].

---

## Project Overview

**Shopper Spectrum** transforms raw retail transaction records into customer behavioral segments, revenue and product analytics, and item-based product recommendations[cite: 7, 8, 9, 10]:

* **Data Preprocessing & EDA (`src/data_preprocessing.py`, `notebooks/01_nb.ipynb`):** Cleans raw transaction logs by removing missing `CustomerID` records, duplicate rows, `C`-prefixed cancelled invoices, and non-positive quantities or unit prices, while engineering `TotalAmount` and `YearMonth` features and analyzing revenue trends, top countries, and top products[cite: 7, 9, 10].
* **RFM Customer Segmentation (`src/clustering.py`):** Computes `Recency`, `Frequency`, and `Monetary` metrics per customer across `4,338` active customers, applies `log1p` transformation and scaling, evaluates K-Means (`k = 2..8`) and Agglomerative (Ward) clustering, and maps clusters (`k = 4`) into **High-Value**, **Regular**, **Occasional**, and **At-Risk** segments[cite: 8].
* **Item-to-Item Recommender (`src/recommender.py`):** Computes item-to-item cosine similarity across customer-item interactions across minimum interaction thresholds (`3`, `5`, and `10`) and returns top-N similar product recommendations.
* **Interactive Streamlit Application (`app.py`):** Provides multi-view exploration across **Overview & EDA**, **Customer Segments (RFM)**, and **Product Recommender**.

---

## Pipeline Highlights & Results

* **Data Cleaning:** Reduces `541,909` raw rows (`8` columns) to `392,692` cleaned rows (`10` columns), retaining `72.5%` of raw records after filtering `135,080` missing `CustomerID` rows (`1,454` missing `Description` rows in raw data), `5,268` duplicates, `9,288` `'C'`-prefixed cancellations, `10,624` non-positive `Quantity` rows, and `2,517` non-positive `UnitPrice` rows[cite: 7].
* **EDA & Revenue Metrics:** Tracks `$8,887,208.89` in total revenue, `18,532` unique orders, `4,338` active customers, and `$479.56` average order value, alongside monthly revenue trends, top countries by revenue (led by the United Kingdom), and top products by quantity[cite: 7, 9, 10].
* **Customer Segments (`k = 4`):**
  * **High-Value:** `709` customers (avg. recency `12.1` days, avg. frequency `13.79` orders, avg. monetary `$8,112.93`)[cite: 8]
  * **Regular:** `1,173` customers (avg. recency `70.1` days, avg. frequency `4.11` orders, avg. monetary `$1,804.82`)[cite: 8]
  * **Occasional:** `839` customers (avg. recency `18.2` days, avg. frequency `2.14` orders, avg. monetary `$543.06`)[cite: 8]
  * **At-Risk:** `1,617` customers (avg. recency `182.6` days, avg. frequency `1.32` orders, avg. monetary `$347.85`)[cite: 8]
* **Item Similarity & Saved Artifacts:** Evaluates catalog coverage (`87.95%` at min interactions `3`, `87.67%` at `5`, and `86.94%` at `10`) and exports `rfm_scaler.joblib`, `kmeans_model.joblib`, `cluster_label_map.joblib`, and `item_similarity.joblib` into `models/`[cite: 8].

---

## Project Structure

```text
shopper_spectrum/
├── .gitignore
├── app.py
├── README.md
├── requirements.txt
├── data/
│   ├── processed/
│   │   ├── .gitkeep
│   │   └── cleaned_transactions.parquet
│   └── raw/
│       ├── .gitkeep
│       └── online_retail.csv
├── models/
│   ├── cluster_label_map.joblib
│   ├── item_similarity.joblib
│   ├── kmeans_model.joblib
│   └── rfm_scaler.joblib
├── notebooks/
│   └── 01_nb.ipynb
└── src/
    ├── __init__.py
    ├── clustering.py
    ├── data_preprocessing.py
    └── recommender.py
```

---

## Setup & Usage

1. **Clone the repository and install dependencies:**

   ```bash
   git clone [https://github.com/Brian-Fernandes/shopper_spectrum.git](https://github.com/Brian-Fernandes/shopper_spectrum.git)
   cd shopper_spectrum
   pip install -r requirements.txt
   ```

2. **Place the dataset and generate or refresh artifacts (if needed):**

   * Place `online_retail.csv` inside `data/raw/`.
   * Run `notebooks/01_nb.ipynb` if you want to regenerate `data/processed/cleaned_transactions.parquet` or re-export the `.joblib` artifacts in `models/`.

3. **Run the Streamlit dashboard:**

   ```bash
   streamlit run app.py
   ```