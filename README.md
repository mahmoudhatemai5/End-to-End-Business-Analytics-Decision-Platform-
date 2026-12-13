<div align="center">

# 🛒 End-to-End Business Analytics & Decision Platform

### From raw Olist e-commerce data to a deployed, containerized decision-support app

[![Live demo](https://img.shields.io/badge/Live%20demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://olist-decision-platform.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-models-189AB4)
![MLflow](https://img.shields.io/badge/MLflow-tracking-0194E2?logo=mlflow&logoColor=white)
![Power BI](https://img.shields.io/badge/Power%20BI-Dashboard-F2C811?logo=powerbi&logoColor=black)
![Docker](https://img.shields.io/badge/Docker-CI%20tested-2496ED?logo=docker&logoColor=white)
[![Docker build](https://github.com/mahmoudhatemai5/End-to-End-Business-Analytics-Decision-Platform-/actions/workflows/docker-build.yml/badge.svg)](https://github.com/mahmoudhatemai5/End-to-End-Business-Analytics-Decision-Platform-/actions/workflows/docker-build.yml)

**[🚀 Open the live app](https://olist-decision-platform.streamlit.app/)** · **[📓 Data cleaning notebook](notebooks/olist_data_cleaning_and_merging.ipynb)** · **[🤖 Modelling notebook](notebooks/olist_all_problems_mlflow.ipynb)** · **[📊 Power BI dashboard](dashboards/)**

</div>

> The live app runs on Streamlit Community Cloud and sleeps when idle. The first load can take a minute.

---

## 📑 Table of Contents

1. [Project Overview](#-project-overview)
2. [Business Problems](#-business-problems)
3. [Dataset](#-dataset)
4. [Architecture & Pipeline](#-architecture--pipeline)
5. [What We Built](#-what-we-built)
6. [Results](#-results)
7. [Tech Stack](#-tech-stack)
8. [Repository Structure](#-repository-structure)
9. [Getting Started](#-getting-started)
10. [Deployment & CI](#-deployment--ci)
11. [Dashboards](#-dashboards)
12. [Limitations](#-limitations)
13. [Team](#-team)
14. [Roadmap](#-roadmap)
15. [Acknowledgements](#-acknowledgements)

---

## 📌 Project Overview

This is our **graduation project**: an analytics and machine-learning platform built on the public **Olist Brazilian E-Commerce** dataset. It covers the data lifecycle from raw CSV files to a deployed, containerized app:

1. **Clean and merge** nine raw tables into one order-level dataset.
2. **Train and track** models for five business problems with MLflow.
3. **Serve** the models in a Streamlit app (live on Streamlit Cloud and runnable in Docker).
4. **Report** with a Power BI dashboard.
5. **Verify** the Docker image on every push with GitHub Actions.

The goal is decision support: help an operations or marketplace team see which orders are likely to be late, what shipping will cost, how long delivery will take, how satisfied the customer will be, and which customer segment an order belongs to.

---

## 🎯 Business Problems

| # | Problem | Type | Target | Used in app |
|---|---|---|---|---|
| 1 | **Delivery delay** | Classification | Will the order arrive after the estimated date? | Tab 1 |
| 2 | **Freight cost** | Regression | Expected shipping cost | Tab 2 |
| 3 | **Delivery days** | Regression | Expected actual delivery time | Tab 3 |
| 4 | **Customer segments** | Clustering (K-Means) | Which customer segment the order belongs to | Tab 4 |
| 5 | **Customer satisfaction** | Classification + NLP | Unhappy review probability, and review text to 1-5 stars | Tab 5 |

---

## 📊 Dataset

**Source:** [Brazilian E-Commerce Public Dataset by Olist (Kaggle)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). About 100,000 orders from 2016 to 2018 across Brazilian marketplaces, covering purchase, payment, shipping, delivery and review. All data is anonymized.

| Table | Description | Key columns |
|---|---|---|
| `olist_orders_dataset` | Orders, status and timestamps | `order_id`, `customer_id`, `order_status`, purchase / approved / delivered / estimated dates |
| `olist_order_items_dataset` | Items in each order | `order_id`, `product_id`, `seller_id`, `price`, `freight_value` |
| `olist_order_payments_dataset` | Payments | `order_id`, `payment_type`, `payment_installments`, `payment_value` |
| `olist_order_reviews_dataset` | Customer reviews | `review_id`, `order_id`, `review_score`, `review_comment_message` |
| `olist_customers_dataset` | Customers | `customer_id`, `customer_unique_id`, `customer_city`, `customer_state` |
| `olist_sellers_dataset` | Sellers | `seller_id`, `seller_city`, `seller_state` |
| `olist_products_dataset` | Product attributes | `product_id`, category, weight, dimensions |
| `olist_geolocation_dataset` | Zip codes with coordinates | `zip_code_prefix`, `lat`, `lng` |
| `product_category_name_translation` | Portuguese to English categories | `product_category_name`, `product_category_name_english` |

```mermaid
erDiagram
    CUSTOMERS ||--o{ ORDERS : places
    ORDERS ||--o{ ORDER_ITEMS : contains
    ORDERS ||--o{ ORDER_PAYMENTS : "paid with"
    ORDERS ||--o{ ORDER_REVIEWS : receives
    ORDER_ITEMS }o--|| PRODUCTS : is
    ORDER_ITEMS }o--|| SELLERS : "sold by"
    PRODUCTS }o--|| CATEGORY_TRANSLATION : "named in"
    CUSTOMERS }o--o| GEOLOCATION : "zip prefix"
    SELLERS }o--o| GEOLOCATION : "zip prefix"
```

> `customer_id` is unique per order. `customer_unique_id` identifies the actual person.
>
> Raw data is **not committed** to this repository because of its size. Download it from Kaggle (see [Getting Started](#-getting-started)).

---

## 🏗️ Architecture & Pipeline

```mermaid
flowchart LR
    A[("Olist raw CSVs<br/>9 tables (Kaggle)")] --> B["Data cleaning and merging<br/>notebooks/olist_data_cleaning_and_merging.ipynb"]
    B --> C[("Order-level dataset<br/>one row per delivered order")]
    C --> D["Modelling notebook<br/>5 problems, 2-3 models each"]
    D --> E[["MLflow tracking<br/>params, metrics, models"]]
    D --> F[("artifacts/v2<br/>trained models + preprocessing")]
    F --> G["Streamlit app<br/>app/streamlit_app_all_problems.py"]
    G --> H(["Streamlit Community Cloud<br/>live demo"])
    G --> I(["Docker image<br/>port 8501"])
    J["GitHub Actions"] -. "build + health check on every push" .-> I
    C --> K["Power BI dashboard<br/>dashboards/"]
```

**Modelling flow for each problem**

```mermaid
flowchart LR
    X["Order-level dataset"] --> S["Train / test split"]
    S --> P["Preprocessing<br/>date features, median/mode fill,<br/>one-hot, count encoding"]
    P --> M["2-3 models per problem"]
    M --> V["Evaluate on held-out test set"]
    V --> L["Log to MLflow"]
    V --> Z["Save best artifacts to artifacts/v2"]
```

---

## 🧰 What We Built

### 1. Data cleaning and merging
Notebook: [`notebooks/olist_data_cleaning_and_merging.ipynb`](notebooks/olist_data_cleaning_and_merging.ipynb)

- **Per-table checks** on all nine tables: missing values, duplicates, data types and outliers.
- **Fixes applied**, for example: duplicate geolocation rows dropped, geolocation points outside Brazil removed, zero `payment_installments` set to 1, `not_defined` payment type mapped to `voucher`, missing review comments filled with `unknown`, missing approval times filled from the purchase time, and review response delays above 30 days capped at 30.
- **Feature engineering:** payment approval days, actual delivery days, delivery vs. estimate, `is_delayed` flag, seller handling days, product weight in kg and volume in m3, and the customer-to-seller distance (haversine).
- **Merging** the tables into one order-level dataset (`final_orders_df`).

The notebook was written in Google Colab and reads the CSVs from Google Drive. Change the paths in the first cell to run it elsewhere.

### 2. Modelling with MLflow
Notebook: [`notebooks/olist_all_problems_mlflow.ipynb`](notebooks/olist_all_problems_mlflow.ipynb)

- Five problems, each with at least two models (HistGradientBoosting, XGBoost, RandomForest and K-Means).
- Every run is logged to MLflow (parameters, metrics, models). The tracking database is [`notebooks/mlflow.db`](notebooks/mlflow.db).
- **Data leakage removed (v2):** the delay model was retrained without columns that are only known after delivery, so it predicts from information available at order time.
- **Review text model:** TF-IDF (word and character n-grams) plus Logistic Regression maps a review to 1-5 stars with per-star probabilities. It is trained on the Portuguese Olist reviews, so Portuguese input works best.

### 3. Streamlit decision app
App: [`app/streamlit_app_all_problems.py`](app/streamlit_app_all_problems.py) · [Live demo](https://olist-decision-platform.streamlit.app/)

- One tab per problem: delay, freight cost, delivery days, customer segment, and after-delivery satisfaction with the review-text model.
- The delay, delivery-days and satisfaction tabs compare HistGradientBoosting with XGBoost.
- The user enters order, place, product and payment details. The customer state is derived from the latitude and longitude, and a map shows the points.
- Adjustable decision thresholds for the delay prediction in the sidebar.

### 4. Docker and CI
- [`Dockerfile`](Dockerfile) (Python 3.11 slim, port 8501, built-in health check) and [`docker-compose.yml`](docker-compose.yml).
- [GitHub Actions](.github/workflows/docker-build.yml) builds the image, starts the container and waits for the Streamlit health endpoint on every push.

### 5. Power BI dashboard
- [`dashboards/DEPI FINAL PROJECT POWER done1.pbix`](dashboards/) (open it with Power BI Desktop).

---

## 📈 Results

### Model performance (held-out test set)

Classification, scored on ROC-AUC, PR-AUC and F1:

| Problem | Model | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|---|
| Delivery delay | HistGradientBoosting | 0.8084 | 0.3300 | 0.3788 |
| Delivery delay | XGBoost | 0.8010 | 0.3231 | 0.3766 |
| Customer satisfaction | HistGradientBoosting | 0.7173 | 0.5086 | 0.4571 |
| Customer satisfaction | XGBoost | 0.7185 | 0.5080 | 0.4561 |

Delivery days, on the reduced feature set:

| Split | Model | MAE | RMSE | R2 |
|---|---|---|---|---|
| Random | HistGradientBoosting | 4.290 | 7.544 | 0.343 |
| Random | XGBoost | 4.355 | 7.637 | 0.327 |
| Time-ordered (newest 20%) | HistGradientBoosting | 3.499 | 5.134 | 0.235 |
| Time-ordered (newest 20%) | XGBoost | 3.426 | 5.052 | 0.260 |

| Problem | Model | Metric |
|---|---|---|
| Freight cost (regression) | HistGradientBoosting | MAE 3.46 (RandomForest 4.12) |
| Customer segments | K-Means (2 clusters) | 85% / 15% of orders, see below |

HistGradientBoosting and XGBoost score within 0.01 of each other on every classification metric above.

The delivery-days model uses 12 original columns (38 after encoding): `purchase_month`, `distance_km`, `promised_delivery_days`, `customer_zip_code_prefix`, `customer_lat`, `customer_lng`, `geolocation_lat`, `geolocation_lng`, `seller_zip_code_prefix`, `freight_value`, `payment_approval_days` and `customer_state`.

The v2 artifacts in `artifacts/v2/` were retrained after the notebook run, on that reduced feature set, so the numbers above come from the shipped files rather than from the notebook cell as written.

<p align="center">
  <img src="docs/images/delay_model_comparison.png" alt="Delivery delay model comparison" width="640">
</p>

### Customer segments

K-Means found two segments. The smaller one (about 15% of orders) has much higher order value:

| Segment | Share of orders | Avg. payment value | Avg. items | Avg. price | Avg. freight |
|---|---|---|---|---|---|
| 0 | 84.9% | 103.17 | 1.08 | 85.34 | 17.81 |
| 1 | 15.1% | 479.09 | 1.51 | 428.18 | 50.82 |

All figures are mean values per delivered order, computed on the 96,478 delivered orders only, in raw BRL. They come from `artifacts/insights/segments.csv`, which applies the saved K-Means model to the raw columns.

<p align="center">
  <img src="docs/images/customer_segments_pca.png" alt="Customer segments in PCA space" width="860">
</p>

### What we tried on the delay problem

We tested other model families and class-imbalance fixes to see if the delay model could be beaten.

<p align="center">
  <img src="docs/images/delay_experiments.png" alt="Other model families on the delay problem" width="640">
</p>

- **Other models:** MLP, SVM, LinearSVC and KNN all scored below HistGradientBoosting. PCA did not help any model. (These runs used a reassembled copy of the data, so the numbers differ slightly from the notebook.)
- **Class imbalance (about 8% of orders are late):** SMOTE, ADASYN, undersampling and class weights did not beat the plain model, on both random and time-ordered splits.
- **Random vs. time split:** on a time-ordered split (newest 20% as test) the PR-AUC drops to roughly 0.12, far below the random-split score. Delivery behaviour drifts over time, and this is the main limit of the delay model.
- **Recent-window training, time-decay weights and trend features** did not fix the drift.

---

## 🛠️ Tech Stack

| Area | Tools |
|---|---|
| Data processing | Python, Pandas, NumPy |
| Analysis & visualization | Jupyter / Colab, Matplotlib, Seaborn, Plotly |
| Machine learning | scikit-learn 1.7.2, XGBoost 3.2.0, category_encoders, joblib |
| Experiment tracking | MLflow (SQLite backend) |
| App | Streamlit, PyDeck |
| Business intelligence | Power BI |
| DevOps | Docker, Docker Compose, GitHub Actions, Streamlit Community Cloud |

---

## 📁 Repository Structure

```
End-to-End-Business-Analytics-Decision-Platform-/
├── app/
│   ├── streamlit_app_all_problems.py          # Streamlit app (one tab per problem)
│   ├── ui_theme.py                            # CSS theme: background, cards, tabs, inputs
│   ├── ui_theme_boot.py                       # Applies the theme right after st.set_page_config
│   └── theme_assets.py                        # Background photo (base64) used by ui_theme.py
├── notebooks/
│   ├── olist_data_cleaning_and_merging.ipynb  # Data cleaning, feature engineering, merging
│   ├── olist_all_problems_mlflow.ipynb        # Modelling notebook (MLflow tracking)
│   └── mlflow.db                              # MLflow tracking database (SQLite)
├── artifacts/
│   ├── app_extra.joblib                       # Extra lookup data used by the app
│   ├── preprocess.joblib, segments.joblib     # Original notebook artifacts (segments tab)
│   └── v2/                                    # Trained models + preprocessing used by the app
├── dashboards/
│   └── DEPI FINAL PROJECT POWER done1.pbix    # Power BI dashboard
├── docs/images/                               # Charts used in this README
├── .github/workflows/docker-build.yml         # CI: Docker build and health check
├── .streamlit/config.toml                    # Base dark theme and gold accent
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 🚀 Getting Started

### 1. Clone

```bash
git clone https://github.com/mahmoudhatemai5/End-to-End-Business-Analytics-Decision-Platform-.git
cd End-to-End-Business-Analytics-Decision-Platform-
```

### 2. Run the app locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app_all_problems.py
```

Run from the repository root: the app loads the models from `artifacts/v2` relative to the working directory. The models were saved with scikit-learn 1.7.2, which is pinned in `requirements.txt`.

### 3. Or run with Docker

```bash
docker compose up --build
# or
docker build -t olist-streamlit-app .
docker run --rm -p 8501:8501 olist-streamlit-app
```

Open **http://localhost:8501**. Stop with `Ctrl+C` (Compose: `docker compose down`).

### 4. Re-run the notebooks (optional)

Download the data from [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) into `data/raw/` (git-ignored), or use the Kaggle CLI:

```bash
kaggle datasets download -d olistbr/brazilian-ecommerce -p data/raw --unzip
```

The cleaning notebook reads the nine raw CSVs from a Google Drive folder and builds `final_orders_df` in memory; it does not export a file. The modelling notebook reads `delivered_orders_df.csv` from an absolute path in its first data cell, and again in the v2 section at the end. To re-run end to end, export the merged order-level dataset from the cleaning notebook yourself, save it as `delivered_orders_df.csv`, and point both reads at that file.

---

## ☁️ Deployment & CI

- **Live demo:** [olist-decision-platform.streamlit.app](https://olist-decision-platform.streamlit.app/) (Streamlit Community Cloud).
- **Docker:** the image bundles the app and trained models. It has a health check on Streamlit's `/_stcore/health` endpoint.
- **CI:** [`docker-build.yml`](.github/workflows/docker-build.yml) builds the image, runs the container and waits for a healthy response on every push. Status badge at the top of this page.
- **Theme:** the base dark theme and gold accent come from `.streamlit/config.toml`; the rest of the look is CSS injected by `app/ui_theme.py` (appearance only, no model or input touched).

---

## 📊 Dashboards

The Power BI file in `dashboards/` holds the project dashboard. Open it with Power BI Desktop.

---

## ⚠️ Limitations

- The delay model is affected by **time drift**: it scores well on a random split and much lower on a time-ordered split (see [Results](#-results)).
- The data only contains **delivered orders** for the delay problem, so the model has selection bias.
- The **satisfaction** model uses post-delivery inputs and is not a pre-order predictor.
- The **review text model** is trained on Portuguese reviews. English or Arabic input scores poorly.
- The **delivery-days** model uses 12 original columns (38 after encoding) instead of the full feature set, so it is smaller and faster but sees less information than the notebook version.

---

## 👥 Team

| Name | Role | GitHub |
|---|---|---|
| Mahmoud Hatem Atiya | Supervised Machine Learning, Preprocessing & Deployment | [@mahmoudhatemai5](https://github.com/mahmoudhatemai5) |
| Esraa Ashraf Abdelmoaty | Unsupervised Machine Learning | [@EsraaAshraf20](https://github.com/EsraaAshraf20) |
| Malak Fayez Kamal | Data Cleaning & Visualization | [@MALAK2005-DEBUG](https://github.com/MALAK2005-DEBUG) |
| Aliaa Ibrahim Ali | Data Cleaning & Power BI | [@Aliaaibrahim5](https://github.com/Aliaaibrahim5) |
| Mazen Mahmoud Ibrahim Elgendy | Deployment | [@mazenelgendy919-droid](https://github.com/mazenelgendy919-droid) |

**Year:** 2026

---

## 🗺️ Roadmap

- [x] Project setup & dataset selection
- [x] Data quality checks and cleaning
- [x] Data merging and feature engineering
- [x] Models for five business problems with MLflow tracking
- [x] Streamlit app (live) and Docker image
- [x] CI: Docker build and health check
- [x] Power BI dashboard

---

## 📄 Acknowledgements

- Dataset: *Brazilian E-Commerce Public Dataset by Olist*, released on Kaggle under **CC BY-NC-SA 4.0**. All credit for the data goes to Olist and the Kaggle community. It is used here for **educational, non-commercial purposes only**.

---

<div align="center">

⭐ If you find this project useful, please give it a star!

</div>
