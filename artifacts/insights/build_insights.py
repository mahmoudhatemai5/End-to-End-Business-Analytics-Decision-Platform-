"""
Build the small aggregate tables behind the app's "6) Insights" tab.

Input : delivered_orders_df.csv (96,478 delivered Olist orders, 49 columns) - the
        team's modelling file, the same one the notebooks start from.
Output: the CSV files in this folder (a few KB each), so the Streamlit app never
        has to touch the 68 MB raw file at runtime.

Run:
    python artifacts/insights/build_insights.py path/to/delivered_orders_df.csv

Every number the tab shows comes from one of these files, and every file is a plain
group-by of that input, so the tab can be rebuilt exactly:

    is_delayed           1 if the order arrived after the promised date
    promised_days        actual_delivery_days - delivery_vs_estimated
                         (delivery_vs_estimated is negative when the order was early)
    days_vs_promise      delivery_vs_estimated: < 0 early, > 0 late

The two customer segments are the ones the app's tab 4 already uses: the saved
KMeans model in artifacts/segments.joblib (2 clusters, "Regular" / "High Spenders"),
applied to every order with the same preprocessing steps the app uses.
"""
import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")  # sklearn version chatter from the older pickles

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))


def pct(s):
    return (s * 100).round(2)


def load(csv_path):
    df = pd.read_csv(csv_path, parse_dates=["order_purchase_timestamp"])
    df["promised_days"] = df["actual_delivery_days"] - df["delivery_vs_estimated"]
    df["days_vs_promise"] = df["delivery_vs_estimated"]
    df["is_late"] = df["is_delayed"].astype(int)
    df["review_le3"] = (df["review_score"] <= 3).astype("float")
    df["review_le3"] = df["review_le3"].where(df["review_score"].notna())
    return df


# --------------------------------------------------------------- segments
def segment_labels(df):
    """Apply the app's own segments model (artifacts/segments.joblib) to every order."""
    bundle = joblib.load(os.path.join(REPO, "artifacts", "preprocess.joblib"))
    pack = joblib.load(os.path.join(REPO, "artifacts", "segments.joblib"))

    tmpl = bundle["raw_template"]
    n = len(df)
    r = pd.DataFrame(np.tile(tmpl.values, (n, 1)), columns=tmpl.columns)
    for c in r.columns:
        if c in df.columns:
            r[c] = df[c].values
    dt = df["order_purchase_timestamp"]
    r["purchase_month"] = dt.dt.month.values
    r["purchase_dayofweek"] = dt.dt.dayofweek.values
    r["purchase_hour"] = dt.dt.hour.values
    r["promised_delivery_days"] = df["promised_days"].values

    num_in = list(bundle["num_imputer"].feature_names_in_)
    r[num_in] = bundle["num_imputer"].transform(r[num_in].astype(float))
    ohe_cols = bundle["ohe_cols"]
    enc = bundle["oh"].transform(r[ohe_cols])
    enc_df = pd.DataFrame(enc, columns=bundle["oh"].get_feature_names_out(ohe_cols), index=r.index)
    r = r.drop(columns=ohe_cols).join(enc_df)
    r = r.drop(columns=bundle["id_cols"], errors="ignore")
    fc = bundle["freq_cols"]
    r[fc] = bundle["count_encoder"].transform(r[fc])
    sc = bundle["scaler"]
    cols_sc = list(sc.feature_names_in_)
    r[cols_sc] = sc.transform(r[cols_sc].astype(float))

    X = r[list(pack["cols"])].clip(-5, 5)
    k = pack["model"].predict(X)
    return np.array([pack["names"][int(i)] for i in k]), pack


# --------------------------------------------------------------- tables
def main(csv_path, out_dir):
    df = load(csv_path)
    os.makedirs(out_dir, exist_ok=True)
    wrote = {}

    def save(name, frame):
        path = os.path.join(out_dir, name)
        frame.to_csv(path, index=False, float_format="%.4f")
        wrote[name] = (len(frame), os.path.getsize(path))
        print(f"\n== {name}  rows={len(frame)}  bytes={os.path.getsize(path)}")
        print(frame.head(30).to_string(index=False))

    # 1. headline numbers ---------------------------------------------------
    review = df["review_score"].dropna()
    # the cleaning step wrote the literal "unknown" where the customer left no
    # comment, so "has_review_comment" is 1 for every row and cannot be used.
    no_comment = (df["review_comment_message"].astype(str).str.strip().str.lower()
                  .isin(["unknown", "", "nan"]))
    ov = pd.DataFrame([
        ("orders", "Delivered orders", len(df), "orders"),
        ("late_orders", "Orders delivered late", int(df["is_late"].sum()), "orders"),
        ("late_rate", "Late rate", round(df["is_late"].mean() * 100, 2), "%"),
        ("mean_delivery_days", "Mean delivery time", round(df["actual_delivery_days"].mean(), 2), "days"),
        ("median_delivery_days", "Median delivery time", round(df["actual_delivery_days"].median(), 2), "days"),
        ("mean_vs_promise", "Mean days vs promise (negative = early)", round(df["days_vs_promise"].mean(), 2), "days"),
        ("median_vs_promise", "Median days vs promise", round(df["days_vs_promise"].median(), 2), "days"),
        ("mean_review", "Mean review score", round(review.mean(), 2), "stars"),
        ("share_review_le3", "Reviews at 3 stars or below", round((review <= 3).mean() * 100, 2), "%"),
        ("share_no_comment", "Orders with no review comment", round(no_comment.mean() * 100, 2), "%"),
        ("mean_order_value", "Mean order value", round(df["total_payment_value"].mean(), 2), "BRL"),
        ("mean_freight", "Mean freight", round(df["freight_value"].mean(), 2), "BRL"),
        ("mean_distance", "Mean seller-to-customer distance", round(df["distance_km"].mean(), 1), "km"),
    ], columns=["key", "label", "value", "unit"])
    save("overview.csv", ov)

    # 2. delay by customer state -------------------------------------------
    g = df.groupby("customer_state")
    st = pd.DataFrame({
        "orders": g.size(),
        "delay_rate_pct": pct(g["is_late"].mean()),
        "mean_delivery_days": g["actual_delivery_days"].mean().round(2),
        "median_delivery_days": g["actual_delivery_days"].median().round(2),
        "mean_days_vs_promise": g["days_vs_promise"].mean().round(2),
        "mean_distance_km": g["distance_km"].mean().round(1),
        "mean_freight_brl": g["freight_value"].mean().round(2),
    }).reset_index().sort_values("delay_rate_pct", ascending=False)
    st["share_of_orders_pct"] = pct(st["orders"] / len(df))
    save("state_delay.csv", st)

    # 3. distance bands -----------------------------------------------------
    d_edges = [0, 50, 100, 200, 400, 700, 1000, 1500, np.inf]
    d_lab = ["0-50 km", "50-100 km", "100-200 km", "200-400 km", "400-700 km",
             "700-1000 km", "1000-1500 km", "1500+ km"]
    df["dist_band"] = pd.cut(df["distance_km"], d_edges, labels=d_lab, right=False)
    g = df.groupby("dist_band", observed=True)
    db = pd.DataFrame({
        "orders": g.size(),
        "delay_rate_pct": pct(g["is_late"].mean()),
        "mean_delivery_days": g["actual_delivery_days"].mean().round(2),
        "mean_days_vs_promise": g["days_vs_promise"].mean().round(2),
        "mean_freight_brl": g["freight_value"].mean().round(2),
        "median_freight_brl": g["freight_value"].median().round(2),
        "mean_price_brl": g["price"].mean().round(2),
        "mean_weight_kg": g["product_weight_kg"].mean().round(2),
    })
    df["_freight_pct"] = df["freight_value"] / df["price"].replace(0, np.nan)
    db["freight_pct_of_price"] = pct(df.groupby("dist_band", observed=True)["_freight_pct"].mean())
    db = db.reset_index().rename(columns={"dist_band": "band"})
    db["distance_min_km"] = d_edges[:-1]
    db["distance_max_km"] = [x if np.isfinite(x) else None for x in d_edges[1:]]
    save("distance_bands.csv", db)

    # 4. promised-days bands ------------------------------------------------
    p_edges = [0, 10, 15, 20, 25, 30, np.inf]
    p_lab = ["under 10", "10-15", "15-20", "20-25", "25-30", "30+"]
    df["prom_band"] = pd.cut(df["promised_days"], p_edges, labels=p_lab, right=False)
    g = df.groupby("prom_band", observed=True)
    pb = pd.DataFrame({
        "orders": g.size(),
        "delay_rate_pct": pct(g["is_late"].mean()),
        "mean_actual_days": g["actual_delivery_days"].mean().round(2),
        "mean_days_vs_promise": g["days_vs_promise"].mean().round(2),
        "share_of_orders_pct": pct(g.size() / len(df)),
    }).reset_index().rename(columns={"prom_band": "band"})
    pb["promised_min_days"] = p_edges[:-1]
    pb["promised_max_days"] = [x if np.isfinite(x) else None for x in p_edges[1:]]
    save("promised_bands.csv", pb)

    # 5. review score distribution -----------------------------------------
    # 114 reviews carry a half star (1.5 / 2.5 / 3.5 / 4.5); they are folded to the
    # nearest whole star so the chart reads as the five-star scale the app uses.
    rs = df["review_score"].dropna().round(0).astype(int)
    rv = rs.value_counts().reindex([1, 2, 3, 4, 5]).fillna(0).astype(int)
    rvdf = pd.DataFrame({"review_score": [1, 2, 3, 4, 5], "orders": rv.values})
    rvdf["share_pct"] = (rvdf["orders"] / rvdf["orders"].sum() * 100).round(2)
    rvdf["cumulative_share_pct"] = rvdf["share_pct"].cumsum().round(2)
    save("review_scores.csv", rvdf)

    # 6. review score vs how late the order was -----------------------------
    l_edges = [-np.inf, -7, -3, 0, 3, 7, np.inf]
    l_lab = ["7+ days early", "3-7 days early", "0-3 days early",
             "0-3 days late", "3-7 days late", "7+ days late"]
    df["late_band"] = pd.cut(df["days_vs_promise"], l_edges, labels=l_lab, right=True)
    sub = df[df["review_score"].notna()].copy()
    sub["one_star"] = (sub["review_score"] == 1).astype(float)
    g = sub.groupby("late_band", observed=True)
    lb = pd.DataFrame({
        "orders_with_review": g.size(),
        "mean_review": g["review_score"].mean().round(2),
        "share_3_or_below_pct": pct(g["review_le3"].mean()),
        "share_1_star_pct": pct(g["one_star"].mean()),
    }).reset_index().rename(columns={"late_band": "band"})
    save("review_vs_lateness.csv", lb)

    # 7. delay by product category (real volume only) ----------------------
    g = df.groupby("product_category_name")
    cats = pd.DataFrame({
        "orders": g.size(),
        "delay_rate_pct": pct(g["is_late"].mean()),
        "mean_delivery_days": g["actual_delivery_days"].mean().round(2),
        "mean_days_vs_promise": g["days_vs_promise"].mean().round(2),
        "mean_freight_brl": g["freight_value"].mean().round(2),
        "mean_price_brl": g["price"].mean().round(2),
        "mean_distance_km": g["distance_km"].mean().round(1),
        "mean_review": g["review_score"].mean().round(2),
    }).reset_index()
    cats = cats[cats["orders"] >= 500].sort_values("delay_rate_pct", ascending=False)
    cats["share_of_orders_pct"] = pct(cats["orders"] / len(df))
    save("category_delay.csv", cats)

    # 8. monthly volume and delay rate -------------------------------------
    df["month"] = df["order_purchase_timestamp"].dt.to_period("M").astype(str)
    g = df.groupby("month")
    mo = pd.DataFrame({
        "orders": g.size(),
        "delay_rate_pct": pct(g["is_late"].mean()),
        "mean_delivery_days": g["actual_delivery_days"].mean().round(2),
        "mean_days_vs_promise": g["days_vs_promise"].mean().round(2),
    }).reset_index()
    # three 2016 months carry 1, 265 and 1 orders: too thin to plot a rate from
    mo = mo[mo["orders"] >= 300].reset_index(drop=True)
    save("monthly_trend.csv", mo)

    # 9. payment mix -------------------------------------------------------
    d = df.copy()
    d["payment_type"] = d["payment_type"].fillna("not recorded")
    g = d.groupby("payment_type")
    pm = pd.DataFrame({
        "orders": g.size(),
        "share_pct": pct(g.size() / len(d)),
        "mean_payment_brl": g["total_payment_value"].mean().round(2),
        "median_payment_brl": g["total_payment_value"].median().round(2),
        "mean_installments": g["payment_installments_max"].mean().round(2),
        "delay_rate_pct": pct(g["is_late"].mean()),
    }).reset_index().sort_values("orders", ascending=False)
    save("payment_mix.csv", pm)

    # 10. the two customer segments ---------------------------------------
    labels, pack = segment_labels(df)
    df["segment"] = labels
    g = df.groupby("segment")
    sg = pd.DataFrame({
        "orders": g.size(),
        "share_pct": pct(g.size() / len(df)),
        "mean_payment_brl": g["total_payment_value"].mean().round(2),
        "mean_price_brl": g["price"].mean().round(2),
        "mean_freight_brl": g["freight_value"].mean().round(2),
        "mean_items": g["total_items"].mean().round(2),
        "mean_installments": g["payment_installments_max"].mean().round(2),
        "delay_rate_pct": pct(g["is_late"].mean()),
        "mean_delivery_days": g["actual_delivery_days"].mean().round(2),
        "mean_review": g["review_score"].mean().round(2),
    }).reset_index().sort_values("orders", ascending=False)
    save("segments.csv", sg)

    meta = {
        "source_file": os.path.basename(csv_path),
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "segment_model": "artifacts/segments.joblib (KMeans, 2 clusters) + artifacts/preprocess.joblib",
        "segment_sizes_in_artifact": pack["sizes"],
        "files": {k: {"rows": v[0], "bytes": v[1]} for k, v in wrote.items()},
    }
    with open(os.path.join(out_dir, "build_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print("\n== build_meta.json")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "delivered_orders_df.csv", HERE)
  
