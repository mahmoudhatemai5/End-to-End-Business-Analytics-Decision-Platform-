
"""
Olist predictor (Streamlit) - v3
  1) Delivery delay (LEAKAGE-FREE)   2) Freight cost   3) Delivery days
  4) Customer segments               5) After delivery: satisfaction + review-text model
  6) Insights: the analysis behind the project as Plotly charts (artifacts/insights/*.csv)

What's new in v3:
  - Delay model no longer uses review_score / has_review_comment / seller_handling_days
    (they are only known after the order). Delivery days no longer uses seller_handling_days.
  - New freight, delivery-days and delay models (artifacts/v2/).
  - Review message -> stars uses a REAL trained model (TF-IDF + logistic regression on the
    Olist comments) instead of the keyword analyzer.
  - Every problem has 2-3 models (delay: HistGradientBoosting / XGBoost / RandomForest; freight, days, satisfaction:
    HistGradientBoosting / RandomForest), each tab has a Predict button.
  - Only tab 4 (segments) still uses the original notebook artifacts in artifacts/.

Run:
    pip install streamlit joblib scikit-learn xgboost category_encoders matplotlib pandas pydeck plotly
    streamlit run streamlit_app_all_problems.py

Needs artifacts/v2/ (incl. state_points.csv, used to derive the state from coordinates) (created by the v2 section at the end of the notebook) next to this file.
Tab 4 (segments) also needs the original artifacts/ files from the notebook.
Tab 6 reads the small aggregate tables in artifacts/insights/ (built once from
    delivered_orders_df.csv by artifacts/insights/build_insights.py).
"""
import ui_theme_boot  # noqa: E402
import math
import os
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Olist Order Predictor", page_icon="📦", layout="wide")

ART_DIR = os.environ.get("ART_DIR", "artifacts")
V2_DIR = os.path.join(ART_DIR, "v2")
sys.path.insert(0, V2_DIR)
try:
    import prep_v2 as P
except Exception as e:  # noqa
    st.error(f"Could not find `{V2_DIR}/prep_v2.py`. Run the v2 section of the notebook first.\n\n{e}")
    st.stop()
COLORS = {"HistGradientBoosting": "#378ADD", "RandomForest": "#2E9E6B", "XGBoost": "#D85A30"}


# ---------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading models...")
def load_v2(v2_dir):
    out = {n: joblib.load(os.path.join(v2_dir, f)) for n, f in
           [("bundle", "preprocess_v2.joblib"), ("delay", "delay_v2.joblib"), ("freight", "freight_v2.joblib"),
            ("days", "days_v2.joblib"), ("sat", "satisfaction_v2.joblib"), ("text", "review_text_model.joblib")]}
    return out


try:
    V2 = load_v2(V2_DIR)
except Exception as e:
    st.error(f"Could not load the v2 artifacts from `{V2_DIR}`. Run the v2 section at the end of the notebook.\n\n{e}")
    st.stop()
B = V2["bundle"]
MED = B["medians"]
LV = B["ohe_levels"]


# ---- original notebook artifacts (only for tab 4 segments and tab 5 satisfaction)
OLD = {"segments": "segments.joblib", "satisfaction": "satisfaction.joblib"}


@st.cache_resource(show_spinner="Loading original artifacts...")
def load_old(art_dir):
    out = {"bundle": None, "extra": None}
    p = os.path.join(art_dir, "preprocess.joblib")
    out["bundle"] = joblib.load(p) if os.path.exists(p) else None
    p = os.path.join(art_dir, "app_extra.joblib")
    out["extra"] = joblib.load(p) if os.path.exists(p) else None
    for k, f in OLD.items():
        p = os.path.join(art_dir, f)
        out[k] = joblib.load(p) if os.path.exists(p) else None
    return out


OLDA = load_old(ART_DIR)
bundle = OLDA["bundle"]
extra = OLDA["extra"]


def need_old_pack(key):
    if OLDA.get(key) is None or bundle is None or extra is None:
        st.info("This tab uses the original notebook artifacts (`artifacts/preprocess.joblib`, "
                f"`{OLD[key]}`, `app_extra.joblib`). They were not found next to the app.")
        return None
    return OLDA[key]


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance between two lat/lng points."""
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def show_route_map(cust_lat, cust_lng, geo_lat, geo_lng):
    """Seller + customer on a map, with a line between them. Falls back to st.map."""
    pts = pd.DataFrame([
        {"lat": cust_lat, "lon": cust_lng, "place": "Customer"},
        {"lat": geo_lat, "lon": geo_lng, "place": "Seller"},
    ])
    try:
        import pydeck as pdk
        scatter = pdk.Layer(
            "ScatterplotLayer", data=pts, get_position=["lon", "lat"],
            get_fill_color=[55, 138, 221], get_radius=2500, radius_min_pixels=3, radius_max_pixels=6, pickable=True)
        arc = pdk.Layer(
            "ArcLayer",
            data=pd.DataFrame([{"slon": geo_lng, "slat": geo_lat, "dlon": cust_lng, "dlat": cust_lat}]),
            get_source_position=["slon", "slat"], get_target_position=["dlon", "dlat"],
            get_source_color=[216, 90, 48], get_target_color=[55, 138, 221], get_width=3)
        view = pdk.ViewState(latitude=(cust_lat + geo_lat) / 2, longitude=(cust_lng + geo_lng) / 2,
                             zoom=3.1, pitch=0)
        st.pydeck_chart(pdk.Deck(layers=[arc, scatter], initial_view_state=view,
                                 tooltip={"text": "{place}"}))
    except Exception:
        st.map(pts)


def simple_line(x, y, xlabel, ylabel, title, vline=None, hline=None, color="#378ADD"):
    """One clean curve, current value marked. Nothing else."""
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(x, y, color=color, lw=2.5)
    if vline is not None:
        ax.axvline(vline, color="gray", ls="--", lw=1)
    if hline is not None:
        ax.axhline(hline, color="#D85A30", ls="--", lw=1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=10)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)



# ---------------------------------------------------------------- original-notebook preprocessing (tabs 4 and 5 only)
def _build_full_old(inputs):
    r = bundle["raw_template"].copy()
    for k, v in inputs.items():
        r[k] = v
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
    cols = list(sc.feature_names_in_)
    r[cols] = sc.transform(r[cols].astype(float))
    return r


def _build_cols_old(inputs, cols):
    return _build_full_old(inputs)[list(cols)]



# ---------------------------------------------------------------- feature building (v2)
def build_v2(rows, cols):
    """rows: list of dicts of raw inputs -> DataFrame with the model's columns (same steps as the notebook v2 section)."""
    recs = []
    for r in rows:
        base = dict(MED)
        base.update({"order_status": "delivered"})
        base.update(r)
        recs.append(base)
    return P.transform(pd.DataFrame(recs), B)[list(cols)]


def predict_delay(rows):
    pk = V2["delay"]
    X = build_v2(rows, pk["cols"])
    return {n: m.predict_proba(X)[:, 1] for n, m in pk["models"].items()}


def predict_reg(key, rows):
    """Regression pack with several models -> {model name: predictions in original units}."""
    pk = V2[key]
    X = build_v2(rows, pk["cols"])
    out = {}
    for n, mm in pk["models"].items():
        p = mm["model"].predict(X)
        out[n] = np.expm1(p) if mm["log_target"] else p
    return out


def predict_sat(rows):
    pk = V2["sat"]
    X = build_v2(rows, pk["cols"])
    return {n: m.predict_proba(X)[:, 1] for n, m in pk["models"].items()}


def predict_button(key):
    """Predict button: results stay on screen after the first click (like the original app)."""
    if st.button("Predict", type="primary", key=f"btn_{key}"):
        st.session_state[f"done_{key}"] = True
    return st.session_state.get(f"done_{key}", False)


def multi_line(x, series, xlabel, ylabel, title, vline=None, hline=None):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for n, y in series.items():
        ax.plot(x, y, label=n, color=COLORS.get(n, "#378ADD"), lw=2.5)
    if vline is not None:
        ax.axvline(vline, color="gray", ls="--", lw=1)
    if hline is not None:
        ax.axhline(hline, color="#D85A30", ls="--", lw=1)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel); ax.set_title(title); ax.legend(frameon=False, fontsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("Settings")
all_models = [m for m in V2["delay"]["models"].keys() if m != "RandomForest"]  # RandomForest removed from the delay comparison
chosen = st.sidebar.multiselect("Delay models to compare", all_models, default=all_models)
thr_mode = st.sidebar.radio("Delay threshold", ["Balanced (best F1)", "Catch more delays (recall-focused)"])
thr_key = "thresholds" if thr_mode.startswith("Balanced") else "thresholds_recall"
thresholds = {}
st.sidebar.subheader("Delay decision thresholds")
for n in chosen:
    thresholds[n] = st.sidebar.slider(n, 0.01, 0.99, float(min(max(V2["delay"][thr_key][n], 0.01), 0.99)), 0.01,
                                      key=f"thr_{n}_{thr_key}")
st.sidebar.caption("The delay models use only information known when the order is placed (no review, no seller handling time).")

# ---------------------------------------------------------------- helpers
def dv(k, fallback=0.0):
    v = MED.get(k, fallback)
    return float(v) if v == v else float(fallback)


_ni = st.number_input


def number_input(label, lo, hi, val, step=None, **kw):
    """number_input that never crashes when the default is outside the range."""
    val = float(min(max(val, lo), hi))
    return _ni(label, lo, hi, val, step, **kw)



# ---------------------------------------------------------------- inputs (grouped, each field asked once)
st.title("📦 Olist order predictor")
st.caption("Fill the order details once below. Each tab answers one question about the order. "
           "Review-related inputs live only in the last tab (they only exist after delivery).")

st.header("Order")
o1, o2, o3 = st.columns(3)
with o1:
    purchase_date = st.date_input("Purchase date", pd.Timestamp("2018-03-15"))
    purchase_hour = st.slider("Purchase hour", 0, 23, 12)
with o2:
    promised_days = st.slider("Promised delivery days", 1.0, 90.0,
                              float(np.clip(dv("promised_delivery_days", 22), 1, 90)), 0.5)
    total_items = number_input("Total items", 1.0, 30.0, max(1.0, dv("total_items", 1)), 1.0)
with o3:
    num_sellers = number_input("Unique sellers", 1.0, 10.0, max(1.0, dv("num_unique_sellers", 1)), 1.0)
    payment_type = st.selectbox("Payment type", LV["payment_type"])


@st.cache_data(show_spinner=False)
def _state_points(v2_dir):
    p = os.path.join(v2_dir, "state_points.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def state_from_coords(lat, lng, options):
    """Brazilian state of a lat/lng: the state of the nearest real Olist location (artifacts/v2/state_points.csv)."""
    pts = _state_points(V2_DIR)
    if pts is None:
        return options[0]
    d2 = (pts["lat"].values - lat) ** 2 + ((pts["lng"].values - lng) * np.cos(np.radians(lat))) ** 2
    st_ = str(pts["s"].values[int(np.argmin(d2))])
    return st_ if st_ in options else options[0]


st.header("Places & distance")
m1, m2 = st.columns([1, 1])
with m1:
    l1, l2 = st.columns(2)
    with l1:
        st.markdown("**Customer**")
        cust_lat = number_input("Customer latitude", -35.0, 6.0, dv("customer_lat", -22.9), format="%.4f")
        cust_lng = number_input("Customer longitude", -75.0, -30.0, dv("customer_lng", -48.0), format="%.4f")
        customer_state = state_from_coords(cust_lat, cust_lng, LV["customer_state"])
        st.info(f"Customer state (from coordinates): **{customer_state}**")
    with l2:
        st.markdown("**Seller**")
        geo_lat = number_input("Seller latitude", -35.0, 6.0, dv("geolocation_lat", -22.9), format="%.4f")
        geo_lng = number_input("Seller longitude", -75.0, -30.0, dv("geolocation_lng", -46.6), format="%.4f")
        seller_state = state_from_coords(geo_lat, geo_lng, LV["seller_state"])
        st.info(f"Seller state (from coordinates): **{seller_state}**")
    auto_distance = haversine_km(cust_lat, cust_lng, geo_lat, geo_lng)
    manual_distance = st.checkbox("Enter the distance manually instead", value=False)
    if manual_distance:
        distance = number_input("Distance seller → customer (km)", 0.0, 9000.0,
                                min(9000.0, max(0.0, auto_distance)), 10.0)
    else:
        distance = auto_distance
        st.success(f"Distance seller → customer: **{auto_distance:,.0f} km** (computed from the coordinates)")
with m2:
    show_route_map(cust_lat, cust_lng, geo_lat, geo_lng)

st.header("Product & price")
p1, p2, p3 = st.columns(3)
with p1:
    price = number_input("Price", 0.0, 10000.0, dv("price", 75), 5.0)
    freight = number_input("Freight value", 0.0, 1000.0, dv("freight_value", 16), 1.0)
with p2:
    weight = number_input("Product weight (kg)", 0.0, 50.0, dv("product_weight_kg", 0.8), 0.1)
    volume = number_input("Product volume (m3)", 0.0, 2.0, dv("product_volume_m3", 0.01), 0.001, format="%.4f")
with p3:
    photos = number_input("Product photos", 1.0, 20.0, max(1.0, dv("product_photos_qty", 1)), 1.0)
    cat_counts = B["count_maps"]["product_category_name"]
    cats = sorted(cat_counts, key=lambda k: -cat_counts[k])
    category = st.selectbox("Product category", cats)

st.header("Payment")
q1, q2, q3 = st.columns(3)
with q1:
    total_payment = number_input("Total payment value", 0.0, 20000.0, dv("total_payment_value", 110), 5.0)
with q2:
    num_payments = number_input("Number of payments", 1.0, 30.0, max(1.0, dv("num_payments", 1)), 1.0)
    installments = number_input("Max installments", 1.0, 30.0, max(1.0, dv("payment_installments_max", 2)), 1.0)
with q3:
    approval_days = number_input("Payment approval (days)", 0.0, 30.0, dv("payment_approval_days", 0.35), 0.1)

with st.expander("Advanced (zip codes and cities)"):
    b1, b2 = st.columns(2)
    seller_zip = number_input("Seller zip prefix", 0.0, 99999.0, dv("seller_zip_code_prefix", 10000), 1.0)
    cust_zip = number_input("Customer zip prefix", 0.0, 99999.0, dv("customer_zip_code_prefix", 10000), 1.0)
    cc, sc = B["count_maps"]["customer_city"], B["count_maps"]["seller_city"]
    ccities = sorted(cc, key=lambda k: -cc[k]); scities = sorted(sc, key=lambda k: -sc[k])
    cust_city = b1.selectbox("Customer city", ccities)
    seller_city = b2.selectbox("Seller city", scities)


def make_inputs(promised=None, **over):
    promised = promised_days if promised is None else promised
    ts = pd.Timestamp(purchase_date) + pd.Timedelta(hours=int(purchase_hour))
    d_ = {
        "order_status": "delivered",
        "order_purchase_timestamp": ts,
        "order_estimated_delivery_date": ts + pd.Timedelta(days=float(promised)),
        "total_items": total_items, "num_unique_sellers": num_sellers,
        "customer_state": customer_state, "seller_state": seller_state,
        "price": price, "freight_value": freight,
        "product_weight_kg": weight, "product_volume_m3": volume, "product_photos_qty": photos,
        "distance_km": distance, "payment_type": payment_type,
        "total_payment_value": total_payment, "num_payments": num_payments,
        "payment_installments_max": installments, "payment_approval_days": approval_days,
        "customer_lat": cust_lat, "customer_lng": cust_lng, "geolocation_lat": geo_lat, "geolocation_lng": geo_lng,
        "seller_zip_code_prefix": seller_zip, "customer_zip_code_prefix": cust_zip,
        "product_category_name": category, "customer_city": cust_city, "seller_city": seller_city,
    }
    d_.update(over)
    return d_


def old_inputs(**over):
    """Inputs for the ORIGINAL notebook artifacts (segments / satisfaction tabs)."""
    ts = pd.Timestamp(purchase_date) + pd.Timedelta(hours=int(purchase_hour))
    d_ = make_inputs(**over)
    d_.update({"purchase_dayofweek": ts.dayofweek, "purchase_hour": ts.hour, "purchase_month": ts.month,
               "promised_delivery_days": float(promised_days),
               "seller_handling_days": float(bundle["defaults"].get("seller_handling_days", 2.0)) if bundle else 2.0,
               "review_score": np.nan, "has_review_comment": 0})
    d_.update(over)
    return d_


# ---------------------------------------------------------------- insights helpers (tab 6)
# Every chart in tab 6 reads one small aggregate table from artifacts/insights/.
# The tables are built once from the team's delivered_orders_df.csv by
# artifacts/insights/build_insights.py, so the tab never needs the 68 MB raw file.
INSIGHTS_DIR = os.path.join(ART_DIR, "insights")
IN_GOLD = "#D8B46A"
IN_GOLD_SOFT = "#EFDCB2"
IN_TEXT = "#F4EFE4"
IN_MUTED = "#BCB4A3"
IN_ORANGE = "#D85A30"
IN_BLUE = "#378ADD"
IN_GREEN = "#2E9E6B"
IN_GRID = "rgba(216,180,106,0.13)"
IN_ACCENT_AXIS = "rgba(216,180,106,0.22)"
PLOTLY_CONFIG = {"displayModeBar": False}

# Readable names for the Olist category codes. The CSV keeps the raw code; this is display only.
CATEGORY_LABELS = {
    "auto": "Auto",
    "baby": "Baby",
    "bed_bath_table": "Bed, bath & table",
    "computers_accessories": "Computers & accessories",
    "consoles_games": "Consoles & games",
    "construction_tools_construction": "Construction tools",
    "cool_stuff": "Cool stuff",
    "electronics": "Electronics",
    "fashion_bags_accessories": "Fashion bags & accessories",
    "furniture_decor": "Furniture & decor",
    "garden_tools": "Garden tools",
    "health_beauty": "Health & beauty",
    "home_appliances": "Home appliances",
    "housewares": "Housewares",
    "luggage_accessories": "Luggage & accessories",
    "musical_instruments": "Musical instruments",
    "office_furniture": "Office furniture",
    "perfumery": "Perfumery",
    "pet_shop": "Pet shop",
    "small_appliances": "Small appliances",
    "sports_leisure": "Sports & leisure",
    "stationery": "Stationery",
    "telephony": "Telephony",
    "toys": "Toys",
    "watches_gifts": "Watches & gifts",
    "Unknown": "Category missing",
}


def category_label(code):
    """Display name for a product category code (falls back to the code with underscores removed)."""
    return CATEGORY_LABELS.get(code, str(code).replace("_", " ").capitalize())


try:  # plotly is only needed by tab 6: a missing install must not break the other tabs
    import plotly.graph_objects as go
    HAVE_PLOTLY = True
except Exception:  # noqa: BLE001
    go = None
    HAVE_PLOTLY = False


@st.cache_data(show_spinner=False)
def insight_table(name, ins_dir):
    """One aggregate table from artifacts/insights (a few KB each)."""
    return pd.read_csv(os.path.join(ins_dir, name))


def insight(name):
    return insight_table(name, INSIGHTS_DIR)


def insight_overview():
    ov = insight("overview.csv")
    return {r.key: r.value for r in ov.itertuples()}


def insight_layout(fig, title, height=330, legend=False):
    """Dark, transparent chart surface with the app's gold accent (not a plotly default theme)."""
    fig.update_layout(
        template="none",
        paper_bgcolor="rgba(6,10,17,0.42)",
        plot_bgcolor="rgba(6,10,17,0.18)",
        font=dict(color=IN_TEXT, size=12),
        margin=dict(l=10, r=34, t=52, b=10),
        height=height,
        bargap=0.3,
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(color=IN_MUTED, size=11)),
        hoverlabel=dict(bgcolor="#0C141F", bordercolor=IN_GOLD, font=dict(color=IN_TEXT, size=12)),
        title=dict(text=title, x=0.008, xanchor="left", y=0.97, yanchor="top",
                   font=dict(color=IN_GOLD_SOFT, size=15)),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=IN_ACCENT_AXIS, automargin=True,
                     tickfont=dict(color=IN_MUTED, size=11), title_font=dict(color=IN_MUTED, size=11))
    fig.update_yaxes(gridcolor=IN_GRID, zeroline=False, showline=False, automargin=True,
                     tickfont=dict(color=IN_MUTED, size=11), title_font=dict(color=IN_MUTED, size=11))
    return fig


def show_insight(fig):
    try:
        st.plotly_chart(fig, width="stretch", theme=None, config=PLOTLY_CONFIG)
    except TypeError:  # older Streamlit without the width argument
        st.plotly_chart(fig, use_container_width=True, theme=None, config=PLOTLY_CONFIG)


# ---------------------------------------------------------------- tabs
tab_delay, tab_freight, tab_days, tab_seg, tab_after, tab_insight = st.tabs(
    ["1) Delay", "2) Freight cost", "3) Delivery days", "4) Customer segment",
     "5) After delivery · satisfaction & review", "6) Insights"])

with tab_delay:
    models = [n for n in chosen]
    if not models:
        st.warning("Pick at least one model from the sidebar.")
    else:
        st.caption("Leakage-free: uses only what is known when the order is placed.")
        if predict_button("delay"):
            probs = predict_delay([make_inputs()])
            p = {n: float(probs[n][0]) for n in models}
            st.divider()
            cols = st.columns(len(p))
            for col, (n, v) in zip(cols, p.items()):
                late = v >= thresholds[n]
                col.metric(n, f"{v * 100:.1f}% delay", delta=("Likely DELAYED" if late else "Likely on time"),
                           delta_color="inverse" if late else "normal")
            avg = float(np.mean(list(p.values())))
            votes = sum(v >= thresholds[n] for n, v in p.items())
            st.info(f"Average delay probability: **{avg * 100:.1f}%** - {votes} of {len(p)} models flag this order as delayed.")
            g1, g2 = st.columns(2)
            with g1:
                fig, ax = plt.subplots(figsize=(6, 3.2))
                names = list(p.keys()); vals = [p[n] * 100 for n in names]
                bars = ax.bar(names, vals, color=[COLORS.get(n, "#378ADD") for n in names], width=0.55)
                for b_, v in zip(bars, vals):
                    ax.text(b_.get_x() + b_.get_width() / 2, v + 2, f"{v:.0f}%", ha="center", fontsize=12, fontweight="bold")
                ax.set_ylim(0, 100); ax.set_ylabel("Delay probability (%)"); ax.set_title("How likely is this order to be late?")
                ax.tick_params(axis="x", labelsize=8)
                for side in ("top", "right"):
                    ax.spines[side].set_visible(False)
                fig.tight_layout(); st.pyplot(fig); plt.close(fig)
            with g2:
                sweep = np.arange(3, 61, 2.0)
                sp = predict_delay([make_inputs(s_) for s_ in sweep])
                multi_line(sweep, {n: sp[n] * 100 for n in models}, "Promised delivery days", "Delay probability (%)",
                           "What if the promised time changes?", vline=promised_days)
            st.caption("The dashed line is the promised delivery days you entered above.")

with tab_freight:
    st.subheader("Expected freight (shipping) cost")
    if predict_button("freight"):
        est = {n: float(v[0]) for n, v in predict_reg("freight", [make_inputs()]).items()}
        cols = st.columns(len(est))
        for col, (n, v) in zip(cols, est.items()):
            col.metric(n, f"{v:,.2f}")
        g1, g2 = st.columns(2)
        with g1:
            sw = np.linspace(10, 3000, 25)
            multi_line(sw, predict_reg("freight", [make_inputs(distance_km=s_) for s_ in sw]),
                       "Distance (km)", "Freight", "Freight vs distance", vline=distance)
        with g2:
            sw = np.linspace(0.1, 30, 25)
            multi_line(sw, predict_reg("freight", [make_inputs(product_weight_kg=s_) for s_ in sw]),
                       "Product weight (kg)", "Freight", "Freight vs weight", vline=weight)
        st.caption("The dashed line is your current value. The freight value typed above is not used by these models.")

with tab_days:
    st.subheader("Expected actual delivery time")
    st.caption("Leakage-free: no seller handling time (it is only known after the order ships).")
    if predict_button("days"):
        est = {n: float(v[0]) for n, v in predict_reg("days", [make_inputs()]).items()}
        cols = st.columns(len(est))
        for col, (n, v) in zip(cols, est.items()):
            col.metric(f"{n}: predicted days", f"{v:.1f}", delta=f"{v - promised_days:+.1f} vs promised",
                       delta_color="inverse" if v > promised_days else "normal")
        g1, g2 = st.columns(2)
        with g1:
            sw = np.linspace(10, 3000, 25)
            multi_line(sw, predict_reg("days", [make_inputs(distance_km=s_) for s_ in sw]),
                       "Distance (km)", "Predicted days", "Delivery days vs distance", vline=distance, hline=promised_days)
        with g2:
            sw = np.linspace(0.1, 30, 25)
            multi_line(sw, predict_reg("days", [make_inputs(product_weight_kg=s_) for s_ in sw]),
                       "Product weight (kg)", "Predicted days", "Delivery days vs weight", vline=weight, hline=promised_days)
        st.caption("Orange dashed line = promised delivery days. Above it means the model expects a late delivery.")

# ---- 4) customer segment
with tab_seg:
    pack = need_old_pack("segments")
    if pack and predict_button("seg"):
        st.subheader("Which customer segment is this order?")
        Xs = _build_cols_old(old_inputs(), pack["cols"]).clip(-5, 5)
        k = int(pack["model"].predict(Xs)[0])
        name = pack["names"][k]
        size = pack["sizes"].get(k, float("nan"))
        c1_, c2_ = st.columns(2)
        c1_.metric("Segment", f"{name} (cluster {k})")
        c2_.metric("Share of all customers", f"{size * 100:.0f}%")

        palette = ["#378ADD", "#D85A30", "#2E9E6B", "#9B59B6"]
        fig, ax = plt.subplots(figsize=(7, 3.6))
        for c in sorted(pack["names"]):
            m = pack["bg_cluster"] == c
            ax.scatter(pack["bg_pcs"][m, 0], pack["bg_pcs"][m, 1], s=6, alpha=0.4,
                       color=palette[c % 4], label=pack["names"][c])
        pt = pack["pca"].transform(Xs)
        ax.scatter(pt[:, 0], pt[:, 1], marker="*", s=320, color="black", edgecolor="white",
                   label="This order", zorder=5)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.set_title("Where this order sits among customers")
        ax.legend(frameon=False, fontsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        with st.expander("Compare this order to the segment averages"):
            prof = pd.DataFrame(pack["profile"])  # rows = cluster, cols = metrics
            prof.index = [pack["names"][i] for i in prof.index]
            mine = {"total_payment_value": total_payment, "total_items": total_items, "price": price,
                    "freight_value": freight, "payment_installments_max": installments}
            prof.loc["This order"] = pd.Series(mine)
            fig, ax = plt.subplots(figsize=(7, 3.4))
            prof.T.plot(kind="bar", ax=ax, color=palette[:len(pack["names"])] + ["black"])
            ax.set_title("Average per segment vs this order")
            ax.tick_params(axis="x", rotation=25)
            ax.legend(frameon=False, fontsize=9)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)



# ---------------------------------------------------------------- review text model
SAT_LABELS = {1: ("Very dissatisfied", "😡"), 2: ("Dissatisfied", "🙁"), 3: ("Neutral", "😐"),
              4: ("Satisfied", "🙂"), 5: ("Very satisfied", "🤩")}


def review_to_stars(text):
    """Real trained model (TF-IDF + logistic regression). Returns (stars, {star: probability}, expected stars)."""
    t = V2["text"]
    # softmax over decision scores (same as predict_proba for this multinomial model; works across sklearn versions)
    z = t["model"].decision_function(t["vectorizer"].transform([text]))
    z = z - z.max(axis=1, keepdims=True)
    pr = (np.exp(z) / np.exp(z).sum(axis=1, keepdims=True))[0]
    probs = {int(c): float(p) for c, p in zip(t["classes"], pr)}
    stars = max(probs, key=probs.get)
    return stars, probs, sum(k * v for k, v in probs.items())


with tab_after:
    st.subheader("After the order is delivered")
    st.caption("This whole tab is for AFTER the customer actually receives the order.")
    actual_days = st.slider("Actual delivery days (what really happened)", 1.0, 90.0,
                            float(np.clip(promised_days, 1, 90)), 0.5)
    sat_mode = st.radio("Satisfaction threshold", ["Balanced (best F1)", "Catch more unsatisfied (recall-focused)"], horizontal=True)
    sk = "thresholds" if sat_mode.startswith("Balanced") else "thresholds_recall"

    def sat_rows(a_list):
        return [make_inputs(actual_delivery_days=a_, delivery_vs_estimated=a_ - promised_days) for a_ in a_list]

    if predict_button("sat"):
        pr = {n: float(v[0]) for n, v in predict_sat(sat_rows([actual_days])).items()}
        cols = st.columns(len(pr) + 1)
        for col, (n, v) in zip(cols, pr.items()):
            thr_n = V2["sat"][sk][n]
            bad = v >= thr_n
            col.metric(f"{n}: P(unsatisfied)", f"{v * 100:.1f}%", delta="Likely UNSATISFIED" if bad else "Likely satisfied",
                       delta_color="inverse" if bad else "normal")
        cols[-1].metric("Delivery vs promise", f"{actual_days - promised_days:+.1f} days")
        sw = np.linspace(1, 60, 30)
        sp = predict_sat(sat_rows(sw))
        multi_line(sw, {n: v * 100 for n, v in sp.items()}, "Actual delivery days", "P(unsatisfied) %",
                   "Satisfaction vs delivery time", vline=actual_days)
        st.caption("Unsatisfied = review score of 3 or less. Dashed line = the delivery time you entered.")

    st.divider()
    st.subheader("Review message → stars")
    st.caption("Paste the customer's review message (Portuguese works best). A real model trained on the Olist reviews estimates the stars.")
    review_text = st.text_area("Review message", height=120,
                               placeholder="Ex.: Produto excelente, chegou antes do prazo, recomendo!")
    if st.button("Analyze review", type="primary"):
        if not review_text.strip():
            st.warning("Paste a review message first.")
        else:
            stars, probs, exp = review_to_stars(review_text)
            label, emoji = SAT_LABELS[stars]
            r1, r2, r3 = st.columns(3)
            r1.metric("Estimated satisfaction", f"{label} {emoji}")
            r2.metric("Estimated score", "★" * stars + "☆" * (5 - stars))
            r3.metric("Average expected stars", f"{exp:.2f}")
            fig, ax = plt.subplots(figsize=(6, 2.6))
            ax.bar([str(k) for k in probs], [v * 100 for v in probs.values()], color="#378ADD", width=0.55)
            ax.set_xlabel("Stars"); ax.set_ylabel("Probability (%)"); ax.set_title("Model confidence per star")
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            fig.tight_layout(); st.pyplot(fig); plt.close(fig)
            st.caption("Trained on real Olist comments: about 60% exact-star accuracy, 82% on negative/neutral/positive. "
                       "Very bad (1) and very good (5) reviews are reliable; 2-4 stars are often confused. It is not an LLM.")


with tab_insight:
    st.caption("What the team's delivered_orders_df.csv actually shows: 96,478 delivered orders, Jan 2017 - Aug 2018. "
               "Every chart below is a plain group-by of that file, rebuilt by `artifacts/insights/build_insights.py`; "
               "no chart needs the raw data at runtime.")

    if not HAVE_PLOTLY or not os.path.isdir(INSIGHTS_DIR):
        st.info("This tab needs `plotly` plus the small tables in `artifacts/insights/`. "
                "Run `python artifacts/insights/build_insights.py delivered_orders_df.csv` and "
                "`pip install -r requirements.txt`.")
    else:
        OV = insight_overview()
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Orders", f"{OV['orders']:,.0f}", help="delivered orders in the team's file")
        k2.metric("Late rate", f"{OV['late_rate']:.1f}%",
                  help=f"{OV['late_orders']:,.0f} orders arrived after the promised date")
        k3.metric("Mean days", f"{OV['mean_delivery_days']:.1f} d",
                  help=f"{OV['mean_delivery_days']:.1f} days on average, median {OV['median_delivery_days']:.1f} days")
        k4.metric("Vs promise", f"{OV['mean_vs_promise']:+.1f} d",
                  help=f"mean {OV['mean_vs_promise']:+.2f} days, median {OV['median_vs_promise']:+.2f} days; "
                       "negative = delivered before the promised date")
        k5.metric("≤3 stars", f"{OV['share_review_le3']:.1f}%",
                  help=f"share of reviewed orders at 3 stars or below; mean review {OV['mean_review']:.2f} / 5")
        st.divider()

        # ---- 1. late rate by state ----------------------------------------
        sd = insight("state_delay.csv")
        thin = sd[sd["orders"] < 100].sort_values("orders")
        solid = sd[sd["orders"] >= 100].sort_values("delay_rate_pct")
        worst = set(solid["customer_state"].tail(3))
        fig = go.Figure(go.Bar(
            x=solid["delay_rate_pct"], y=solid["customer_state"], orientation="h",
            marker=dict(color=[IN_ORANGE if s in worst else IN_GOLD for s in solid["customer_state"]],
                        line=dict(width=0)),
            text=[f"{v:.1f}%" for v in solid["delay_rate_pct"]], textposition="outside",
            textfont=dict(color=IN_TEXT, size=11), cliponaxis=False,
            customdata=solid[["orders", "mean_delivery_days"]].values,
            hovertemplate="%{y}: %{x:.1f}% arrived late<br>%{customdata[0]:,.0f} orders, "
                          "%{customdata[1]:.1f} days on average<extra></extra>"))
        insight_layout(fig, height=640, title="Late rate by customer state")
        fig.update_xaxes(title="orders delivered after the promised date (%)",
                         range=[0, solid["delay_rate_pct"].max() * 1.25])
        show_insight(fig)
        worst_txt = ", ".join(f"{r.customer_state} {r.delay_rate_pct:.1f}%" for r in solid.tail(3).iloc[::-1].itertuples())
        thin_txt = ", ".join(f"{r.customer_state} {r.orders}" for r in thin.itertuples())
        sp_row = sd[sd["customer_state"] == "SP"].iloc[0]
        st.caption(f"Worst: {worst_txt}. Best: {solid.iloc[0]['customer_state']} at {solid.iloc[0]['delay_rate_pct']:.1f}% "
                   f"on {solid.iloc[0]['orders']:,.0f} orders; SP, {sp_row['share_of_orders_pct']:.0f}% of all orders, sits at "
                   f"{sp_row['delay_rate_pct']:.1f}%. The {len(thin)} states with fewer than 100 delivered orders are left out "
                   f"of the ranking ({thin_txt}) because a rate built on that few orders is noise.")

        # ---- 2. delivery time and late rate by distance --------------------
        db = insight("distance_bands.csv")
        fig = go.Figure()
        fig.add_bar(x=db["band"], y=db["mean_delivery_days"], name="Mean delivery days",
                    marker=dict(color=IN_GOLD, line=dict(width=0)),
                    text=[f"{v:.1f}" for v in db["mean_delivery_days"]], textposition="outside",
                    textfont=dict(color=IN_TEXT, size=10), cliponaxis=False,
                    hovertemplate="%{x}<br>%{y:.1f} days on average<extra></extra>")
        fig.add_scatter(x=db["band"], y=db["delay_rate_pct"], name="Late rate", yaxis="y2",
                        mode="lines+markers", line=dict(color=IN_ORANGE, width=3),
                        marker=dict(size=9, color=IN_ORANGE),
                        hovertemplate="%{x}<br>%{y:.1f}% arrived late<extra></extra>")
        insight_layout(fig, height=350, legend=True, title="Delivery time and late rate by distance")
        fig.update_yaxes(title="days on average", range=[0, db["mean_delivery_days"].max() * 1.12])
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False, ticksuffix="%", automargin=True,
                                      rangemode="tozero", dtick=2, title="late rate",
                                      tickfont=dict(color=IN_MUTED, size=11),
                                      title_font=dict(color=IN_MUTED, size=11)))
        show_insight(fig)
        st.caption(f"Short hops are quick and reliable: under 50 km the order lands in {db['mean_delivery_days'].iloc[0]:.1f} days "
                   f"with {db['delay_rate_pct'].iloc[0]:.1f}% late. Past 1,500 km it is {db['mean_delivery_days'].iloc[-1]:.1f} days and "
                   f"{db['delay_rate_pct'].iloc[-1]:.1f}% late, on {db['orders'].iloc[-1]:,.0f} orders.")

        # ---- 3. late rate by promised window -------------------------------
        pb = insight("promised_bands.csv")
        fig = go.Figure(go.Bar(
            x=pb["band"], y=pb["delay_rate_pct"], marker=dict(color=IN_GOLD, line=dict(width=0)),
            text=[f"{v:.1f}%" for v in pb["delay_rate_pct"]], textposition="outside",
            textfont=dict(color=IN_TEXT, size=11), cliponaxis=False,
            customdata=pb[["orders", "share_of_orders_pct", "mean_actual_days"]].values,
            hovertemplate="Promise %{x} days<br>%{y:.1f}% arrived late<br>"
                          "%{customdata[0]:,.0f} orders (%{customdata[1]:.1f}% of all), "
                          "%{customdata[2]:.1f} days actual<extra></extra>"))
        insight_layout(fig, height=350, title="Late rate by promised delivery window")
        fig.update_xaxes(title="promised delivery days")
        fig.update_yaxes(title="arrived late (%)", range=[0, pb["delay_rate_pct"].max() * 1.25])
        show_insight(fig)
        st.caption(f"The tightest promises fail most: {pb['delay_rate_pct'].iloc[0]:.1f}% of orders promised under 10 days "
                   f"arrived late, against {pb['delay_rate_pct'].iloc[-1]:.1f}% for promises of 30 days or more. "
                   f"Longer promises are also padded harder, so they are missed less often.")

        # ---- 4. freight vs distance ---------------------------------------
        fig = go.Figure()
        fig.add_bar(x=db["band"], y=db["mean_freight_brl"], name="Mean freight (BRL)",
                    marker=dict(color=IN_GOLD, line=dict(width=0)),
                    text=[f"{v:.0f}" for v in db["mean_freight_brl"]], textposition="outside",
                    textfont=dict(color=IN_TEXT, size=10), cliponaxis=False,
                    hovertemplate="%{x}<br>%{y:.2f} BRL average freight<extra></extra>")
        fig.add_scatter(x=db["band"], y=db["freight_pct_of_price"], name="Freight as % of item price", yaxis="y2",
                        mode="lines+markers", line=dict(color=IN_BLUE, width=3),
                        marker=dict(size=9, color=IN_BLUE),
                        hovertemplate="%{x}<br>%{y:.1f}% of the item price<extra></extra>")
        insight_layout(fig, height=350, legend=True, title="Freight cost by distance")
        fig.update_yaxes(title="BRL per order", range=[0, db["mean_freight_brl"].max() * 1.15])
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False, ticksuffix="%", automargin=True,
                                      rangemode="tozero", dtick=10,
                                      title="freight / price",
                                      tickfont=dict(color=IN_MUTED, size=11),
                                      title_font=dict(color=IN_MUTED, size=11)))
        show_insight(fig)
        st.caption(f"Freight goes from {db['mean_freight_brl'].iloc[0]:.0f} BRL under 50 km to {db['mean_freight_brl'].iloc[-1]:.0f} BRL past 1,500 km, "
                   f"and it eats a bigger share of the order the farther it travels: {db['freight_pct_of_price'].iloc[0]:.0f}% of the item price "
                   f"at short range, {db['freight_pct_of_price'].iloc[-1]:.0f}% at the far end.")

        # ---- 5. review score distribution ---------------------------------
        rv = insight("review_scores.csv")
        rv_colors = [IN_ORANGE, "#D8804F", IN_MUTED, IN_GOLD, IN_GOLD_SOFT]
        fig = go.Figure(go.Bar(
            x=[f"{int(s)} star" for s in rv["review_score"]], y=rv["orders"],
            marker=dict(color=rv_colors, line=dict(width=0)),
            text=[f"{v:.1f}%" for v in rv["share_pct"]], textposition="outside",
            textfont=dict(color=IN_TEXT, size=11), cliponaxis=False,
            hovertemplate="%{x}<br>%{y:,.0f} orders (%{text} of reviews)<extra></extra>"))
        insight_layout(fig, height=350, title="Review score distribution")
        fig.update_yaxes(title="orders", range=[0, rv["orders"].max() * 1.18])
        show_insight(fig)
        n_rev = int(rv["orders"].sum())
        st.caption(f"{rv['share_pct'].iloc[-1]:.1f}% of the {n_rev:,} reviewed orders gave 5 stars and "
                   f"{rv['share_pct'].iloc[0]:.1f}% gave 1. {rv.loc[rv['review_score'] <= 3, 'share_pct'].sum():.1f}% sit at 3 stars or below, "
                   f"which is the class the satisfaction model predicts. 646 orders carry no review at all; "
                   f"114 half-star reviews are folded into the nearest whole star.")

        # ---- 6. review score against how late the order was ----------------
        lb = insight("review_vs_lateness.csv")
        fig = go.Figure()
        fig.add_bar(x=lb["band"], y=lb["mean_review"], name="Mean review score",
                    marker=dict(color=IN_GOLD, line=dict(width=0)),
                    text=[f"{v:.2f}" for v in lb["mean_review"]], textposition="outside",
                    textfont=dict(color=IN_TEXT, size=10), cliponaxis=False,
                    customdata=lb[["orders_with_review"]].values,
                    hovertemplate="%{x}<br>%{y:.2f} stars on average<br>%{customdata[0]:,.0f} reviews<extra></extra>")
        fig.add_scatter(x=lb["band"], y=lb["share_3_or_below_pct"], name="Reviews at 3 stars or below", yaxis="y2",
                        mode="lines+markers", line=dict(color=IN_ORANGE, width=3),
                        marker=dict(size=9, color=IN_ORANGE),
                        hovertemplate="%{x}<br>%{y:.1f}% at 3 stars or below<extra></extra>")
        insight_layout(fig, height=350, legend=True, title="Review score against how late the order was")
        fig.update_yaxes(title="mean stars", range=[0, 5.2])
        fig.update_xaxes(title="delivery vs the promised date")
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False, ticksuffix="%", automargin=True,
                                      autorange=False, range=[0, 100],
                                      tickmode="array", tickvals=[0, 20, 40, 60, 80, 100],
                                      ticktext=["0%", "20%", "40%", "60%", "80%", "100%"],
                                      title="3 stars or below",
                                      tickfont=dict(color=IN_MUTED, size=11),
                                      title_font=dict(color=IN_MUTED, size=11)))
        show_insight(fig)
        st.caption(f"This is the strongest link in the data. Early orders average {lb['mean_review'].iloc[0]:.2f} stars with "
                   f"{lb['share_3_or_below_pct'].iloc[0]:.1f}% at 3 stars or below; 3-7 days late drops to {lb['mean_review'].iloc[-2]:.2f} stars "
                   f"and {lb['share_3_or_below_pct'].iloc[-2]:.1f}% at 3 stars or below, and 7+ days late to {lb['mean_review'].iloc[-1]:.2f} stars "
                   f"with {lb['share_1_star_pct'].iloc[-1]:.1f}% one-star.")

        # ---- 7. late rate by product category ------------------------------
        ct = insight("category_delay.csv")
        top = ct.sort_values("delay_rate_pct")
        fig = go.Figure(go.Bar(
            x=top["delay_rate_pct"], y=[category_label(c) for c in top["product_category_name"]],
            orientation="h", marker=dict(color=IN_GOLD, line=dict(width=0)),
            text=[f"{v:.1f}%" for v in top["delay_rate_pct"]], textposition="outside",
            textfont=dict(color=IN_TEXT, size=10), cliponaxis=False,
            customdata=top[["orders", "mean_delivery_days", "mean_review"]].values,
            hovertemplate="%{y}<br>%{x:.1f}% arrived late<br>%{customdata[0]:,.0f} orders, "
                          "%{customdata[1]:.1f} days, %{customdata[2]:.2f} stars<extra></extra>"))
        insight_layout(fig, height=660,
                       title=f"Late rate by product category ({len(ct)} categories with 500+ orders)")
        fig.update_xaxes(title="arrived late (%)", range=[0, top["delay_rate_pct"].max() * 1.15])
        show_insight(fig)
        slow = ct.sort_values("mean_delivery_days").iloc[-1]
        st.caption(f"Category matters far less than distance: every one of the {len(ct)} categories with 500+ orders sits between "
                   f"{ct['delay_rate_pct'].min():.1f}% and {ct['delay_rate_pct'].max():.1f}% late. The worst delivery experience is "
                   f"{category_label(slow['product_category_name']).lower()}: {slow['mean_delivery_days']:.1f} days and {slow['mean_review']:.2f} stars "
                   f"on {slow['orders']:,.0f} orders. \"Category missing\" is the bucket where the product had no category in the source data.")

        # ---- 8. volume and late rate over time -----------------------------
        mo = insight("monthly_trend.csv")
        fig = go.Figure()
        fig.add_bar(x=mo["month"], y=mo["orders"], name="Orders",
                    marker=dict(color="rgba(216,180,106,0.45)", line=dict(width=0)),
                    hovertemplate="%{x}<br>%{y:,.0f} orders<extra></extra>")
        fig.add_scatter(x=mo["month"], y=mo["delay_rate_pct"], name="Late rate", yaxis="y2",
                        mode="lines+markers", line=dict(color=IN_ORANGE, width=3),
                        marker=dict(size=7, color=IN_ORANGE),
                        hovertemplate="%{x}<br>%{y:.1f}% arrived late<extra></extra>")
        insight_layout(fig, height=350, legend=True, title="Order volume and late rate by month")
        fig.update_yaxes(title="orders", range=[0, mo["orders"].max() * 1.12])
        fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False, ticksuffix="%", automargin=True,
                                      rangemode="tozero", dtick=5, title="late rate",
                                      tickfont=dict(color=IN_MUTED, size=11),
                                      title_font=dict(color=IN_MUTED, size=11)))
        show_insight(fig)
        peak = mo.loc[mo["delay_rate_pct"].idxmax()]
        best = mo.loc[mo["delay_rate_pct"].idxmin()]
        st.caption(f"The bad months are the busy ones: {peak['month']} peaks at {peak['delay_rate_pct']:.1f}% late on {peak['orders']:,.0f} orders, "
                   f"and Nov 2017 (Black Friday) reaches {mo.loc[mo['month'] == '2017-11', 'delay_rate_pct'].iloc[0]:.1f}%. "
                   f"{best['month']} is the best at {best['delay_rate_pct']:.1f}%. Three 2016 months with fewer than 300 orders are dropped.")

        # ---- 9. payment mix ------------------------------------------------
        pm = insight("payment_mix.csv")
        pmx = pm[pm["orders"] >= 10]  # one order has no payment type recorded
        fig = go.Figure(go.Pie(
            labels=[p.replace("_", " ") for p in pmx["payment_type"]], values=pmx["orders"], hole=0.55,
            marker=dict(colors=[IN_GOLD, IN_BLUE, IN_GREEN, IN_GOLD_SOFT],
                        line=dict(color="#070B12", width=2)),
            text=[f"{p.replace('_', ' ')}<br>{s:.1f}%" for p, s in zip(pmx["payment_type"], pmx["share_pct"])],
            textinfo="text", textposition="outside",
            textfont=dict(color=IN_TEXT, size=11),
            hovertemplate="%{label}<br>%{value:,.0f} orders (%{percent})<extra></extra>"))
        insight_layout(fig, height=380, title="Payment type mix")
        show_insight(fig)
        st.caption(f"Credit card carries {pmx['share_pct'].iloc[0]:.1f}% of orders and boleto {pmx['share_pct'].iloc[1]:.1f}%; "
                   f"voucher and debit card are under 3% each. Late rate is flat across the four "
                   f"({pmx['delay_rate_pct'].min():.1f}-{pmx['delay_rate_pct'].max():.1f}%), so payment type is not a delay driver. "
                   f"One order has no payment type recorded and is not in the donut.")

        # ---- 10. the two customer segments ---------------------------------
        sg = insight("segments.csv")
        metric_cols = [("mean_payment_brl", "Avg payment"), ("mean_price_brl", "Avg item price"),
                       ("mean_freight_brl", "Avg freight")]
        fig = go.Figure()
        for row, color in zip(sg.itertuples(), [IN_GOLD, IN_BLUE]):
            fig.add_bar(x=[label for _, label in metric_cols],
                        y=[getattr(row, c) for c, _ in metric_cols],
                        name=f"{row.segment} ({row.share_pct:.1f}% of orders)",
                        marker=dict(color=color, line=dict(width=0)),
                        text=[f"{getattr(row, c):,.0f}" for c, _ in metric_cols],
                        textposition="outside", textfont=dict(color=IN_TEXT, size=10), cliponaxis=False,
                        customdata=[[row.orders, row.mean_items, row.mean_installments, row.delay_rate_pct]] * 3,
                        hovertemplate="%{x}<br>%{y:,.2f} BRL<br>%{customdata[0]:,.0f} orders, "
                                      "%{customdata[1]:.2f} items, %{customdata[2]:.2f} installments<extra></extra>")
        insight_layout(fig, height=380, legend=True, title="The two customer segments")
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="BRL per order")
        show_insight(fig)
        reg, hig = sg.iloc[0], sg.iloc[1]
        st.caption(f"Same two segments as tab 4, assigned to all {sg['orders'].sum():,.0f} orders with the saved KMeans model: "
                   f"{reg['segment']} {reg['share_pct']:.1f}% and {hig['segment']} {hig['share_pct']:.1f}%. "
                   f"The high spenders pay {hig['mean_payment_brl'] / reg['mean_payment_brl']:.1f}x more per order, buy "
                   f"{hig['mean_items']:.2f} items against {reg['mean_items']:.2f}, spread payments over "
                   f"{hig['mean_installments']:.1f} instalments against {reg['mean_installments']:.1f}, and still arrive late more often "
                   f"({hig['delay_rate_pct']:.1f}% against {reg['delay_rate_pct']:.1f}%).")

        # ---- the numbers behind the charts ---------------------------------
        with st.expander("The tables behind these charts"):
            st.caption("Every chart above is drawn from one of these files in `artifacts/insights/`.")
            for fname, label in [("overview.csv", "Headline numbers"),
                                 ("state_delay.csv", "Late rate and delivery time by customer state"),
                                 ("distance_bands.csv", "Distance bands"),
                                 ("promised_bands.csv", "Promised delivery windows"),
                                 ("review_scores.csv", "Review score distribution"),
                                 ("review_vs_lateness.csv", "Review score vs how late the order was"),
                                 ("category_delay.csv", "Product categories with 500+ orders"),
                                 ("monthly_trend.csv", "Monthly volume and late rate"),
                                 ("payment_mix.csv", "Payment types"),
                                 ("segments.csv", "The two customer segments")]:
                st.markdown(f"**{label}** &nbsp;·&nbsp; `artifacts/insights/{fname}`")
                st.dataframe(insight(fname), hide_index=True)
