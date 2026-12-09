"""Visual theme for the Olist predictor (appearance only).

Imported by ``streamlit_app_all_problems.py`` right after ``st.set_page_config``.
It only injects CSS and matplotlib colours: no model, input, artifact or
result is touched.

The background photo lives in ``theme_assets.py`` as base64, so the theme
works without any extra static-file server setting (and inside Docker).
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:  # the photo is optional: without it the gradient background is used
    from theme_assets import BG_B64
except Exception:  # noqa: BLE001
    BG_B64 = ""

import streamlit as st

GOLD = "#D8B46A"

_CSS = """
<style>
:root{
  --ol-gold:#D8B46A;
  --ol-gold-soft:#EFE0BC;
  --ol-card:rgba(10,16,26,0.70);
  --ol-card-solid:#0C141F;
  --ol-border:rgba(216,180,106,0.28);
  --ol-border-soft:rgba(216,180,106,0.13);
  --ol-text:#F4EFE4;
  --ol-muted:#BCB4A3;
  --ol-serif:"Playfair Display","Noto Serif Display",Georgia,"Times New Roman",serif;
}

/* ------------------------------------------------------------- background */
.stApp{
  background-color:#05080E;
  background-image:
    linear-gradient(180deg, rgba(4,7,12,0.60) 0%, rgba(4,7,12,0.70) 48%, rgba(3,6,10,0.88) 100%),
    radial-gradient(820px 460px at 4% -8%, rgba(216,180,106,0.20), rgba(216,180,106,0) 64%),
    radial-gradient(980px 620px at 106% 112%, rgba(46,110,130,0.22), rgba(46,110,130,0) 66%),
    __BG_LAYER__;
  background-repeat:no-repeat;
  background-size:cover;
  background-position:center;
  background-attachment:fixed;
}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stDecoration"]{display:none;}
[data-testid="stAppViewContainer"] > .main .block-container,
[data-testid="stMain"] .block-container{
  padding-top:2.4rem; padding-bottom:3.5rem; max-width:1180px;
}
footer{visibility:hidden;}

/* ------------------------------------------------------------- type */
.stApp, .stApp p, .stApp li, .stApp label, .stApp span, .stApp div,
[data-testid="stAppViewContainer"], [data-testid="stMarkdownContainer"]{
  font-family:"Inter","Segoe UI",system-ui,-apple-system,"Helvetica Neue",Arial,sans-serif;
}
.stApp{color:var(--ol-text);}
[data-testid="stIconMaterial"], [class*="material-symbols"], [class*="material-icons"]{
  font-family:"Material Symbols Rounded","Material Symbols Outlined","Material Icons" !important;
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp h1 span, .stApp h2 span, .stApp h3 span, .stApp h4 span{
  font-family:var(--ol-serif) !important;
  color:var(--ol-gold-soft) !important;
  letter-spacing:.4px;
}
.stApp h1{font-size:2.4rem !important; font-weight:600 !important;}
.stApp h2{font-size:1.5rem !important; font-weight:600 !important;}
.stApp h3{font-size:1.2rem !important; font-weight:600 !important;}
.stApp h2::after{
  content:""; display:block; width:54px; height:1px; margin-top:.55rem;
  background:linear-gradient(90deg,var(--ol-gold),rgba(216,180,106,0));
}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p, .stCaption{
  color:var(--ol-muted) !important; letter-spacing:.2px;
}
.stApp a, .stApp a:visited{color:var(--ol-gold) !important;}
.stApp hr, [data-testid="stDivider"] hr{border-color:var(--ol-border-soft) !important;}

/* ------------------------------------------------------------- sidebar */
[data-testid="stSidebar"]{
  background:linear-gradient(180deg, rgba(7,12,20,0.96) 0%, rgba(5,9,15,0.98) 100%);
  border-right:1px solid var(--ol-border);
  box-shadow:16px 0 44px rgba(0,0,0,0.5);
}
[data-testid="stSidebar"] h1, [data-testid="stSidebar"] h1 span,
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h2 span,
[data-testid="stSidebar"] h3, [data-testid="stSidebar"] h3 span{
  color:var(--ol-gold-soft) !important; font-family:var(--ol-serif) !important;
}
[data-testid="stSidebar"] h1{font-size:1.9rem !important;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:var(--ol-muted);}

/* ------------------------------------------------------------- glass surfaces */
[data-testid="stMetric"], [data-testid="stExpander"], [data-testid="stTabPanel"],
[data-testid="stDeckGlJsonChart"]{
  background:var(--ol-card);
  border:1px solid var(--ol-border);
  border-radius:16px;
  backdrop-filter:blur(14px) saturate(120%);
  -webkit-backdrop-filter:blur(14px) saturate(120%);
  box-shadow:0 18px 44px rgba(0,0,0,0.38), inset 0 1px 0 rgba(255,255,255,0.04);
}
[data-testid="stMetric"]{padding:1rem 1.15rem;}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] *{
  color:var(--ol-muted) !important; text-transform:uppercase;
  letter-spacing:.14em; font-size:.72rem !important;
}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] *{
  color:var(--ol-gold-soft) !important;
  font-family:var(--ol-serif) !important;
  font-weight:600 !important;
}
[data-testid="stMetricDelta"]{font-size:.8rem !important;}
[data-testid="stExpander"]{padding:.15rem .5rem;}
[data-testid="stExpanderDetails"]{padding:.2rem .5rem .5rem;}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary *{color:var(--ol-gold-soft) !important;}

/* ------------------------------------------------------------- tabs */
[data-testid="stTabs"] [data-baseweb="tab-list"]{
  gap:.3rem; border-bottom:1px solid var(--ol-border-soft); background:transparent;
}
[data-testid="stTab"]{
  padding:.55rem 1.05rem; border-radius:12px 12px 0 0; background:transparent;
}
[data-testid="stTab"] p{color:var(--ol-muted) !important; font-weight:500; letter-spacing:.2px;}
[data-testid="stTab"]:hover p{color:var(--ol-gold-soft) !important;}
[data-testid="stTab"][aria-selected="true"]{
  background:rgba(216,180,106,0.10) !important;
  box-shadow:inset 0 -2px 0 0 var(--ol-gold);
}
[data-testid="stTab"][aria-selected="true"] p{color:var(--ol-gold-soft) !important;}
[data-testid="stTabs"] [data-baseweb="tab-highlight"]{background-color:var(--ol-gold) !important;}
[data-testid="stTabPanel"]{padding:1.3rem 1.4rem 1.1rem; margin-top:.9rem;}

/* ------------------------------------------------------------- buttons */
[data-testid="stButton"] button, [data-testid="stDownloadButton"] button,
[data-testid="stFormSubmitButton"] button{
  border-radius:12px; border:1px solid var(--ol-border);
  background:rgba(216,180,106,0.08); color:var(--ol-gold-soft);
  font-weight:600; letter-spacing:.3px; padding:.5rem 1.2rem; transition:all .18s ease;
}
[data-testid="stButton"] button p{font-weight:600;}
[data-testid="stButton"] button[kind="secondary"] p{color:var(--ol-gold-soft) !important;}
[data-testid="stButton"] button[kind="secondary"]:hover p{color:#FFF7E6 !important;}
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primary"] *{color:#0C1119 !important;}
[data-testid="stButton"] button > div, [data-testid="stBaseButton-primary"] > div{background:transparent !important;}
[data-testid="stButton"] button:hover{border-color:var(--ol-gold); background:rgba(216,180,106,0.16);}
[data-testid="stBaseButton-primary"]{
  background:linear-gradient(135deg,#EFDCB2 0%,#D8B46A 48%,#B08A45 100%) !important;
  border:1px solid rgba(255,247,230,0.6) !important;
  box-shadow:0 10px 26px rgba(216,180,106,0.24);
}
[data-testid="stBaseButton-primary"] p{color:#0C1119 !important;}
[data-testid="stBaseButton-primary"]:hover{filter:brightness(1.07);}

/* ------------------------------------------------------------- inputs */
[data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"],
[data-testid="stTextAreaRootElement"], [data-baseweb="select"] > div{
  background:rgba(8,13,21,0.80) !important;
  border:1px solid rgba(216,180,106,0.18) !important;
  border-radius:10px !important;
}
[data-testid="stTextInputRootElement"]:focus-within,
[data-testid="stNumberInputContainer"]:focus-within,
[data-testid="stTextAreaRootElement"]:focus-within{
  border-color:var(--ol-gold) !important;
  box-shadow:0 0 0 2px rgba(216,180,106,0.16) !important;
}
.stApp input, .stApp textarea, [data-baseweb="select"] div{color:var(--ol-text) !important;}
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label{color:var(--ol-muted) !important; font-size:.86rem;}
[data-baseweb="popover"] ul, [data-baseweb="menu"]{background:var(--ol-card-solid) !important;}
[data-baseweb="popover"] li{color:var(--ol-text) !important;}

/* ------------------------------------------------------------- alerts */
[data-testid="stAlertContainer"]{
  border-radius:14px !important;
  border:1px solid var(--ol-border-soft) !important;
  background:rgba(11,18,29,0.82) !important;
  backdrop-filter:blur(8px);
  box-shadow:0 10px 26px rgba(0,0,0,0.28);
}
[data-testid="stAlertContainer"] p, [data-testid="stAlertContainer"] *{color:var(--ol-text) !important;}
[data-testid="stAlertContentSuccess"]{border-left:3px solid #7FB98A; padding-left:.8rem;}
[data-testid="stAlertContentInfo"]{border-left:3px solid var(--ol-gold); padding-left:.8rem;}
[data-testid="stAlertContentWarning"]{border-left:3px solid #E0A45C; padding-left:.8rem;}
[data-testid="stAlertContentError"]{border-left:3px solid #D87A6A; padding-left:.8rem;}

/* ------------------------------------------------------------- charts + data */
[data-testid="stPyplot"] img{
  border-radius:14px; background:rgba(8,13,21,0.55); padding:.5rem;
}
[data-testid="stDataFrame"], [data-testid="stTable"]{
  border:1px solid var(--ol-border-soft); border-radius:14px; overflow:hidden;
}
[data-testid="stDeckGlJsonChart"]{overflow:hidden;}
[data-testid="stSlider"] [role="slider"]{box-shadow:0 0 0 3px rgba(216,180,106,0.2);}
[data-testid="stCheckbox"] label p{color:var(--ol-muted) !important;}
</style>
"""


def _style_matplotlib():
    """Dark, transparent chart surfaces so the plots sit on the glass cards."""
    try:
        import matplotlib
    except Exception:  # noqa: BLE001
        return
    wanted = {
        "figure.facecolor": "none",
        "savefig.facecolor": "none",
        "axes.facecolor": "none",
        "axes.edgecolor": "#7E786A",
        "axes.labelcolor": "#E9E3D5",
        "axes.titlecolor": "#EFE0BC",
        "text.color": "#E9E3D5",
        "xtick.color": "#C6BFB0",
        "ytick.color": "#C6BFB0",
        "xtick.labelcolor": "#C6BFB0",
        "ytick.labelcolor": "#C6BFB0",
        "grid.color": "#2B3446",
        "legend.facecolor": "none",
        "legend.edgecolor": "none",
        "legend.labelcolor": "#E9E3D5",
        "axes.prop_cycle": matplotlib.cycler(color=["#7FB2E5", "#E0A45C", "#6FCF9B", "#C08BD6"]),
    }
    for key, value in wanted.items():
        try:
            matplotlib.rcParams[key] = value
        except Exception:  # noqa: BLE001
            pass


def apply_theme():
    """Inject the theme. Call once, after ``st.set_page_config``."""
    _style_matplotlib()
    css = _CSS.replace(
        "__BG_LAYER__",
        ('url("data:image/jpeg;base64,' + BG_B64 + '")')
        if BG_B64 else "linear-gradient(160deg,#0A1220,#060A11 60%,#0B1018)",
    )
    st.markdown(css, unsafe_allow_html=True)
# ---------------------------------------------------------------------------
# Frosted-glass pass: tiles like a phone control centre - more translucency,
# a real backdrop blur, soft light borders and a faint inner highlight.
# Appended to _CSS so it refines the rules above. Appearance only.
_GLASS_CSS = """
<style>
:root{--ol-glass:linear-gradient(150deg, rgba(255,255,255,0.13), rgba(255,255,255,0.045) 52%, rgba(12,19,30,0.22)); --ol-glass-edge:rgba(255,255,255,0.22); --ol-glass-blur:blur(26px) saturate(160%); --ol-glass-shadow:0 22px 52px rgba(0,0,0,0.36), inset 0 1px 0 rgba(255,255,255,0.30), inset 0 -1px 0 rgba(255,255,255,0.06);}
[data-testid="stMetric"], [data-testid="stExpander"], [data-testid="stTabPanel"], [data-testid="stDeckGlJsonChart"], [data-testid="stAlertContainer"]{background:var(--ol-glass) !important; border:1px solid var(--ol-glass-edge) !important; border-radius:22px !important; backdrop-filter:var(--ol-glass-blur); -webkit-backdrop-filter:var(--ol-glass-blur); box-shadow:var(--ol-glass-shadow);}
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:.45rem; border-bottom:none; padding:.35rem; border-radius:999px; width:fit-content; background:rgba(255,255,255,0.06); border:1px solid var(--ol-glass-edge); backdrop-filter:var(--ol-glass-blur); -webkit-backdrop-filter:var(--ol-glass-blur);}
[data-testid="stTab"]{border-radius:999px; padding:.5rem 1.15rem;}
[data-testid="stTab"][aria-selected="true"]{background:rgba(255,255,255,0.16) !important; border:1px solid rgba(255,255,255,0.30) !important; box-shadow:inset 0 1px 0 rgba(255,255,255,0.34), 0 8px 20px rgba(0,0,0,0.28);}
[data-testid="stTabs"] [data-baseweb="tab-highlight"]{background-color:transparent !important;}
[data-testid="stTextInputRootElement"], [data-testid="stNumberInputContainer"], [data-testid="stTextAreaRootElement"], [data-baseweb="select"] > div{background:rgba(255,255,255,0.07) !important; border:1px solid rgba(255,255,255,0.18) !important; border-radius:14px !important; backdrop-filter:blur(16px) saturate(150%); -webkit-backdrop-filter:blur(16px) saturate(150%); box-shadow:inset 0 1px 0 rgba(255,255,255,0.16);}
[data-testid="stBaseButton-primary"]{border-radius:999px !important;}
</style>
"""
_CSS = _CSS + _GLASS_CSS

# Six tabs no longer fit on one row inside the content column: let the pill bar wrap
# instead of scrolling sideways, so tab 1 stays visible. Appearance only - no tab is
# renamed, reordered or restyled otherwise.
_TAB_WRAP_CSS = """
<style>
[data-testid="stTabs"] [role="tablist"],
[data-testid="stTabs"] [data-baseweb="tab-list"]{
  flex-wrap:wrap !important; overflow-x:visible !important; width:auto !important;
  max-width:100% !important; row-gap:.4rem;
}
</style>
"""
_CSS = _CSS + _TAB_WRAP_CSS
