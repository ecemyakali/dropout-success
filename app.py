import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Predict Students' Dropout and Academic Success",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_theme(
    style="whitegrid",
    rc={
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#F8FAFC",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.labelcolor": "#1E293B",
        "axes.titlecolor": "#0F172A",
        "axes.titleweight": "bold",
        "axes.titlesize": 11.5,
        "axes.labelsize": 9.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0F172A",
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "legend.frameon": True,
        "legend.facecolor": "#FFFFFF",
        "legend.edgecolor": "#CBD5E1",
    },
)


def apply_custom_theme() -> None:
    """Apply a minimalist icy slate-blue to steel-blue theme with high-contrast surfaces."""
    st.markdown(
        """
        <style>
        /* Page background: soft icy slate-blue to deeper steel-blue vertical gradient */
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(
                180deg,
                #E8EEF5 0%,
                #C9D8E8 38%,
                #9BB4CE 72%,
                #3B6998 100%
            );
            background-attachment: fixed;
            color: #0F172A;
        }

        /* Seamless top header bar */
        [data-testid="stHeader"] {
            background: rgba(232, 238, 245, 0.75);
            backdrop-filter: blur(8px);
        }

        /* Main block spacing */
        .block-container {
            padding-top: 2.2rem;
            padding-bottom: 3rem;
            max-width: 1260px;
        }

        /* Typography hierarchy */
        h1 {
            color: #0F2942 !important;
            font-weight: 700 !important;
            letter-spacing: -0.02em;
        }
        h2, h3, h4 {
            color: #163A5F !important;
            font-weight: 600 !important;
        }
        p, li, label, .stMarkdown {
            color: #1E293B;
        }
        [data-testid="stCaptionContainer"] p {
            color: #334155 !important;
            font-size: 0.95rem;
        }

        /* Centered, harmonized navigation tab strip */
        [data-baseweb="tab-list"] {
            display: flex !important;
            justify-content: center !important;
            align-items: center !important;
            flex-wrap: wrap !important;
            gap: 10px !important;
            background-color: transparent !important;
            border: none !important;
            border-bottom: 1px solid rgba(148, 163, 184, 0.45) !important;
            padding: 0.35rem 0.5rem 0.8rem 0.5rem !important;
            margin-bottom: 1.25rem !important;
            box-shadow: none !important;
        }
        [data-baseweb="tab"] {
            background-color: rgba(255, 255, 255, 0.74) !important;
            backdrop-filter: blur(6px);
            border: 1px solid #CBD5E1 !important;
            border-radius: 10px !important;
            padding: 0.55rem 1.05rem !important;
            color: #0F172A !important;
            font-weight: 500 !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05) !important;
            transition: background-color 0.18s ease, border-color 0.18s ease, color 0.18s ease, box-shadow 0.18s ease;
        }
        [data-baseweb="tab"] p {
            color: #0F172A !important;
            font-weight: 500 !important;
        }
        [data-baseweb="tab"]:hover {
            background-color: #EFF6FF !important;
            border-color: #93C5FD !important;
            color: #1E3A8A !important;
            box-shadow: 0 2px 6px rgba(29, 78, 216, 0.10) !important;
        }
        [data-baseweb="tab"]:hover p {
            color: #1E3A8A !important;
        }
        [data-baseweb="tab"][aria-selected="true"] {
            background-color: #EFF6FF !important;
            border: 1.5px solid #1D4ED8 !important;
            border-bottom: 3px solid #1D4ED8 !important;
            color: #1D4ED8 !important;
            font-weight: 700 !important;
            box-shadow: 0 3px 10px rgba(29, 78, 216, 0.16) !important;
        }
        [data-baseweb="tab"][aria-selected="true"] p {
            color: #1D4ED8 !important;
            font-weight: 700 !important;
        }
        [data-baseweb="tab-highlight"],
        [data-baseweb="tab-border"] {
            display: none !important;
            background-color: transparent !important;
        }

        /* Crisp light content surface for every tab panel (protects readability over bottom gradient) */
        [data-baseweb="tab-panel"] {
            background-color: rgba(248, 250, 252, 0.97);
            border: 1px solid #CBD5E1;
            border-radius: 14px;
            padding: 1.75rem 2rem;
            box-shadow: 0 10px 28px rgba(15, 23, 42, 0.10);
        }

        /* Metric cards */
        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-left: 4px solid #3B6998;
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stMetricLabel"] p {
            color: #475569 !important;
            font-weight: 500;
            font-size: 0.86rem;
        }
        [data-testid="stMetricValue"] {
            color: #0F172A !important;
            font-weight: 700;
        }

        /* Clean light cards for DataFrames, Charts, Forms & Expanders */
        [data-testid="stDataFrame"] {
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 10px !important;
            padding: 4px;
            overflow: hidden;
        }
        [data-testid="stTable"] table,
        [data-testid="stTable"] th,
        [data-testid="stTable"] td {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border-color: #CBD5E1 !important;
        }
        [data-testid="stPyplot"] {
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 10px;
            padding: 0.65rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        [data-testid="stExpander"] {
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 10px !important;
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] [data-testid="stExpanderDetails"] {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
        }
        [data-testid="stForm"] {
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 12px !important;
            padding: 1.25rem 1.5rem;
        }

        /* Crisp light surfaces for all form inputs (number_input, selectbox, text_input, dropdowns) */
        [data-testid="stNumberInput"] input,
        [data-testid="stTextInput"] input,
        [data-baseweb="input"] > div,
        [data-baseweb="base-input"],
        [data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border-color: #CBD5E1 !important;
            -webkit-text-fill-color: #0F172A !important;
        }
        [data-testid="stNumberInput"] button {
            background-color: #F8FAFC !important;
            color: #0F172A !important;
            border-color: #CBD5E1 !important;
        }
        [data-testid="stNumberInput"] button:hover {
            background-color: #E8EEF5 !important;
        }
        [data-baseweb="select"] span,
        [data-baseweb="select"] div,
        [data-baseweb="select"] svg {
            color: #0F172A !important;
            fill: #0F172A !important;
        }
        [data-baseweb="popover"] ul,
        [data-baseweb="popover"] li,
        [data-baseweb="menu"] {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
        }
        [data-baseweb="popover"] li:hover {
            background-color: #EFF6FF !important;
            color: #0F172A !important;
        }
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label {
            color: #0F172A !important;
            font-weight: 500 !important;
        }

        /* Primary buttons harmonized with steel-blue accent (#1D4ED8) */
        .stButton > button[kind="primary"],
        .stFormSubmitButton > button,
        [data-testid="stFormSubmitButton"] > button {
            background-color: #1D4ED8 !important;
            color: #FFFFFF !important;
            border: 1px solid #1E40AF !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            padding: 0.55rem 1.35rem !important;
            transition: background-color 0.18s ease, box-shadow 0.18s ease;
        }
        .stButton > button[kind="primary"] p,
        .stFormSubmitButton > button p,
        [data-testid="stFormSubmitButton"] > button p,
        [data-testid="stFormSubmitButton"] > button span {
            color: #FFFFFF !important;
        }
        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button:hover,
        [data-testid="stFormSubmitButton"] > button:hover {
            background-color: #1E40AF !important;
            box-shadow: 0 4px 12px rgba(29, 78, 216, 0.30);
        }

        /* High-contrast st.info / alert boxes (single clean container border, no overlapping layers) */
        [data-testid="stAlert"] {
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
        }
        [data-testid="stAlertContainer"] {
            border-radius: 10px !important;
            box-shadow: none !important;
        }
        /* Info callout (e.g., Tab 3 Data Leakage Prevention Policy) */
        [data-testid="stAlertContainer"]:has([data-testid="stAlertContentInfo"]) {
            background-color: #EFF6FF !important;
            border: 1px solid #BFDBFE !important;
            border-left: 4px solid #2563EB !important;
            border-radius: 10px !important;
            box-shadow: none !important;
            color: #0F172A !important;
        }
        [data-testid="stAlertContentInfo"] {
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
        }
        [data-testid="stAlertContentInfo"],
        [data-testid="stAlertContentInfo"] p,
        [data-testid="stAlertContentInfo"] strong,
        [data-testid="stAlertContentInfo"] span,
        [data-testid="stAlertContentInfo"] li {
            color: #0F172A !important;
        }
        [data-testid="stAlertContentInfo"] code {
            background-color: #DBEAFE !important;
            color: #1E3A8A !important;
            padding: 0.1rem 0.3rem;
            border-radius: 4px;
        }
        /* Ensure success / warning / error feedback alerts also stay high-contrast */
        [data-testid="stAlertContentSuccess"] *,
        [data-testid="stAlertContentWarning"] *,
        [data-testid="stAlertContentError"] * {
            color: #0F172A !important;
        }

        /* Clean, high-contrast left sidebar matching the icy slate-blue theme */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #F8FAFC 0%, #EDF3F9 100%) !important;
            border-right: 1px solid #CBD5E1 !important;
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span {
            color: #1E293B !important;
        }
        [data-testid="stSidebar"] h1,
        [data-testid="stSidebar"] h2,
        [data-testid="stSidebar"] h3,
        [data-testid="stSidebar"] h4 {
            color: #0F2942 !important;
        }
        [data-testid="stSidebar"] a {
            color: #1D4ED8 !important;
            font-weight: 500;
            text-decoration: none;
        }
        [data-testid="stSidebar"] a:hover {
            text-decoration: underline;
        }
        [data-testid="stSidebar"] [data-testid="stMetric"] {
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-left: 4px solid #1D4ED8 !important;
            padding: 0.65rem 0.85rem !important;
        }
        .sidebar-badge {
            display: inline-block;
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #2C5682;
            background-color: rgba(255, 255, 255, 0.8);
            border: 1px dashed #9BB4CE;
            border-radius: 999px;
            padding: 0.25rem 0.72rem;
            margin-bottom: 0.55rem;
        }
        .sidebar-section-title {
            font-size: 1.12rem;
            font-weight: 700;
            color: #0F2942;
            margin: 0 0 0.85rem 0;
            line-height: 1.3;
        }
        .sidebar-metric-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 18px;
            padding: 1rem 1.2rem;
            margin-bottom: 0.8rem;
            box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
        }
        .sidebar-metric-label {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #64748B;
            margin-bottom: 0.2rem;
        }
        .sidebar-metric-value {
            font-size: 1.9rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.15;
            white-space: nowrap;
        }
        .sidebar-note-card {
            background-color: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-radius: 14px;
            padding: 0.8rem 1rem;
            margin-top: 0.2rem;
            margin-bottom: 0.75rem;
            color: #1E3A8A;
            font-size: 0.82rem;
            line-height: 1.45;
        }
        .sidebar-card {
            background-color: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-left: 4px solid #3B6998;
            border-radius: 12px;
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.7rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
            color: #0F172A;
            font-size: 0.86rem;
            line-height: 1.45;
        }
        .sidebar-card strong {
            color: #0F2942;
        }

        /* Subtle dividers */
        hr {
            border-color: #CBD5E1 !important;
            opacity: 0.7;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


apply_custom_theme()

UCI_URL = (
    "https://archive.ics.uci.edu/dataset/697/"
    "predict+students+dropout+and+academic+success"
)
GITHUB_URL = "https://github.com/ecemyakali/students-dropout-ve-academic-success"
LIVE_APP_URL = (
    "https://students-dropout-ve-academic-success-fjbgpsymvxp6zwvavyar4q.streamlit.app/"
)
TARGET_COL = "Target"
RANDOM_STATE = 42
TEST_SIZE = 0.20

NOMINAL_COLS = [
    "Marital status",
    "Application mode",
    "Course",
    "Previous qualification",
    "Nacionality",
    "Mother's qualification",
    "Father's qualification",
    "Mother's occupation",
    "Father's occupation",
]

BINARY_COLS = [
    "Daytime/evening attendance",
    "Displaced",
    "Educational special needs",
    "Debtor",
    "Tuition fees up to date",
    "Gender",
    "Scholarship holder",
    "International",
]

NUMERIC_COLS = [
    "Application order",
    "Previous qualification (grade)",
    "Admission grade",
    "Age at enrollment",
    "Curricular units 1st sem (credited)",
    "Curricular units 1st sem (enrolled)",
    "Curricular units 1st sem (evaluations)",
    "Curricular units 1st sem (approved)",
    "Curricular units 1st sem (grade)",
    "Curricular units 1st sem (without evaluations)",
    "Curricular units 2nd sem (credited)",
    "Curricular units 2nd sem (enrolled)",
    "Curricular units 2nd sem (evaluations)",
    "Curricular units 2nd sem (approved)",
    "Curricular units 2nd sem (grade)",
    "Curricular units 2nd sem (without evaluations)",
    "Unemployment rate",
    "Inflation rate",
    "GDP",
]

CLASS_ORDER = ["Dropout", "Enrolled", "Graduate"]
CLASS_PALETTE = {"Dropout": "#C84B4B", "Enrolled": "#D99126", "Graduate": "#2F855A"}


# ---------------------------------------------------------------------------
# Cached Data Loading, Splitting & Modeling (Leakage-Free)
# ---------------------------------------------------------------------------
@st.cache_data
def load_raw_data() -> pd.DataFrame:
    """Load the raw dataset directly from data.csv without modifying column names."""
    return pd.read_csv("data.csv", sep=";")


@st.cache_data
def load_clean_data() -> pd.DataFrame:
    """Load dataset and sanitize column names (strip trailing whitespace/tabs)."""
    df = load_raw_data().copy()
    df.columns = df.columns.str.strip()
    return df


@st.cache_data
def get_train_test_split(df: pd.DataFrame):
    """Stratified 80/20 train/test split with fixed random_state."""
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


@st.cache_resource
def train_classification_pipeline(X_train: pd.DataFrame, y_train: pd.Series):
    """Build and fit a leakage-free ColumnTransformer + RandomForestClassifier pipeline."""
    nominal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )
    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("nominal", nominal_pipeline, NOMINAL_COLS),
            ("numeric", numeric_pipeline, NUMERIC_COLS),
            ("binary", binary_pipeline, BINARY_COLS),
        ],
        remainder="drop",
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)
    return pipeline


@st.cache_resource
def compute_training_feature_importance(X_train: pd.DataFrame, y_train: pd.Series) -> pd.DataFrame:
    """Fit a Random Forest on the training set only to rank raw predictive features."""
    rf_selector = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf_selector.fit(X_train, y_train)
    importance_df = (
        pd.DataFrame(
            {
                "Feature": X_train.columns,
                "Importance": rf_selector.feature_importances_,
            }
        )
        .sort_values(by="Importance", ascending=False)
        .reset_index(drop=True)
    )
    importance_df["Rank"] = importance_df.index + 1
    return importance_df[["Rank", "Feature", "Importance"]]


@st.cache_data
def evaluate_topk_comparison(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    top_features: list[str],
) -> tuple[float, float]:
    """Compare 5-fold CV accuracy on X_train only (all features vs. top-k) to avoid test leakage."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rf = RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    all_cv_acc = float(cross_val_score(rf, X_train, y_train, cv=cv, scoring="accuracy").mean())
    topk_cv_acc = float(
        cross_val_score(rf, X_train[top_features], y_train, cv=cv, scoring="accuracy").mean()
    )
    return all_cv_acc, topk_cv_acc


# ---------------------------------------------------------------------------
# Load Data & Train Shared Pipeline
# ---------------------------------------------------------------------------
raw_df = load_raw_data()
df = load_clean_data()
X_train, X_test, y_train, y_test = get_train_test_split(df)
model_pipeline = train_classification_pipeline(X_train, y_train)
y_pred = model_pipeline.predict(X_test)
test_accuracy = float(accuracy_score(y_test, y_pred))
test_error_rate = 1.0 - test_accuracy
importance_df = compute_training_feature_importance(X_train, y_train)

# ---------------------------------------------------------------------------
# Sidebar — Stacked Model Metrics Panel & Project Context
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f"""
        <div class="sidebar-badge">LIVE MODEL METRICS</div>
        <div class="sidebar-section-title">Model Performance (Test Set)</div>
        <div class="sidebar-metric-card">
            <div class="sidebar-metric-label">ACCURACY</div>
            <div class="sidebar-metric-value">{test_accuracy:.2%}</div>
        </div>
        <div class="sidebar-metric-card">
            <div class="sidebar-metric-label">ERROR RATE</div>
            <div class="sidebar-metric-value">{test_error_rate:.2%}</div>
        </div>
        <div class="sidebar-note-card">
            Random Forest Classifier evaluated on the 20% stratified test split.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown(
        f"""
        <div class="sidebar-card">
            <strong>🎓 Student Dropout &amp; Success</strong><br>
            <span style="color:#475569; font-size:0.81rem;">Programming for Data Science</span><br>
            <strong>Student:</strong> Ece Yakalı (0515230024)<br>
            <strong>Dataset:</strong> <a href="{UCI_URL}" target="_blank">UCI ID 697</a> · 4,424 rows · 37 cols · 3 classes
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Tab Guide (1–6)", expanded=False):
        st.markdown(
            """
            1. **Data Overview** — Context, schema & target balance
            2. **Data Visualization** — Box plot, histogram & scatter
            3. **Data Pre-processing** — Encoding, heatmap & scale check
            4. **Feature Importance** — Train-only RF ranking & CV check
            5. **Classification Model** — 80/20 pipeline, metrics & CM
            6. **Make a Prediction** — Interactive student outcome form
            """
        )

    st.markdown(
        f"**Links:** [GitHub Repo]({GITHUB_URL}) · [Live App]({LIVE_APP_URL})"
    )

# ---------------------------------------------------------------------------
# Header & Tabs
# ---------------------------------------------------------------------------
st.title("🎓 Predict Students' Dropout and Academic Success")
st.caption(
    "End-to-end multi-class classification workflow using the UCI Higher Education "
    "Student Dropout & Academic Success dataset."
)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1. Data Overview",
        "2. Data Visualization",
        "3. Data Pre-processing",
        "4. Feature Importance & Selection",
        "5. Classification Model",
        "6. Make a Prediction",
    ]
)

# ===========================================================================
# TAB 1: DATA OVERVIEW
# ===========================================================================
with tab1:
    st.header("1. Data Overview")

    st.markdown(
        f"""
        **Dataset:** Predict Students' Dropout and Academic Success  
        **Source:** [UCI Machine Learning Repository (Dataset ID 697)]({UCI_URL})

        #### Problem Statement & Real-World Significance
        Higher education student dropout is a major challenge worldwide, resulting in lost
        academic potential, financial strain on students and families, and reduced institutional
        efficiency. Identifying students at risk of dropping out **early**—using enrollment
        background, socio-economic indicators, and first-year academic performance—enables
        timely intervention before a student leaves university.

        - **Who benefits:** University administrators, academic advisors, scholarship offices,
          student support teams, and students themselves through proactive tutoring, financial
          counseling, and mentoring.
        - **What each row represents:** A single undergraduate student enrolled across diverse
          degree programs (e.g., agronomy, design, education, nursing, journalism, management,
          social service, and technologies) at a higher education institution in Portugal.
        - **Target variable (`Target`):** A 3-class categorical outcome recorded at the end of
          the normal course duration — **`Dropout`**, **`Enrolled`**, or **`Graduate`**.
        - **Predictive variables (36 features):** All 36 non-target columns are predictive
          features covering demographic, socio-economic, macroeconomic, admission, and 1st/2nd
          semester academic performance attributes. **No ID or non-predictive identifier columns
          are present in the dataset.**
        """
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows (Students)", f"{df.shape[0]:,}")
    m2.metric("Total Columns", df.shape[1])
    m3.metric("Predictive Features", df.shape[1] - 1)
    m4.metric("Target Classes", df[TARGET_COL].nunique())

    st.write(f"`df.shape`: **{df.shape}**")

    with st.expander("Preview First 10 Rows", expanded=True):
        st.dataframe(df.head(10), width="stretch")

    col_dtype, col_desc = st.columns([1, 2])
    with col_dtype:
        st.subheader("Column Data Types (`dtypes`)")
        dtype_df = pd.DataFrame(
            {
                "Column": df.columns,
                "Data Type": df.dtypes.astype(str).values,
                "Unique Values": [df[c].nunique() for c in df.columns],
            }
        )
        st.dataframe(dtype_df, width="stretch", height=340)

    with col_desc:
        st.subheader("Summary Statistics (`df.describe()`)")
        st.dataframe(df.describe().T.round(2), width="stretch", height=340)

    st.subheader("Target Class Distribution")
    target_counts = df[TARGET_COL].value_counts().reindex(CLASS_ORDER)
    target_summary = pd.DataFrame(
        {
            "Class": target_counts.index,
            "Count": target_counts.values,
            "Percentage (%)": (target_counts.values / len(df) * 100).round(2),
        }
    )

    dist_left, dist_right = st.columns([1, 2])
    with dist_left:
        st.dataframe(target_summary, width="stretch", hide_index=True)
        st.markdown(
            "The target classes are moderately imbalanced: **Graduate** accounts for nearly "
            "half of all students (~49.9%), **Dropout** represents ~32.1%, and **Enrolled** "
            "is the smallest class (~18.0%). Using stratified train/test splitting preserves "
            "these proportions during evaluation."
        )
    with dist_right:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        sns.barplot(
            data=target_summary,
            x="Class",
            y="Count",
            hue="Class",
            palette=CLASS_PALETTE,
            legend=False,
            ax=ax,
        )
        for idx, row in target_summary.iterrows():
            ax.text(
                idx,
                row["Count"] + 40,
                f"{row['Count']} ({row['Percentage (%)']}%)",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_title("Distribution of Student Academic Outcomes (Target)")
        ax.set_xlabel("Target Class")
        ax.set_ylabel("Number of Students")
        ax.set_ylim(0, target_counts.max() * 1.15)
        st.pyplot(fig)
        plt.close(fig)

# ===========================================================================
# TAB 2: DATA VISUALIZATION
# ===========================================================================
with tab2:
    st.header("2. Data Visualization")
    st.markdown(
        "Explore how academic performance, admission background, and student characteristics "
        "differ across the **`Dropout`**, **`Enrolled`**, and **`Graduate`** classes."
    )

    # --- Chart 1: Box Plot ---
    st.subheader("A. Box Plot — Feature Distribution by Target Class")
    box_feature = st.selectbox(
        "Select a numerical feature for the Box Plot:",
        options=[
            "Curricular units 2nd sem (approved)",
            "Curricular units 2nd sem (grade)",
            "Curricular units 1st sem (approved)",
            "Curricular units 1st sem (grade)",
            "Age at enrollment",
            "Admission grade",
        ],
        index=0,
        key="box_feature",
    )

    c1_plot, c1_text = st.columns([3, 2])
    with c1_plot:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        sns.boxplot(
            data=df,
            x=TARGET_COL,
            y=box_feature,
            order=CLASS_ORDER,
            hue=TARGET_COL,
            palette=CLASS_PALETTE,
            legend=False,
            ax=ax,
        )
        ax.set_title(f"{box_feature} by Target Class")
        ax.set_xlabel("Target Class")
        ax.set_ylabel(box_feature)
        st.pyplot(fig)
        plt.close(fig)

    with c1_text:
        medians = df.groupby(TARGET_COL)[box_feature].median().reindex(CLASS_ORDER)
        st.markdown(
            f"""
            **What this chart shows:** This box plot compares the median, interquartile range
            (IQR), and outliers of **{box_feature}** across all three student outcome groups.

            **Key observations:** The median value is **{medians['Graduate']:.2f}** for
            Graduates, **{medians['Enrolled']:.2f}** for Enrolled students, and
            **{medians['Dropout']:.2f}** for Dropouts, showing a clear separation between
            students who complete their degree and those who leave early.

            **Classification implication:** Strong differences in central tendency and spread
            indicate that `{box_feature}` carries substantial discriminative signal for
            separating `Dropout` from `Graduate`, while `Enrolled` often bridges the two groups.
            """
        )

    st.divider()

    # --- Chart 2: Histogram ---
    st.subheader("B. Histogram — Overlapping Distribution Across Classes")
    hist_feature = st.selectbox(
        "Select a numerical feature for the Histogram:",
        options=[
            "Age at enrollment",
            "Admission grade",
            "Curricular units 1st sem (grade)",
            "Curricular units 2nd sem (grade)",
            "Previous qualification (grade)",
        ],
        index=0,
        key="hist_feature",
    )

    c2_plot, c2_text = st.columns([3, 2])
    with c2_plot:
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        sns.histplot(
            data=df,
            x=hist_feature,
            hue=TARGET_COL,
            hue_order=CLASS_ORDER,
            palette=CLASS_PALETTE,
            bins=25,
            kde=True,
            element="step",
            alpha=0.35,
            ax=ax,
        )
        ax.set_title(f"Distribution of {hist_feature} by Target Class")
        ax.set_xlabel(hist_feature)
        ax.set_ylabel("Student Count")
        st.pyplot(fig)
        plt.close(fig)

    with c2_text:
        means = df.groupby(TARGET_COL)[hist_feature].mean().reindex(CLASS_ORDER)
        st.markdown(
            f"""
            **What this chart shows:** This layered histogram with kernel density curves
            displays the frequency distribution of **{hist_feature}** segmented by student
            outcome.

            **Key observations:** The group means are **{means['Graduate']:.2f}** (Graduate),
            **{means['Enrolled']:.2f}** (Enrolled), and **{means['Dropout']:.2f}** (Dropout).
            For age at enrollment, younger traditional-age students (18–20) heavily concentrate
            in the Graduate group, whereas older students show a noticeably higher proportion
            of dropouts; for semester grades, dropouts exhibit a large spike at `0.0`.

            **Classification implication:** Non-normal, skewed, and zero-inflated distributions
            suggest that non-linear models like Random Forests can capture threshold effects
            more effectively than linear decision boundaries.
            """
        )

    st.divider()

    # --- Chart 3: Scatter Plot ---
    st.subheader("C. Scatter Plot — Relationship Between Two Academic Features")
    sc_col1, sc_col2 = st.columns(2)
    with sc_col1:
        scatter_x = st.selectbox(
            "X-axis feature:",
            options=[
                "Curricular units 1st sem (approved)",
                "Curricular units 1st sem (grade)",
                "Admission grade",
                "Age at enrollment",
            ],
            index=0,
            key="scatter_x",
        )
    with sc_col2:
        scatter_y = st.selectbox(
            "Y-axis feature:",
            options=[
                "Curricular units 2nd sem (approved)",
                "Curricular units 2nd sem (grade)",
                "Curricular units 1st sem (grade)",
                "Previous qualification (grade)",
            ],
            index=0,
            key="scatter_y",
        )

    c3_plot, c3_text = st.columns([3, 2])
    with c3_plot:
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        sns.scatterplot(
            data=df,
            x=scatter_x,
            y=scatter_y,
            hue=TARGET_COL,
            hue_order=CLASS_ORDER,
            palette=CLASS_PALETTE,
            alpha=0.55,
            s=32,
            ax=ax,
        )
        ax.set_title(f"{scatter_x} vs. {scatter_y} by Target Class")
        ax.set_xlabel(scatter_x)
        ax.set_ylabel(scatter_y)
        ax.legend(title="Target", loc="upper left")
        st.pyplot(fig)
        plt.close(fig)

    with c3_text:
        corr_val = df[scatter_x].corr(df[scatter_y])
        st.markdown(
            f"""
            **What this chart shows:** This scatter plot illustrates the joint relationship
            between **{scatter_x}** and **{scatter_y}**, color-coded by the three `Target`
            classes (Pearson *r* = **{corr_val:.2f}**).

            **Key observations:** Students who pass few or zero units in both semesters cluster
            densely near the origin and are overwhelmingly **Dropouts**, while students who
            consistently pass 5+ units in both semesters cluster in the upper-right as
            **Graduates**. **Enrolled** students occupy the middle band with moderate progress.

            **Classification implication:** Combining 1st and 2nd semester performance creates
            well-separated regions in feature space, making multi-feature splits highly accurate
            for distinguishing `Dropout` and `Graduate` while highlighting why `Enrolled` is the
            hardest class to separate cleanly.
            """
        )

# ===========================================================================
# TAB 3: DATA PRE-PROCESSING
# ===========================================================================
with tab3:
    st.header("3. Data Pre-processing")

    st.info(
        "**Data Leakage Prevention Policy:** All data-dependent transformations (imputers, "
        "one-hot encoders, feature importance selectors, and the classifier itself) are fit "
        "**strictly on the training split (`X_train`, 80%)** inside a `scikit-learn` `Pipeline` "
        "and `ColumnTransformer`. The held-out test set (`X_test`, 20%) is only transformed "
        "using parameters learned from `X_train`, ensuring an unbiased performance estimate."
    )

    # --- Step 1: Column Sanitization & Missing Value / Duplicate Check ---
    st.subheader("Step 1: Data Integrity Check (Missing Values, Duplicates & Column Names)")
    missing_total = int(raw_df.isna().sum().sum())
    dup_total = int(raw_df.duplicated().sum())
    dirty_cols = [c for c in raw_df.columns if c != c.strip()]

    p1, p2, p3 = st.columns(3)
    p1.metric("Missing Values", missing_total)
    p2.metric("Duplicate Rows", dup_total)
    p3.metric("Columns with Trailing Whitespace", len(dirty_cols))

    st.markdown(
        f"""
        - **Missing Values:** Explicitly checked across all {raw_df.shape[0]:,} rows and
          {raw_df.shape[1]} columns — **0 missing values exist** in `data.csv`. Even though
          the current dataset is complete, our scikit-learn `Pipeline` includes defensive
          `SimpleImputer` steps (`median` for numeric, `most_frequent` for categorical/binary)
          fit on `X_train` so unseen production inputs with missing fields are handled safely.
        - **Duplicate Rows:** **0 exact duplicate rows** were found.
        - **Before vs. After Column Sanitization:** Raw header column
          `{repr(dirty_cols[0]) if dirty_cols else 'None'}` contained a hidden trailing tab
          character (`\\t`). Stripping whitespace standardizes all column names cleanly.
        """
    )

    before_after_cols = pd.DataFrame(
        {
            "Check": ["Raw column name (index 4)", "Missing values", "Duplicate rows"],
            "Before Pre-processing": [
                repr(dirty_cols[0]) if dirty_cols else "Clean",
                str(missing_total),
                str(dup_total),
            ],
            "After Pre-processing": [
                repr(dirty_cols[0].strip()) if dirty_cols else "Clean",
                "0 (verified + defensive imputer in Pipeline)",
                "0 (verified)",
            ],
        }
    )
    st.dataframe(before_after_cols, width="stretch", hide_index=True)

    st.divider()

    # --- Step 2: Categorical Encoding ---
    st.subheader("Step 2: One-Hot Encoding Nominal Categorical Features (Before vs. After)")
    preprocessor = model_pipeline.named_steps["preprocessor"]
    X_train_transformed = preprocessor.transform(X_train)

    st.markdown(
        f"""
        Although columns such as `Course`, `Application mode`, `Marital status`, `Nacionality`,
        and parental qualifications/occupations are stored as integers in `data.csv`, they are
        **nominal category codes** rather than ordered quantities (e.g., Course `9991` is not
        "greater than" Course `33`). Applying `OneHotEncoder(handle_unknown="ignore")` inside
        the `ColumnTransformer` prevents the model from treating arbitrary IDs as ordinal numbers.
        """
    )

    enc_compare = pd.DataFrame(
        {
            "Stage": ["Before Encoding (Raw X_train)", "After ColumnTransformer (Encoded X_train)"],
            "Rows (Training Set)": [X_train.shape[0], X_train_transformed.shape[0]],
            "Feature Columns": [X_train.shape[1], X_train_transformed.shape[1]],
            "Nominal Columns Handled": [
                f"{len(NOMINAL_COLS)} integer-coded nominal columns",
                f"One-hot expanded ({X_train_transformed.shape[1] - len(NUMERIC_COLS) - len(BINARY_COLS)} binary indicators)",
            ],
        }
    )
    st.dataframe(enc_compare, width="stretch", hide_index=True)

    st.divider()

    # --- Step 3: Correlation Heatmap ---
    st.subheader("Step 3: Correlation Analysis of Key Numerical Features")
    corr_cols = [
        "Previous qualification (grade)",
        "Admission grade",
        "Age at enrollment",
        "Curricular units 1st sem (enrolled)",
        "Curricular units 1st sem (evaluations)",
        "Curricular units 1st sem (approved)",
        "Curricular units 1st sem (grade)",
        "Curricular units 2nd sem (enrolled)",
        "Curricular units 2nd sem (evaluations)",
        "Curricular units 2nd sem (approved)",
        "Curricular units 2nd sem (grade)",
        "Unemployment rate",
        "Inflation rate",
        "GDP",
    ]
    corr_matrix = X_train[corr_cols].corr()

    hm_plot, hm_text = st.columns([3, 2])
    with hm_plot:
        fig, ax = plt.subplots(figsize=(8.5, 6.2))
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            linewidths=0.4,
            annot_kws={"size": 7.5},
            ax=ax,
        )
        ax.set_title("Correlation Heatmap of Key Numerical Features (Training Set)")
        plt.xticks(rotation=45, ha="right", fontsize=8)
        plt.yticks(fontsize=8)
        st.pyplot(fig)
        plt.close(fig)

    with hm_text:
        st.markdown(
            """
            **Interpretation (computed on `X_train` only):**
            - Very strong positive correlations appear between 1st- and 2nd-semester academic
              metrics: for example, `Curricular units 1st sem (approved)` and
              `Curricular units 2nd sem (approved)` (*r* ≈ 0.90), as well as 1st- and
              2nd-semester grades (*r* ≈ 0.84).
            - `Admission grade` and `Previous qualification (grade)` are also moderately
              correlated (*r* ≈ 0.58), reflecting consistent pre-university performance.
            - Macroeconomic variables (`Unemployment rate`, `Inflation rate`, `GDP`) show near-zero
              linear correlation with individual student grades.
            - Because `RandomForestClassifier` handles multicollinear features naturally without
              matrix inversion instability, we retain both semesters so the model can also detect
              students whose performance **drops** between semester 1 and semester 2.
            """
        )

    st.divider()

    # --- Step 4: Scale Check ---
    st.subheader("Step 4: Scale Check — Is Feature Scaling Needed?")
    scale_summary = pd.DataFrame(
        {
            "Feature": [
                "Admission grade",
                "Age at enrollment",
                "Curricular units 2nd sem (grade)",
                "Curricular units 2nd sem (approved)",
                "GDP",
                "Tuition fees up to date (binary)",
            ],
            "Min": [
                X_train["Admission grade"].min(),
                X_train["Age at enrollment"].min(),
                X_train["Curricular units 2nd sem (grade)"].min(),
                X_train["Curricular units 2nd sem (approved)"].min(),
                X_train["GDP"].min(),
                X_train["Tuition fees up to date"].min(),
            ],
            "Max": [
                X_train["Admission grade"].max(),
                X_train["Age at enrollment"].max(),
                X_train["Curricular units 2nd sem (grade)"].max(),
                X_train["Curricular units 2nd sem (approved)"].max(),
                X_train["GDP"].max(),
                X_train["Tuition fees up to date"].max(),
            ],
            "Std Dev": [
                X_train["Admission grade"].std(),
                X_train["Age at enrollment"].std(),
                X_train["Curricular units 2nd sem (grade)"].std(),
                X_train["Curricular units 2nd sem (approved)"].std(),
                X_train["GDP"].std(),
                X_train["Tuition fees up to date"].std(),
            ],
        }
    ).round(2)

    sc_left, sc_right = st.columns([1.2, 1.3])
    with sc_left:
        st.dataframe(scale_summary, width="stretch", hide_index=True)
    with sc_right:
        st.markdown(
            """
            **Decision: Feature scaling is NOT required for our chosen model (`RandomForestClassifier`).**

            - **Why:** Feature ranges differ substantially (e.g., `Admission grade` spans
              95–190 while binary flags are 0–1 and `GDP` spans -4.06 to 3.51). For
              distance-based models like **K-Nearest Neighbors (`KNeighborsClassifier`)**,
              `StandardScaler` would be strictly necessary so large-magnitude features do not
              dominate Euclidean distances.
            - However, **Random Forest** builds decision trees by finding optimal split
              thresholds on individual features, making it **invariant to monotonic scaling**.
              Skipping unnecessary scaling keeps feature thresholds directly interpretable in
              their original units.
            """
        )

# ===========================================================================
# TAB 4: FEATURE IMPORTANCE & SELECTION
# ===========================================================================
with tab4:
    st.header("4. Feature Importance & Selection")
    st.markdown(
        "Feature importances are computed using a **Random Forest Classifier** "
        "(`n_estimators=200`, `random_state=42`) fit **exclusively on the training set "
        "(`X_train`, `y_train`)** to avoid any test-set leakage."
    )

    top_n = st.slider(
        "Number of top features to display in the bar chart:",
        min_value=5,
        max_value=len(importance_df),
        value=15,
        step=1,
    )

    fi_left, fi_right = st.columns([3, 2])
    with fi_left:
        plot_df = importance_df.head(top_n)
        fig, ax = plt.subplots(figsize=(8, max(4.5, top_n * 0.32)))
        steel_palette = sns.blend_palette(
            ["#2C537A", "#3B6998", "#7FA1C3", "#B9CDE0"],
            n_colors=len(plot_df),
        )
        sns.barplot(
            data=plot_df,
            x="Importance",
            y="Feature",
            hue="Feature",
            palette=steel_palette,
            legend=False,
            ax=ax,
        )
        ax.set_title(f"Top {top_n} Most Important Features (Random Forest — Training Set)")
        ax.set_xlabel("Mean Decrease in Impurity (Gini Importance)")
        ax.set_ylabel("Feature")
        st.pyplot(fig)
        plt.close(fig)

    with fi_right:
        st.subheader("Sorted Feature Importance Table")
        st.dataframe(
            importance_df.style.format({"Importance": "{:.4f}"}),
            width="stretch",
            hide_index=True,
            height=420,
        )

    top5 = importance_df.head(5)["Feature"].tolist()
    bottom3 = importance_df.tail(3)["Feature"].tolist()
    top15_features = importance_df.head(15)["Feature"].tolist()
    all_cv_acc, top15_cv_acc = evaluate_topk_comparison(X_train, y_train, top15_features)

    st.subheader("Domain Interpretation & Feature Selection Justification")
    st.markdown(
        f"""
        - **Top Predictive Features:** The highest-ranked predictors are
          **{', '.join(f'`{f}`' for f in top5)}**. This directly aligns with the Tab 2 box plots
          and scatter plots: students' actual 1st- and 2nd-semester course approvals and grades
          are the strongest signals of academic trajectory, followed by financial status
          (`Tuition fees up to date`), `Age at enrollment`, and `Admission grade`.
        - **Least Important Features:** The lowest-ranked features are
          **{', '.join(f'`{f}`' for f in bottom3)}**. These attributes are very sparse (e.g.,
          very few students have educational special needs or international status), so they
          rarely provide high-gain splits across the full student population.
        - **Top-k Selection vs. Full Feature Set & PCA (Training-Set CV Only):** Using 5-fold
          stratified cross-validation strictly on `(X_train, y_train)` (leaving `X_test`
          completely untouched), a Random Forest using only the top 15 features achieves a
          mean CV accuracy of **{top15_cv_acc:.2%}**, compared to **{all_cv_acc:.2%}** using all
          36 features. Because Random Forest naturally down-weights weak features via random
          feature subsampling at each split—and 36 features are computationally fast—we retain
          the full feature set in our final pipeline rather than applying aggressive pruning or
          **PCA** (which would combine features into abstract principal components and reduce
          interpretability for academic advisors).
        """
    )

# ===========================================================================
# TAB 5: CLASSIFICATION MODEL
# ===========================================================================
with tab5:
    st.header("5. Classification Model")

    model_col, metrics_col = st.columns([2, 1])

    with model_col:
        st.subheader("Model Architecture & Choice")
        st.markdown(
            f"""
            - **Train / Test Split:** Stratified **80% training ({len(X_train):,} students)** /
              **20% test ({len(X_test):,} students)** with `random_state={RANDOM_STATE}` and
              `stratify=y` to preserve class ratios.
            - **Leakage-Free Pipeline:**
              1. `ColumnTransformer`:
                 - **Nominal categorical features ({len(NOMINAL_COLS)}):** `SimpleImputer(most_frequent)` → `OneHotEncoder(handle_unknown="ignore")`
                 - **Numerical features ({len(NUMERIC_COLS)}):** `SimpleImputer(median)`
                 - **Binary features ({len(BINARY_COLS)}):** `SimpleImputer(most_frequent)`
              2. **Classifier:** `RandomForestClassifier(n_estimators=200, random_state={RANDOM_STATE})`
            - **Why Random Forest?**
              - Captures non-linear relationships and interactions between semester grades,
                approved units, tuition status, and age without requiring feature scaling.
              - Resistant to outliers, zero-inflated grades, and multicollinearity between 1st-
                and 2nd-semester metrics.
              - Outputs calibrated multi-class probability estimates (`predict_proba`) that are
                directly useful for early-warning risk triage.
            """
        )

    with metrics_col:
        st.subheader("Test Set Performance")
        st.metric("Test Accuracy", f"{test_accuracy:.2%}")
        st.metric("Test Error Rate (1 - Accuracy)", f"{test_error_rate:.2%}")
        st.caption(
            f"Evaluated on {len(X_test):,} unseen test students "
            f"({int(round(test_accuracy * len(X_test)))} correct, "
            f"{int(round(test_error_rate * len(X_test)))} misclassified)."
        )

    st.divider()

    cm_col, rep_col = st.columns([1.2, 1.3])
    with cm_col:
        st.subheader("Confusion Matrix (Test Set)")
        cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
        fig, ax = plt.subplots(figsize=(5.5, 4.3))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=CLASS_ORDER,
            yticklabels=CLASS_ORDER,
            ax=ax,
        )
        ax.set_title("Confusion Matrix on Held-Out Test Set")
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("Actual Class")
        st.pyplot(fig)
        plt.close(fig)

    with rep_col:
        st.subheader("Classification Report (Test Set)")
        report_dict = classification_report(
            y_test,
            y_pred,
            labels=CLASS_ORDER,
            output_dict=True,
            zero_division=0,
        )
        report_df = pd.DataFrame(report_dict).T.round(3)
        st.dataframe(report_df, width="stretch")
        st.markdown(
            "The model achieves strong precision and recall on **`Graduate`** and **`Dropout`**, "
            "while **`Enrolled`** is the most challenging class because currently enrolled "
            "students share overlapping academic patterns with both eventual graduates and "
            "eventual dropouts."
        )

# ===========================================================================
# TAB 6: MAKE A PREDICTION
# ===========================================================================
with tab6:
    st.header("6. Make a Prediction")
    st.markdown(
        "Enter a student's academic, financial, and demographic details below and click "
        "**Predict Student Outcome** to run the exact same trained `scikit-learn` pipeline."
    )

    pred_form_col, pred_side_col = st.columns([2.2, 1])

    # Pre-compute sensible defaults from training set only
    defaults = {}
    for col in X_train.columns:
        if col in NOMINAL_COLS or col in BINARY_COLS:
            defaults[col] = int(X_train[col].mode().iloc[0])
        elif pd.api.types.is_integer_dtype(X_train[col]):
            defaults[col] = int(round(X_train[col].median()))
        else:
            defaults[col] = float(round(X_train[col].median(), 2))

    with pred_side_col:
        st.subheader("Model Reliability")
        st.metric("Test Accuracy", f"{test_accuracy:.2%}")
        st.metric("Test Error Rate", f"{test_error_rate:.2%}")
        st.caption(
            "Model: Random Forest Pipeline (80/20 stratified split). "
            "Always interpret predictions alongside advisor judgment."
        )

    with pred_form_col:
        with st.form("prediction_form"):
            st.subheader("Key Predictive Inputs")
            user_input = dict(defaults)

            r1c1, r1c2, r1c3 = st.columns(3)
            with r1c1:
                user_input["Curricular units 2nd sem (approved)"] = st.number_input(
                    "2nd Sem Approved Units",
                    min_value=0,
                    max_value=26,
                    value=int(defaults["Curricular units 2nd sem (approved)"]),
                    step=1,
                )
                user_input["Curricular units 1st sem (approved)"] = st.number_input(
                    "1st Sem Approved Units",
                    min_value=0,
                    max_value=26,
                    value=int(defaults["Curricular units 1st sem (approved)"]),
                    step=1,
                )
                user_input["Age at enrollment"] = st.number_input(
                    "Age at Enrollment",
                    min_value=17,
                    max_value=70,
                    value=int(defaults["Age at enrollment"]),
                    step=1,
                )

            with r1c2:
                user_input["Curricular units 2nd sem (grade)"] = st.number_input(
                    "2nd Sem Average Grade (0–20)",
                    min_value=0.0,
                    max_value=20.0,
                    value=float(defaults["Curricular units 2nd sem (grade)"]),
                    step=0.1,
                )
                user_input["Curricular units 1st sem (grade)"] = st.number_input(
                    "1st Sem Average Grade (0–20)",
                    min_value=0.0,
                    max_value=20.0,
                    value=float(defaults["Curricular units 1st sem (grade)"]),
                    step=0.1,
                )
                user_input["Admission grade"] = st.number_input(
                    "Admission Grade (95–190)",
                    min_value=95.0,
                    max_value=190.0,
                    value=float(defaults["Admission grade"]),
                    step=0.5,
                )

            with r1c3:
                user_input["Curricular units 2nd sem (enrolled)"] = st.number_input(
                    "2nd Sem Enrolled Units",
                    min_value=0,
                    max_value=26,
                    value=int(defaults["Curricular units 2nd sem (enrolled)"]),
                    step=1,
                )
                user_input["Curricular units 1st sem (enrolled)"] = st.number_input(
                    "1st Sem Enrolled Units",
                    min_value=0,
                    max_value=26,
                    value=int(defaults["Curricular units 1st sem (enrolled)"]),
                    step=1,
                )
                user_input["Previous qualification (grade)"] = st.number_input(
                    "Previous Qualification Grade",
                    min_value=95.0,
                    max_value=190.0,
                    value=float(defaults["Previous qualification (grade)"]),
                    step=0.5,
                )

            r2c1, r2c2, r2c3, r2c4 = st.columns(4)
            with r2c1:
                user_input["Tuition fees up to date"] = st.selectbox(
                    "Tuition Fees Up to Date",
                    options=[1, 0],
                    format_func=lambda v: "Yes (1)" if v == 1 else "No (0)",
                    index=0,
                )
            with r2c2:
                user_input["Scholarship holder"] = st.selectbox(
                    "Scholarship Holder",
                    options=[0, 1],
                    format_func=lambda v: "Yes (1)" if v == 1 else "No (0)",
                    index=0,
                )
            with r2c3:
                user_input["Debtor"] = st.selectbox(
                    "Debtor",
                    options=[0, 1],
                    format_func=lambda v: "Yes (1)" if v == 1 else "No (0)",
                    index=0,
                )
            with r2c4:
                user_input["Gender"] = st.selectbox(
                    "Gender",
                    options=[0, 1],
                    format_func=lambda v: "Male (1)" if v == 1 else "Female (0)",
                    index=0,
                )

            with st.expander("Additional Academic, Demographic & Macroeconomic Inputs"):
                extra_cols = [
                    c
                    for c in X_train.columns
                    if c
                    not in {
                        "Curricular units 2nd sem (approved)",
                        "Curricular units 1st sem (approved)",
                        "Age at enrollment",
                        "Curricular units 2nd sem (grade)",
                        "Curricular units 1st sem (grade)",
                        "Admission grade",
                        "Curricular units 2nd sem (enrolled)",
                        "Curricular units 1st sem (enrolled)",
                        "Previous qualification (grade)",
                        "Tuition fees up to date",
                        "Scholarship holder",
                        "Debtor",
                        "Gender",
                    }
                ]
                ec1, ec2, ec3 = st.columns(3)
                for idx, col_name in enumerate(extra_cols):
                    target_col_ui = [ec1, ec2, ec3][idx % 3]
                    with target_col_ui:
                        if col_name in BINARY_COLS:
                            user_input[col_name] = st.selectbox(
                                col_name,
                                options=[0, 1],
                                index=int(defaults[col_name]),
                                format_func=lambda v: "Yes (1)" if v == 1 else "No (0)",
                                key=f"extra_{col_name}",
                            )
                        elif col_name in NOMINAL_COLS:
                            unique_vals = sorted(int(v) for v in X_train[col_name].unique())
                            default_idx = (
                                unique_vals.index(int(defaults[col_name]))
                                if int(defaults[col_name]) in unique_vals
                                else 0
                            )
                            user_input[col_name] = st.selectbox(
                                col_name,
                                options=unique_vals,
                                index=default_idx,
                                key=f"extra_{col_name}",
                            )
                        elif pd.api.types.is_integer_dtype(X_train[col_name]):
                            user_input[col_name] = st.number_input(
                                col_name,
                                min_value=int(df[col_name].min()),
                                max_value=int(df[col_name].max()),
                                value=int(defaults[col_name]),
                                step=1,
                                key=f"extra_{col_name}",
                            )
                        else:
                            user_input[col_name] = st.number_input(
                                col_name,
                                min_value=float(df[col_name].min()),
                                max_value=float(df[col_name].max()),
                                value=float(defaults[col_name]),
                                step=0.1,
                                key=f"extra_{col_name}",
                            )

            submitted = st.form_submit_button("Predict Student Outcome", type="primary")

        if submitted:
            input_df = pd.DataFrame([user_input])[X_train.columns]
            pred_class = model_pipeline.predict(input_df)[0]
            pred_proba = model_pipeline.predict_proba(input_df)[0]
            classes = list(model_pipeline.classes_)
            prob_df = (
                pd.DataFrame({"Class": classes, "Probability": pred_proba})
                .set_index("Class")
                .reindex(CLASS_ORDER)
                .reset_index()
            )

            if pred_class == "Graduate":
                st.success(f"### Predicted Outcome: **{pred_class}** 🎓")
            elif pred_class == "Dropout":
                st.error(f"### Predicted Outcome: **{pred_class}** ⚠️")
            else:
                st.warning(f"### Predicted Outcome: **{pred_class}** 📚")

            p_left, p_right = st.columns([1, 1.8])
            with p_left:
                prob_display = prob_df.copy()
                prob_display["Probability (%)"] = (prob_display["Probability"] * 100).round(2)
                st.dataframe(
                    prob_display[["Class", "Probability (%)"]],
                    width="stretch",
                    hide_index=True,
                )
            with p_right:
                fig, ax = plt.subplots(figsize=(5.5, 2.8))
                sns.barplot(
                    data=prob_df,
                    x="Class",
                    y="Probability",
                    hue="Class",
                    palette=CLASS_PALETTE,
                    legend=False,
                    ax=ax,
                )
                ax.set_ylim(0, 1.05)
                ax.set_title("Predicted Class Probabilities")
                ax.set_ylabel("Probability")
                ax.set_xlabel("Outcome")
                for i, row in prob_df.iterrows():
                    ax.text(
                        i,
                        row["Probability"] + 0.03,
                        f"{row['Probability']:.1%}",
                        ha="center",
                        fontsize=9,
                        fontweight="bold",
                    )
                st.pyplot(fig)
                plt.close(fig)
