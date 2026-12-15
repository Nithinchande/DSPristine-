from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="DSPristine | Retention Predictor", page_icon="👥", layout="wide")
st.markdown("""
<style>
    .stApp { background: radial-gradient(circle at top right, #172d46 0%, #0b1220 42%, #080d17 100%); color: #e7f0f7; }
    .stApp, .stApp p, .stApp li, .stApp label, .stApp span, .stApp div { color: #e7f0f7; }
    .stApp [data-testid="stCaptionContainer"] p, .stApp small { color: #9fb3c8 !important; }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #10283e 0%, #08111d 100%); border-right: 1px solid #25445b; }
    [data-testid="stSidebar"] *, [data-testid="stSidebar"] p, [data-testid="stSidebar"] label { color: #ffffff !important; }
    h1 { color: #f5fbff; letter-spacing: -1px; }
    h2, h3 { color: #8ee7d6; }
    [data-testid="stHeader"] { background: rgba(8,13,23,.92); }
    [data-testid="stTabs"] [role="tablist"] { gap: 8px; border-bottom: 2px solid #244255; }
    [data-testid="stTabs"] button[role="tab"] { color: #9fb3c8 !important; font-weight: 600; border-radius: 10px 10px 0 0; padding: 12px 18px; }
    [data-testid="stTabs"] button[role="tab"]:hover { color: #8ee7d6 !important; background: #162b3c; }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] { color: #07141e !important; background: #68d8c5; }
    [data-testid="stMetric"] { background: linear-gradient(145deg, #14263a, #101c2c); border: 1px solid #28485c; border-radius: 16px; padding: 16px; box-shadow: 0 8px 20px rgba(0,0,0,.2); }
    [data-testid="stMetricLabel"] { color: #9fb3c8 !important; font-weight: 600; }
    [data-testid="stMetricValue"] { color: #f5fbff !important; }
    .hero { display: none; }
    .hero h2 { color: white; margin: 0 0 8px; }
    .hero p { color: #eaf5ff; margin: 0; font-size: 1.08rem; }
    .info-card { background: #14263a; border-radius: 16px; padding: 18px; min-height: 130px; border-left: 5px solid #68d8c5; box-shadow: 0 8px 20px rgba(0,0,0,.18); }
    .info-card h4 { margin: 0 0 8px; color: #8ee7d6; }
    .info-card p { margin: 0; color: #c7d6e2; }
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, div[data-baseweb="textarea"] > div { background: #14263a !important; border-color: #386078; border-radius: 10px; }
    div[data-baseweb="select"] *, div[data-baseweb="popover"] * { color: #e7f0f7 !important; }
    input, textarea { color: #e7f0f7 !important; }
    .stButton > button, [data-testid="stFormSubmitButton"] button { background: #68d8c5; color: #07141e; border: 0; border-radius: 10px; padding: 10px 18px; font-weight: 700; box-shadow: 0 4px 10px rgba(0,0,0,.2); }
    .stButton > button:hover, [data-testid="stFormSubmitButton"] button:hover { background: #8ee7d6; color: #07141e; }
    [data-testid="stAlert"] { border-radius: 12px; border: 1px solid #386078; background: #14263a; }
    [data-testid="stDataFrame"] { background: #14263a !important; border: 1px solid #386078; border-radius: 12px; overflow: hidden; box-shadow: 0 8px 20px rgba(0,0,0,.2); }
    [data-testid="stDataFrame"] canvas { background: #14263a !important; }
    [data-testid="stTable"] { background: #14263a; color: #e7f0f7; border: 1px solid #386078; border-radius: 12px; }
    [data-testid="stFileUploader"] section { background: #14263a !important; border: 1px dashed #68d8c5; border-radius: 12px; }
    [data-testid="stFileUploader"] section * { color: #e7f0f7 !important; }
    [data-testid="stFileUploader"] section button { background: #203b50 !important; color: #8ee7d6 !important; border: 1px solid #68d8c5 !important; }
    [data-testid="stFileUploader"] section button:hover { background: #2b5366 !important; }
    [data-testid="stFileUploader"] [data-testid="stFileUploaderFile"] { background: #203b50 !important; color: #e7f0f7 !important; border-radius: 8px; }
    .brand-bar { display:flex; justify-content:space-between; align-items:center; padding:18px 22px; margin:4px 0 22px; background:#14263a; border:1px solid #294b61; border-radius:14px; }
    .brand-name { color:#8ee7d6; font-size:1.05rem; font-weight:800; letter-spacing:.08em; text-transform:uppercase; }
    .brand-context { color:#9fb3c8; font-size:.9rem; }
    .section-kicker { color:#68d8c5; font-size:.75rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase; margin-bottom:4px; }
    .stDownloadButton button { background:#203b50 !important; color:#8ee7d6 !important; border:1px solid #386078 !important; }
    /* Landing-page inspired presentation */
    .stApp { background:#ffffff; color:#3d3a46; }
    .stApp, .stApp p, .stApp li, .stApp label, .stApp span, .stApp div { color:#3d3a46; }
    [data-testid="stSidebar"] { background:#3d2a77; }
    [data-testid="stHeader"] { background:#ffffff; }
    .brand-bar { background:linear-gradient(115deg,#3f23d8 0%,#7559ec 72%,#9b83f3 100%); border:0; border-radius:0 0 80px 80px; padding:20px 34px 30px; margin:-1rem -1rem 24px; box-shadow:none; }
    .brand-name, .brand-context { color:#ffffff; }
    [data-testid="stTabs"] [role="tablist"] { justify-content:flex-end; border:0; gap:4px; margin-top:-82px; position:relative; z-index:2; }
    [data-testid="stTabs"] button[role="tab"] { color:#ffffff !important; background:transparent; border:0; border-radius:20px; padding:8px 14px; font-size:.82rem; }
    [data-testid="stTabs"] button[role="tab"]:hover, [data-testid="stTabs"] button[role="tab"][aria-selected="true"] { color:#3f23d8 !important; background:#ffffff; }
    h1,h2,h3 { color:#3d3a46; }
    .landing-hero { display:flex; align-items:center; justify-content:space-between; min-height:300px; padding:35px 55px; margin:0 0 35px; background:linear-gradient(115deg,#ffffff 0%,#ffffff 57%,#eeeaff 57%,#dcd5ff 100%); border-radius:0 0 100px 30px; }
    .landing-copy { max-width:510px; }
    .landing-kicker { color:#5940dc; text-transform:uppercase; letter-spacing:.12em; font-weight:800; font-size:.78rem; }
    .landing-copy h1 { color:#3d3a46; font-size:2.65rem; line-height:1.08; margin:10px 0; }
    .landing-copy p { color:#777283; font-size:1rem; }
    .landing-art { font-size:7rem; filter:drop-shadow(0 12px 8px rgba(67,39,190,.18)); }
    .service-title { text-align:center; margin:25px 0 18px; }
    .service-title h3 { color:#3d3a46; margin:4px 0; }
    .service-title p { color:#888292; }
    .service-card { min-height:125px; color:#ffffff !important; padding:20px; border-radius:0; box-shadow:0 10px 22px rgba(61,44,115,.15); }
    .service-card * { color:#ffffff !important; }
    .service-card h4 { margin:0 0 8px; }
    .service-card p { font-size:.82rem; opacity:.9; }
    [data-testid="stMetric"] { background:#ffffff; border:1px solid #e8e4f4; box-shadow:0 8px 24px rgba(71,51,150,.1); }
    [data-testid="stMetricLabel"] { color:#777283 !important; }
    [data-testid="stMetricValue"] { color:#3f23d8 !important; }
    .info-card { background:#ffffff; border-color:#e8e4f4; box-shadow:0 8px 22px rgba(71,51,150,.1); }
    .info-card h4 { color:#5940dc; }
    .info-card p { color:#777283; }
    [data-testid="stDataFrame"] { background:#ffffff !important; border:1px solid #e5def4; border-radius:14px; box-shadow:0 8px 22px rgba(71,51,150,.1); }
    [data-testid="stDataFrame"] canvas { background:#ffffff !important; }
    div[data-baseweb="select"] > div, div[data-baseweb="input"] > div, div[data-baseweb="textarea"] > div { background:#ffffff !important; border-color:#d9d2ee !important; }
    div[data-baseweb="select"] *, div[data-baseweb="popover"] *, input, textarea { color:#3d3a46 !important; }
    [data-testid="stNumberInput"] input { color:#3d3a46 !important; background:#ffffff !important; }
    [data-testid="stSlider"] [role="slider"] { background:#5940dc !important; }
    [data-testid="stAlert"] { background:#f1edff !important; border:1px solid #c8bdf2 !important; }
    [data-testid="stAlert"] * { color:#3d3a46 !important; }
    [data-testid="stDataFrame"] [data-testid="stDataFrameResizable"] { background:#ffffff !important; }
    [data-testid="stTable"] { background:#ffffff !important; color:#3d3a46 !important; border:1px solid #e5def4; }
</style>
""", unsafe_allow_html=True)

FEATURES = ["Age", "MaritalStatus", "DistanceFromHome", "Department", "JobRole",
            "BusinessTravel", "JobSatisfaction", "YearsAtCompany", "YearsSincePromotion",
            "MonthlyIncome"]
NUMERIC = ["Age", "DistanceFromHome", "JobSatisfaction", "YearsAtCompany",
           "YearsSincePromotion", "MonthlyIncome"]
CATEGORICAL = ["MaritalStatus", "Department", "JobRole", "BusinessTravel"]

@st.cache_data
def demo_data(n=1470, seed=42):
    rng = np.random.default_rng(seed)
    years_at_company = rng.integers(0, 41, n)
    years_since_promotion = np.array([
        rng.integers(0, years + 1) for years in years_at_company
    ])
    departments = ["Sales", "Research & Development", "Human Resources"]
    roles = ["Sales Executive", "Research Scientist", "Laboratory Technician", "Manager", "Healthcare Representative", "Human Resources"]
    df = pd.DataFrame({
        "Age": rng.integers(18, 61, n), "MaritalStatus": rng.choice(["Single", "Married", "Divorced"], n, p=[.32,.46,.22]),
        "DistanceFromHome": rng.integers(1, 30, n), "Department": rng.choice(departments, n, p=[.3,.65,.05]),
        "JobRole": rng.choice(roles, n), "BusinessTravel": rng.choice(["Travel_Rarely", "Travel_Frequently", "Non-Travel"], n, p=[.7,.18,.12]),
        "JobSatisfaction": rng.integers(1, 5, n), "YearsAtCompany": years_at_company,
        "YearsSincePromotion": years_since_promotion, "MonthlyIncome": rng.integers(1000, 20000, n)
    })
    logit = (-1.1 + 1.0*(df.MaritalStatus=="Single") + .65*(df.BusinessTravel=="Travel_Frequently")
             + .55*(df.JobSatisfaction<=2) + .65*(df.YearsSincePromotion>=7) - .00004*df.MonthlyIncome
             + .025*df.DistanceFromHome - .035*df.YearsAtCompany)
    df["Attrition"] = np.where(rng.random(n) < 1/(1+np.exp(-logit)), "Yes", "No")
    return df

@st.cache_data
def load_data(uploaded):
    if uploaded is not None:
        return pd.read_csv(uploaded)
    path = Path("data/employee_attrition.csv")
    return pd.read_csv(path) if path.exists() else demo_data()

@st.dialog("Full table view", width="large")
def show_full_table(data, title):
    st.subheader(title)
    styled = data.style.set_properties(**{"background-color": "#ffffff", "color": "#3d3a46"})
    st.dataframe(styled, use_container_width=True, hide_index=True, height=650)

def searchable_table(data, key, placeholder="Search this table"):
    menu_space, menu = st.columns([12, 1])
    if menu.button("⛶", key=f"fullscreen_{key}", help="Open fullscreen table"):
        show_full_table(data, placeholder.replace("Search ", ""))
    styled = data.style.set_properties(**{"background-color": "#ffffff", "color": "#3d3a46"})
    st.dataframe(styled, use_container_width=True, hide_index=True)
    return data

@st.cache_resource
def train_model(df):
    data = df.dropna(subset=["Attrition"]).copy()
    X, y = data[FEATURES], (data["Attrition"].astype(str).str.lower() == "yes").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.25, stratify=y, random_state=42)
    prep = ColumnTransformer([("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
                              ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL)])
    model = Pipeline([("preprocess", prep), ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))])
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_test)[:, 1]
    thresholds = np.arange(.20, .81, .01)
    scores = [(t, recall_score(y_test, probabilities >= t), precision_score(y_test, probabilities >= t, zero_division=0)) for t in thresholds]
    threshold, recall, precision = max(scores, key=lambda x: .65*x[1] + .35*x[2])
    return model, X_test, y_test, probabilities, threshold, recall, precision

st.markdown("""
<div class="brand-bar">
  <div><div class="brand-name">DSPristine</div><div style="color:#ffffff;font-size:1.55rem;font-weight:700;margin-top:4px">People Intelligence</div></div>
  <div class="brand-context">Overview &nbsp; Analytics &nbsp; Predictions &nbsp; At-risk list</div>
</div>
""", unsafe_allow_html=True)
uploaded = st.sidebar.file_uploader("Upload employee CSV", type="csv")
df = load_data(uploaded)
missing = [c for c in FEATURES + ["Attrition"] if c not in df.columns]
if missing:
    st.error(f"CSV is missing columns: {', '.join(missing)}")
    st.stop()
invalid_promotion_rows = df["YearsSincePromotion"] > df["YearsAtCompany"]
if invalid_promotion_rows.any():
    st.warning(f"{int(invalid_promotion_rows.sum())} row(s) had YearsSincePromotion greater than YearsAtCompany. Values were capped to keep the data logically consistent.")
    df = df.copy()
    df["YearsSincePromotion"] = df[["YearsSincePromotion", "YearsAtCompany"]].min(axis=1)
model, X_test, y_test, probabilities, threshold, recall, precision = train_model(df)

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "EDA & Key Drivers", "Predict Employee", "At-Risk List"])
with tab1:
    st.markdown("""
    <div class="landing-hero">
      <div class="landing-copy">
        <div class="landing-kicker">HR retention workspace</div>
        <h1>Understand your team's retention health</h1>
        <p>Turn employee data into earlier, more supportive retention conversations.</p>
      </div>
      <div class="landing-art">👥</div>
    </div>
    <div class="service-title">
      <div class="landing-kicker">What you can do</div>
      <h3>Explore the workforce from four simple views</h3>
      <p>Start with the overview, then move from insight to action.</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="section-kicker">Executive overview</div>', unsafe_allow_html=True)
    st.subheader("Retention snapshot")
    st.caption("A quick executive view of the uploaded workforce data and the model's early-warning performance.")
    st.markdown("""
    <div class="hero">
      <h2>Understand your team's retention health</h2>
      <p>This page gives HR a quick picture of how many employees are in the data, how often people have left in the past, and how carefully the model finds possible risk.</p>
    </div>
    """, unsafe_allow_html=True)
    c1,c2 = st.columns(2, gap="large")
    c3,c4 = st.columns(2, gap="large")
    attrition_rate = (df.Attrition.astype(str).str.lower() == "yes").mean()*100
    c1.metric("👥 Employees reviewed", f"{len(df):,}"); c2.metric("🚪 Past leave rate", f"{attrition_rate:.1f}%"); c3.metric("🔎 At-risk people found", f"{recall:.1%}"); c4.metric("🚦 Alert sensitivity", f"{threshold:.2f}")
    st.markdown("""
    <div style="height:18px"></div>
    """, unsafe_allow_html=True)
    left, right = st.columns([1.15, .85], gap="large")
    with left:
        st.subheader("Interpretation guide")
        st.markdown("""
        - **Past leave rate**: the percentage of records where employees actually left.
        - **At-risk people found**: how many employees who left in the test sample the model successfully identified. This is recall.
        - **Alert sensitivity**: the probability cut-off used to create an HR alert.
        """)
        st.info("The model is an early-warning assistant. An alert means ‘please check in with this employee’, not ‘this employee will definitely leave’." )
    with right:
        counts = df["Attrition"].astype(str).str.title().value_counts()
        fig, ax = plt.subplots(figsize=(4.2, 2.2))
        ordered = counts.reindex(["No", "Yes"]).dropna()
        percentages = ordered / len(df) * 100
        bars = ax.barh(ordered.index, percentages, color=["#6246d8", "#ff9b66"], height=.5)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of employees (%)", color="#777283", fontsize=9)
        ax.set_title("Historical outcome split", color="#5940dc", fontsize=13, fontweight="bold", pad=10)
        ax.tick_params(axis="y", colors="#3d3a46", labelsize=10)
        ax.tick_params(axis="x", colors="#777283", labelsize=8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="x", alpha=.18)
        for bar, value, count in zip(bars, percentages, ordered):
            ax.text(min(value + 2, 92), bar.get_y() + bar.get_height()/2,
                    f"{value:.0f}%  ({int(count):,})", va="center", color="#3d3a46", fontsize=9, fontweight="bold")
        ax.set_facecolor("#ffffff")
        fig.patch.set_facecolor("#ffffff")
        st.pyplot(fig, use_container_width=True)
    st.subheader("Recommended next step")
    st.caption("Move from summary to action in three steps.")
    a,b,c = st.columns(3)
    with a: st.markdown("<div class='info-card'><h4>1. Look at the overview</h4><p>Understand the size of the employee data and the historical leave rate.</p></div>", unsafe_allow_html=True)
    with b: st.markdown("<div class='info-card'><h4>2. Explore the drivers</h4><p>Open EDA & Key Drivers to see patterns that influence the model.</p></div>", unsafe_allow_html=True)
    with c: st.markdown("<div class='info-card'><h4>3. Take supportive action</h4><p>Use the At-Risk List to prioritize respectful HR conversations.</p></div>", unsafe_allow_html=True)
    st.markdown("<div style='height:22px'></div>", unsafe_allow_html=True)
    st.subheader("Sample employee records")
    st.caption("These are the first 20 rows loaded by the app. Use the download button if you need the full dataset.")
    searchable_table(df.head(20), "overview", "Search employee records")
    st.download_button("Download processed data", df.to_csv(index=False), "employee_attrition.csv", "text/csv")
with tab2:
    st.markdown('<div class="section-kicker">Model intelligence</div>', unsafe_allow_html=True)
    counts = df["Attrition"].value_counts()
    fig, ax = plt.subplots(figsize=(3.0, 1.7))
    counts.plot.bar(ax=ax, color=["#6246d8", "#ff9b66"])
    ax.set_ylabel("Employees")
    ax.set_title("Attrition distribution")
    st.pyplot(fig, use_container_width=False)
    st.subheader("Top drivers (absolute logistic coefficients)")
    names = model.named_steps["preprocess"].get_feature_names_out(); coefs = model.named_steps["classifier"].coef_[0]
    drivers = pd.DataFrame({"Feature": names, "Impact": coefs, "Absolute impact": np.abs(coefs)}).sort_values("Absolute impact", ascending=False).head(10)
    st.bar_chart(drivers.set_index("Feature")["Impact"])
    searchable_table(drivers[["Feature", "Impact"]], "drivers", "Search feature drivers")
with tab3:
    st.markdown('<div class="section-kicker">Individual assessment</div>', unsafe_allow_html=True)
    st.subheader("Assess an employee")
    with st.form("predict"):
        cols = st.columns(3)
        values = {}
        values["Age"] = cols[0].number_input("Age", 18, 70,  thirty:=35)
        values["MaritalStatus"] = cols[1].selectbox("Marital status", ["Single", "Married", "Divorced"])
        values["DistanceFromHome"] = cols[2].number_input("Distance from home (km)", 1, 100, 10)
        values["Department"] = cols[0].selectbox("Department", sorted(df.Department.dropna().unique()))
        values["JobRole"] = cols[1].selectbox("Job role", sorted(df.JobRole.dropna().unique()))
        values["BusinessTravel"] = cols[2].selectbox("Business travel", ["Travel_Rarely", "Travel_Frequently", "Non-Travel"])
        values["JobSatisfaction"] = cols[0].slider("Job satisfaction (1-4)", 1, 4, 3)
        values["YearsAtCompany"] = cols[1].number_input("Years at company", 0, 50, 5)
        values["YearsSincePromotion"] = cols[2].number_input("Years since promotion", 0, int(values["YearsAtCompany"]), min(2, int(values["YearsAtCompany"])))
        values["MonthlyIncome"] = cols[0].number_input("Monthly income", 500, 100000, 5000)
        submitted = st.form_submit_button("Predict retention risk")
    if submitted:
        row = pd.DataFrame([values])[FEATURES]; p = model.predict_proba(row)[0,1]; leave = p >= threshold
        if leave:
            st.error(f"LEAVE RISK — probability {p:.1%}")
        else:
            st.success(f"STAY — probability of leaving {p:.1%}")
        st.caption("This is a decision-support signal, not a final HR decision. Combine it with employee conversations and context.")
with tab4:
    st.markdown('<div class="section-kicker">Action queue</div>', unsafe_allow_html=True)
    test_results = X_test.copy(); test_results["Leave probability"] = probabilities; test_results["Risk"] = np.where(probabilities >= threshold, "At Risk", "Lower Risk")
    st.subheader("At-risk employees in the scored test sample")
    at_risk = test_results.query("Risk == 'At Risk'").sort_values("Leave probability", ascending=False)
    searchable_table(at_risk, "at_risk", "Search at-risk employees")
    st.download_button("Download at-risk list", at_risk.to_csv(index=False), "at_risk_employees.csv", "text/csv")

