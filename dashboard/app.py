from pathlib import Path
import sys, json, warnings
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.feature_engineering import FEATURES

st.set_page_config(
    page_title="MandiLens | Potato Price Regimes",
    page_icon="🥔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------- Theme ---------------------------------------
st.markdown("""
<style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1500px;}
    [data-testid="stSidebar"] {background: #f4f7f4;}
    .hero {
        padding: 1.35rem 1.6rem; border-radius: 18px;
        background: linear-gradient(115deg, #123b2a 0%, #246b45 65%, #4b9560 100%);
        color: white; margin-bottom: 1.1rem;
    }
    .hero h1 {color: white; margin: 0; font-size: 2.05rem;}
    .hero p {color: #e5f2e8; margin: .35rem 0 0 0; font-size: 1rem;}
    .metric-card {
        background: white; border: 1px solid #e4eae5; border-radius: 14px;
        padding: 14px 16px; min-height: 100px;
    }
    .metric-label {color:#65756a; font-size:.82rem; margin-bottom:5px;}
    .metric-value {color:#173d2b; font-size:1.55rem; font-weight:700;}
    .small-note {color:#65756a; font-size:.82rem;}
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e4eae5;
        padding: 12px 14px; border-radius: 12px;
    }
    .section-kicker {color:#368153; font-weight:700; text-transform:uppercase; letter-spacing:.08em; font-size:.72rem;}
</style>
""", unsafe_allow_html=True)

# ------------------------------- Data ----------------------------------------
REQUIRED = [
    ROOT/"data/processed/potato_featured.csv",
    ROOT/"data/processed/potato_regime_labelled.csv",
    ROOT/"data/processed/mandi_coverage_summary.csv",
    ROOT/"outputs/reports/regime_price_separation.csv",
    ROOT/"outputs/reports/yearly_regime_stability.csv",
    ROOT/"outputs/reports/historical_waiting_outcomes.csv",
    ROOT/"models/regime_model.pkl", ROOT/"models/scaler.pkl",
    ROOT/"models/model_metadata.json"
]
missing = [str(p.relative_to(ROOT)) for p in REQUIRED if not p.exists()]
if missing:
    st.error("Project artifacts are missing. Run `python train.py` from the project root.")
    st.code("\n".join(missing))
    st.stop()

@st.cache_data(show_spinner="Loading project data...")
def load_data():
    featured = pd.read_csv(ROOT/"data/processed/potato_featured.csv", parse_dates=["Price Date"])
    labelled = pd.read_csv(ROOT/"data/processed/potato_regime_labelled.csv", parse_dates=["Price Date"])
    mandi = pd.read_csv(ROOT/"data/processed/mandi_coverage_summary.csv",
                        parse_dates=["first_date","last_date"])
    separation = pd.read_csv(ROOT/"outputs/reports/regime_price_separation.csv")
    yearly = pd.read_csv(ROOT/"outputs/reports/yearly_regime_stability.csv")
    outcomes = pd.read_csv(ROOT/"outputs/reports/historical_waiting_outcomes.csv",
                           parse_dates=["Price Date","Target_Date","Future_Date"])
    outcome_summary_path = ROOT/"outputs/reports/waiting_outcome_summary.csv"
    outcome_summary = pd.read_csv(outcome_summary_path) if outcome_summary_path.exists() else pd.DataFrame()
    baseline_path = ROOT/"outputs/reports/monthly_average_baseline.csv"
    baseline = pd.read_csv(baseline_path) if baseline_path.exists() else pd.DataFrame()
    return featured, labelled, mandi, separation, yearly, outcomes, outcome_summary, baseline

@st.cache_resource
def load_model():
    model = joblib.load(ROOT/"models/regime_model.pkl")
    scaler = joblib.load(ROOT/"models/scaler.pkl")
    metadata = json.loads((ROOT/"models/model_metadata.json").read_text(encoding="utf-8"))
    evaluation = json.loads((ROOT/"outputs/reports/cluster_selection.json").read_text(encoding="utf-8"))
    return model, scaler, metadata, evaluation

featured, labelled, mandi, separation, yearly, outcomes, outcome_summary, baseline = load_data()
model, scaler, metadata, evaluation = load_model()
latest_dataset_date = featured["Price Date"].max()
today = pd.Timestamp.now().normalize()
data_age = int((today - latest_dataset_date.normalize()).days) if pd.notna(latest_dataset_date) else None

# ------------------------------- Helpers -------------------------------------
def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def page_heading(kicker, title, text=None):
    st.markdown(f'<div class="section-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.header(title)
    if text:
        st.caption(text)

def money(v):
    return "—" if pd.isna(v) else f"₹{float(v):,.0f}"

def market_filters():
    st.sidebar.markdown("---")
    st.sidebar.subheader("Explore a mandi")
    states = sorted(featured["STATE"].dropna().unique().tolist())
    state = st.sidebar.selectbox("State", states, key="filter_state")
    s = featured[featured["STATE"] == state]
    districts = sorted(s["District Name"].dropna().unique().tolist())
    district = st.sidebar.selectbox("District", districts, key="filter_district")
    s = s[s["District Name"] == district]
    markets = sorted(s["Market Name"].dropna().unique().tolist())
    market = st.sidebar.selectbox("Mandi / Market", markets, key="filter_market")
    s = s[s["Market Name"] == market]
    varieties = sorted(s["Variety"].dropna().unique().tolist())
    variety = st.sidebar.selectbox("Variety", varieties, key="filter_variety")
    s = s[s["Variety"] == variety]
    grades = sorted(s["Grade"].dropna().unique().tolist())
    grade = st.sidebar.selectbox("Grade", grades, key="filter_grade")
    return state, district, market, variety, grade

def selected_series(state, district, market, variety, grade):
    mask = ((featured["STATE"]==state) & (featured["District Name"]==district) &
            (featured["Market Name"]==market) & (featured["Variety"]==variety) &
            (featured["Grade"]==grade))
    series = featured.loc[mask].sort_values("Price Date").copy()
    lmask = ((labelled["STATE"]==state) & (labelled["District Name"]==district) &
             (labelled["Market Name"]==market) & (labelled["Variety"]==variety) &
             (labelled["Grade"]==grade))
    history = labelled.loc[lmask].sort_values("Price Date").copy()
    return series, history

def current_regime(series):
    latest = series.iloc[-1]
    row = latest[FEATURES].astype(float).to_frame().T
    for col, bounds in metadata.get("feature_clip_bounds", {}).items():
        if col in row:
            row[col] = row[col].clip(float(bounds[0]), float(bounds[1]))
    cluster = int(model.predict(scaler.transform(row[FEATURES]))[0])
    label = metadata.get("cluster_mapping", {}).get(str(cluster), f"Cluster {cluster}")
    return latest, label, cluster

# ------------------------------- Sidebar -------------------------------------
st.sidebar.markdown("## 🥔 MandiLens")
st.sidebar.caption("Price behaviour regime discovery")
page = st.sidebar.radio(
    "PROJECT PAGES",
    ["Project overview", "Current mandi regime", "Historical regime explorer",
     "Sell now vs. wait", "Model evaluation", "Data & methodology"],
    label_visibility="visible"
)
state, district, market, variety, grade = market_filters()
st.sidebar.markdown("---")
st.sidebar.caption("SIH 2026 · Problem ID SIH26132")
st.sidebar.caption("Potato · Uttar Pradesh · Tamilnadu · Haryana")

# ------------------------------- Overview ------------------------------------
if page == "Project overview":
    hero("MandiLens", "Understand today's available mandi price behaviour through historical market patterns.")
    st.markdown("### Price Behaviour Regime Discovery for Farmer Market Decisions")
    st.write("Farmers often sell immediately after harvest because it is difficult to know whether a mandi price is relatively low, typical or high for that market. MandiLens organises historical price observations into behaviour regimes and shows what happened after similar historical observations.")
    if data_age is not None and data_age > 14:
        st.warning(f"Dataset freshness: the latest observation is **{latest_dataset_date:%d %B %Y}** ({data_age} days old). This is historical data, not a live market feed.")
    col1,col2,col3,col4 = st.columns(4)
    col1.metric("Potato observations", f"{len(featured):,}")
    col2.metric("Mandi series", f"{len(mandi):,}")
    col3.metric("Coverage-eligible series", f"{int(mandi['coverage_eligible'].sum()):,}")
    col4.metric("Latest dataset date", latest_dataset_date.strftime("%d %b %Y"))
    st.markdown("### What this project does")
    a,b,c = st.columns(3)
    with a:
        st.markdown("#### 1 · Discover")
        st.write("Uses unsupervised K-Means clustering to discover recurring price-behaviour patterns.")
    with b:
        st.markdown("#### 2 · Understand")
        st.write("Compares regime price distributions, frequency and behaviour across years.")
    with c:
        st.markdown("#### 3 · Explore outcomes")
        st.write("Compares immediate selling with later observed prices at 7, 15, 30 and 60 days.")
    st.markdown("### Project coverage")
    st.write("**Commodity:** Potato")
    st.write("**States:** " + ", ".join(metadata["selected_states"]))
    st.write("**Source period:** " + featured["Price Date"].min().strftime("%d %b %Y") +
             " – " + latest_dataset_date.strftime("%d %b %Y"))
    st.info("The system describes historical evidence. It does not predict future prices or guarantee that waiting will be profitable.")

# ------------------------------- Current regime ------------------------------
elif page == "Current mandi regime":
    hero("Current mandi regime", "A latest-observation view for the market selected in the sidebar.")
    series, history = selected_series(state,district,market,variety,grade)
    if series.empty:
        st.warning("No feature-ready observations exist for this selection.")
        st.stop()
    latest, regime, cluster = current_regime(series)
    obs_date = pd.Timestamp(latest["Price Date"])
    age = int((today-obs_date.normalize()).days)
    st.markdown(f"**{market}, {district}, {state}** · {variety} · {grade}")
    c1,c2,c3 = st.columns(3)
    c1.metric("Latest modal price", money(latest["Modal_Price"]), help="Dataset price unit is assumed to be ₹/quintal; verify source metadata.")
    c2.metric("Latest reported date", obs_date.strftime("%d %b %Y"))
    c3.metric("Discovered behaviour", regime)
    if age > 14:
        st.error(f"Stale observation: {age} days old. Do not interpret this as the current live mandi price.")
    elif age > 7:
        st.warning(f"The latest observation is {age} days old. Verify with the mandi before making a decision.")
    else:
        st.success("The selected dataset observation is recent. It is still a reported observation, not a real-time quote.")
    st.markdown("### Recent price movement")
    chart = px.line(series.tail(60), x="Price Date", y="Modal_Price", markers=True,
                    labels={"Price Date":"Reporting date","Modal_Price":"Modal price (₹/quintal)"})
    st.plotly_chart(chart,use_container_width=True)
    if len(history):
        st.markdown("### How does this compare with the market's own history?")
        fig = px.scatter(history.tail(250),x="Price Date",y="Modal_Price",color="regime",
                         labels={"Price Date":"Reporting date","Modal_Price":"Modal price (₹/quintal)"},
                         title="Historical observations coloured by discovered regime")
        st.plotly_chart(fig,use_container_width=True)
    st.caption("Regime is assigned using the saved scaler and K-Means model with the same lagged features used during training.")

# ------------------------------- Historical explorer -------------------------
elif page == "Historical regime explorer":
    hero("Historical regime explorer", "Explore how the discovered price behaviours appeared in the historical record.")
    st.markdown("### Regime price separation")
    st.plotly_chart(px.box(labelled,x="regime",y="Modal_Price",points=False,
                           labels={"regime":"Discovered behaviour","Modal_Price":"Modal price (₹/quintal)"}),
                    use_container_width=True)
    c1,c2=st.columns(2)
    with c1:
        st.markdown("#### Number of observations in each regime")
        counts=labelled["regime"].value_counts().rename_axis("Regime").reset_index(name="Observations")
        st.plotly_chart(px.bar(counts,x="Regime",y="Observations"),use_container_width=True)
    with c2:
        st.markdown("#### Median realised price by regime")
        st.plotly_chart(px.bar(separation,x="regime",y="median_price",
                               labels={"regime":"Regime","median_price":"Median modal price (₹/quintal)"}),
                        use_container_width=True)
    st.markdown("### Regime behaviour for selected mandi")
    _, history=selected_series(state,district,market,variety,grade)
    if history.empty:
        st.info("No labelled historical observations for the selected market.")
    else:
        st.plotly_chart(px.scatter(history,x="Price Date",y="Modal_Price",color="regime",
                                   labels={"Price Date":"Reporting date","Modal_Price":"Modal price (₹/quintal)"}),
                        use_container_width=True)
        st.dataframe(history[["Price Date","Modal_Price","regime"]].tail(50),use_container_width=True)
    st.markdown("### Year-wise regime characteristics")
    st.plotly_chart(px.line(yearly,x="Year",y="median_price",color="regime",markers=True,
                            labels={"median_price":"Median modal price (₹/quintal)"}),
                    use_container_width=True)
    st.caption("Cluster names are assigned by the median realised price across the fitted dataset. They are descriptive, not predefined ground-truth labels.")

# ------------------------------- Selling outcomes ----------------------------
elif page == "Sell now vs. wait":
    hero("Sell now vs. wait", "Look at what happened to prices after similar historical observations.")
    _, history=selected_series(state,district,market,variety,grade)
    mask=((outcomes["STATE"]==state)&(outcomes["District Name"]==district)&
          (outcomes["Market Name"]==market)&(outcomes["Variety"]==variety)&
          (outcomes["Grade"]==grade))
    local=outcomes.loc[mask].copy()
    st.write(f"Selected market: **{market}**, {district}, {state} · {variety} · {grade}")
    if local.empty:
        st.warning("There are no supported future-price matches for this market in the chronological evaluation period.")
    else:
        regime_options=sorted(local["regime"].dropna().unique())
        selected_regime=st.selectbox("Historical regime",regime_options)
        horizons=sorted(local["horizon_days"].dropna().unique().astype(int))
        selected_horizon=st.select_slider("Waiting horizon (days)",options=horizons,value=horizons[0])
        view=local[(local["regime"]==selected_regime)&(local["horizon_days"]==selected_horizon)]
        if view.empty:
            st.info("No matched observations for this combination.")
        else:
            favourable=(view["gross_change_pct"]>0).mean()*100
            unfavourable=(view["gross_change_pct"]<0).mean()*100
            c1,c2,c3=st.columns(3)
            c1.metric("Matched historical cases",f"{len(view):,}")
            c2.metric("Median gross price change",f"{view['gross_change_pct'].median():+.2f}%")
            c3.metric("Cases with a higher later price",f"{favourable:.1f}%")
            st.plotly_chart(px.histogram(view,x="gross_change_pct",nbins=35,
                labels={"gross_change_pct":"Gross modal-price change (%)"},
                title="Distribution of later observed price changes"),use_container_width=True)
            st.dataframe(view[["Price Date","Modal_Price","Future_Date","Future_Price",
                               "future_observation_gap_days","gross_change_pct","outcome"]].head(100),
                         use_container_width=True)
            st.caption(f"{unfavourable:.1f}% of matched cases had a lower later price. Future price is the first reported observation on/after the target horizon, within 3 calendar days.")
    st.warning("These are gross price comparisons, not profit estimates. Storage costs, quality loss, transport, labour and other costs are not supplied. Historical outcomes do not guarantee future price movements.")

# ------------------------------- Evaluation ----------------------------------
elif page == "Model evaluation":
    hero("Model evaluation", "Review the quantitative checks required by the SIH problem statement.")
    k1,k2,k3=st.columns(3)
    k1.metric("Selected cluster count",str(metadata["selected_k"]))
    k2.metric("Chronological holdout silhouette",
              f"{evaluation['test_silhouette']:.3f}" if evaluation.get("test_silhouette") is not None else "N/A")
    k3.metric("Training cutoff",pd.Timestamp(metadata["training_cutoff"]).strftime("%d %b %Y"))
    st.markdown("### Candidate cluster comparison")
    candidates=pd.DataFrame(evaluation["candidates"])
    st.dataframe(candidates,use_container_width=True)
    st.markdown("### Realised price separation")
    st.dataframe(separation,use_container_width=True)
    st.plotly_chart(px.bar(separation,x="regime",y="median_price",
                           labels={"regime":"Discovered regime","median_price":"Median modal price (₹/quintal)"}),
                    use_container_width=True)
    st.markdown("### Stability across years")
    st.plotly_chart(px.line(yearly,x="Year",y="median_price",color="regime",markers=True,
                            labels={"median_price":"Median modal price (₹/quintal)"}),
                    use_container_width=True)
    st.dataframe(yearly,use_container_width=True)
    if not baseline.empty:
        st.markdown("### Monthly average price baseline")
        if "Previous_Month_Average" in baseline.columns:
            b=baseline.dropna(subset=["Previous_Month_Average"]).copy()
            b["Baseline_Difference_Pct"]=(b["Modal_Price"]/b["Previous_Month_Average"]-1)*100
            st.metric("Observations with previous-month baseline",f"{len(b):,}")
            st.plotly_chart(px.histogram(b,x="Baseline_Difference_Pct",nbins=40,
                labels={"Baseline_Difference_Pct":"Difference from previous month's average (%)"}),
                use_container_width=True)
        else:
            st.info("Baseline output is available in the reports folder; rerun training to regenerate the updated previous-month baseline.")
    else:
        st.info("Monthly baseline report has not been generated.")
    st.error("Validation note: the current K=2 solution is highly imbalanced. A high silhouette score does not by itself prove farmer usefulness. Review cluster profiles and market-level behaviour before making operational recommendations.")

# ------------------------------- Methodology ---------------------------------
elif page == "Data & methodology":
    hero("Data & methodology", "Transparent information about the dataset, features and modelling decisions.")
    st.markdown("### Dataset")
    st.write("Commodity: Potato")
    st.write("Selected states: " + ", ".join(metadata["selected_states"]))
    st.write(f"Observations used for features: {len(featured):,}")
    st.write(f"Market/variety/grade series: {len(mandi):,}")
    st.write(f"Latest available observation: {latest_dataset_date:%d %B %Y}")
    st.markdown("### Engineered features")
    st.write("- Price relative to previous 7-observation mean")
    st.write("- Price relative to previous 30-observation mean")
    st.write("- One-observation percentage return")
    st.write("- Seven-observation momentum")
    st.write("- Seven- and 30-observation rolling volatility")
    st.write("- Intraday min-to-max spread relative to modal price")
    st.markdown("### Modelling decisions")
    st.write("K-Means is fitted on standardised lagged price-behaviour features. Candidate K values from 2 to 5 are compared using a sampled silhouette score. The split is chronological; the latest 20% of reporting dates are held out.")
    st.write("Features are calculated independently for each state/district/market/variety/grade time series. The dataset is irregular, so rolling windows refer to prior observations, not necessarily calendar days.")
    st.markdown("### Data quality and limitations")
    audit_path=ROOT/"outputs/reports/data_audit.json"
    if audit_path.exists():
        audit=json.loads(audit_path.read_text())
        st.json(audit)
    st.warning("The source data is not live. Mandi reporting date is not the farmer's harvest date. Historical waiting outcomes are observational. Cost fields are unavailable, so the system cannot calculate net profit or provide a guaranteed sell/hold recommendation.")
    st.markdown("### Project identification")
    st.write("**Smart India Hackathon 2026**")
    st.write("**Problem Statement ID:** SIH26132")
    st.write("**Organisation:** Government of Maharashtra")
    st.write("**Theme:** Strengthening market linkages and price discovery for farmers")
