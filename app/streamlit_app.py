"""Interactive Streamlit application for Smart Logistics Intelligence."""

from datetime import date, datetime, time, timedelta
import json
import math
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/clean_logistics.csv"
MODEL = ROOT / "models/delivery_time_model.joblib"
METADATA = ROOT / "models/model_metadata.json"
TABLES = ROOT / "outputs/tables"
FIGURES = ROOT / "outputs/figures"

NAVY, BLUE, SLATE, PALE = "#243B53", "#0D9488", "#64748B", "#F5F7FA"
PAGES = ["Home", "Logistics Business Dashboard", "Data Quality", "Exploratory Data Analysis", "Model Performance", "Delivery Time Prediction", "About Project"]

st.set_page_config(page_title="Smart Logistics Intelligence", page_icon="◈", layout="wide", initial_sidebar_state="expanded")
st.markdown(f"""
<style>
:root {{ --navy:{NAVY}; --blue:{BLUE}; --slate:{SLATE}; --pale:{PALE}; }}
.stApp, [data-testid="stAppViewContainer"] {{ background:var(--pale); color:var(--navy); }}
[data-testid="stHeader"] {{ background:rgba(245,247,250,.94); }}
[data-testid="stSidebar"] {{ background:#FFFFFF; border-right:1px solid #E2E8F0; box-shadow:4px 0 18px rgba(36,59,83,.08); }}
[data-testid="stSidebar"] * {{ color:var(--navy) !important; }}
.brand {{ display:flex; align-items:center; gap:.65rem; margin:.2rem 0 .2rem; }}
.brand-icon {{ width:2rem; height:2rem; padding:.38rem; border-radius:10px; background:#E6FFFB; color:var(--blue); }}
.brand-name {{ color:var(--navy); font-size:1.18rem; font-weight:750; letter-spacing:-.02em; }}
[data-testid="stSidebar"] [data-testid="stRadio"] > div {{ gap:.35rem; }}
[data-testid="stSidebar"] [data-testid="stRadio"] label {{ padding:.66rem .75rem; border:1px solid transparent; border-radius:10px; margin:.12rem 0; transition:background .15s ease,border-color .15s ease; }}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {{ background:#F0FDFA; border-color:#CCFBF1; }}
[data-testid="stSidebar"] [data-testid="stRadio"] input[type="radio"] {{ appearance:none; width:0; height:0; position:absolute; opacity:0; }}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {{ background:#E6FFFB; border:1px solid #99F6E4; border-left:4px solid var(--blue); padding-left:.55rem; font-weight:700; }}
[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {{ display:none !important; }}
h1,h2,h3,h4,h5,h6 {{ color:var(--navy) !important; letter-spacing:-.02em; }}
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li, label, .stCaption {{ color:var(--slate) !important; }}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"], [data-testid="stSidebar"] p {{ color:var(--slate) !important; }}
.hero {{ background:linear-gradient(135deg,#FFFFFF,#F0FDFA); padding:2.35rem 2.5rem; border:1px solid #E2E8F0; border-left:7px solid var(--blue); border-radius:18px; color:var(--navy); margin:0 0 1.4rem; box-shadow:0 8px 24px rgba(36,59,83,.08); }}
.hero h1,.hero p {{ color:var(--navy) !important; margin:0; }} .hero h1 {{ font-size:2.35rem; margin-bottom:.45rem; }} .hero p {{ font-size:1.05rem; color:var(--slate) !important; }}
.notice {{ background:#F0FDFA; color:#334155; border:1px solid #99F6E4; border-left:5px solid var(--blue); padding:.85rem 1rem; border-radius:10px; margin:0 0 1rem; }}
.kpi {{ background:#FFFFFF; color:var(--navy); border:1px solid #E2E8F0; border-top:4px solid var(--blue); border-radius:14px; padding:1rem 1.05rem; height:128px; min-height:128px; box-sizing:border-box; display:flex; flex-direction:column; justify-content:center; overflow:hidden; box-shadow:0 5px 18px rgba(36,59,83,.08); }}
.kpi-label {{ color:#64748B; font-size:.82rem; font-weight:600; line-height:1.2; }} .kpi-value {{ color:var(--navy); font-size:clamp(1rem,1.35vw,1.55rem); line-height:1.15; font-weight:750; margin:.3rem 0; min-height:2.35rem; display:flex; align-items:center; white-space:normal; overflow-wrap:anywhere; word-break:break-word; }} .kpi-caption {{ color:#64748B; font-size:.75rem; line-height:1.2; }}
.stTabs {{ margin-top:1.25rem; }}
@media (max-width: 900px) {{ .kpi {{ height:124px; min-height:124px; padding:.85rem; }} .kpi-value {{ font-size:1.15rem; }} }}
@media (max-width: 640px) {{ .kpi {{ height:auto; min-height:116px; }} .kpi-value {{ font-size:1.1rem; }} }}
div[data-baseweb="select"] > div,input,textarea {{ background:#FFFFFF !important; color:#334155 !important; border:1px solid #CBD5E1 !important; border-radius:9px !important; }}
div[data-baseweb="select"] span, div[data-baseweb="select"] input {{ color:#334155 !important; }}
input::placeholder {{ color:#64748B !important; }}
[data-baseweb="popover"], [data-baseweb="menu"], [role="listbox"] {{ background:#FFFFFF !important; color:#334155 !important; border:1px solid #E2E8F0 !important; box-shadow:0 10px 24px rgba(36,59,83,.12) !important; }}
[role="option"] {{ background:#FFFFFF !important; color:#334155 !important; }} [role="option"]:hover {{ background:#F0FDFA !important; color:var(--navy) !important; }}
button[kind="primaryFormSubmit"],button[data-testid="baseButton-primary"],.stButton > button[kind="primary"],.stFormSubmitButton > button {{ background:var(--blue) !important; color:#FFFFFF !important; border:0 !important; border-radius:9px !important; box-shadow:0 4px 10px rgba(13,148,136,.2); font-weight:700 !important; }}
button[kind="primaryFormSubmit"] *,button[data-testid="baseButton-primary"] *,button[kind="primary"] *,[data-testid="stFormSubmitButton"] * {{ color:#FFFFFF !important; font-weight:700 !important; }}
button[kind="secondary"],button[data-testid="baseButton-secondary"] {{ color:var(--navy) !important; border:1px solid #CBD5E1 !important; background:#FFFFFF !important; border-radius:9px !important; }}
.stTabs [data-baseweb="tab"] {{ color:var(--slate) !important; padding:0 .85rem .65rem; }} .stTabs [aria-selected="true"] {{ color:var(--navy) !important; border-bottom-color:var(--blue) !important; }}
[data-testid="stDataFrame"] {{ border:1px solid #E2E8F0; border-radius:10px; overflow:hidden; background:#FFFFFF; box-shadow:0 4px 14px rgba(36,59,83,.05); }}
[data-testid="stAlert"] {{ border-radius:10px; background:#F0FDFA !important; border:1px solid #99F6E4 !important; color:#334155 !important; }}
[data-testid="stAlert"] p, [data-testid="stAlert"] strong {{ color:var(--slate) !important; }}
[data-testid="stAlert stAlertWarning"] {{ background:#FFF7ED !important; border-color:#FED7AA !important; }}
</style>""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    return pd.read_csv(DATA, parse_dates=["dispatch_datetime"])

@st.cache_resource
def load_model():
    return joblib.load(MODEL)

@st.cache_data
def load_json(path: Path):
    return json.loads(path.read_text())

def kpi(label, value, caption=""):
    st.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-caption">{caption}</div></div>', unsafe_allow_html=True)

def synthetic_notice():
    st.markdown('<div class="notice"><strong>Academic-use disclosure:</strong> This is a synthetic logistics dataset generated for CDS4003. It contains no real customer or company records and is not evidence of real UAE traffic performance.</div>', unsafe_allow_html=True)

def styled_chart(fig, title):
    fig.update_layout(title={"text": title, "font": {"color": NAVY, "size": 18}}, font={"color": SLATE}, paper_bgcolor="white", plot_bgcolor="white", margin={"l": 20, "r": 20, "t": 55, "b": 20}, legend={"font": {"color": SLATE}})
    fig.update_xaxes(showgrid=False, color=SLATE)
    fig.update_yaxes(gridcolor="#E2EAF0", color=SLATE)
    return fig

st.sidebar.markdown('<div class="brand"><svg class="brand-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 7.5h11v9H3z"/><path d="M14 10h3.2l3.1 3v3.5H14z"/><path d="M6.5 19a1.5 1.5 0 1 0 0-3 1.5 1.5 0 0 0 0 3ZM17.5 19a1.5 1.5 0 1 0 0-3 1.5 1.5 0 0 0 0 3Z"/><path d="M14 13h6"/></svg><span class="brand-name">Smart Logistics</span></div>', unsafe_allow_html=True)
st.sidebar.caption("CDS4003 · Supervised regression")
page = st.sidebar.radio("Navigate", PAGES)

if page == "Home":
    st.markdown('<div class="hero"><h1>Smart Logistics Intelligence</h1><p>Data-driven delivery time prediction for faster, more reliable last-mile operations.</p></div>', unsafe_allow_html=True)
    synthetic_notice()
    st.subheader("From dispatch context to operational decision")
    c1, c2, c3 = st.columns(3)
    c1.info("**Understand**\n\nExplore 250,000 dispatch records and documented data-quality evidence.")
    c2.info("**Predict**\n\nEstimate delivery duration and arrival time from dispatch inputs.")
    c3.info("**Act**\n\nUse traffic, route and workload insights to support planning decisions.")
    st.subheader("Project scope")
    st.write("This application operationalises a chronological, leakage-safe regression workflow. Predictions are for planning and scenario analysis; monitor them against realised delivery times before operational use.")

elif page == "Logistics Business Dashboard":
    df = load_data(); st.title("Logistics Business Dashboard"); st.caption(f"Interactive summary of the cleaned {len(df):,}-row modelling dataset."); synthetic_notice()
    a, b = st.columns(2); all_emirates = sorted(df.emirate.dropna().unique()); all_services = sorted(df.service_type.dropna().unique())
    emirates = a.multiselect("Emirate", all_emirates, default=all_emirates); services = b.multiselect("Service type", all_services, default=all_services)
    view = df[df.emirate.isin(emirates) & df.service_type.isin(services)]
    if view.empty: st.warning("Select at least one emirate and service type to display the dashboard.")
    else:
        c1,c2,c3,c4 = st.columns(4)
        with c1: kpi("Deliveries", f"{len(view):,}", "filtered records")
        with c2: kpi("Average delivery", f"{view.delivery_time_minutes.mean():.1f} min")
        with c3: kpi("Median delivery", f"{view.delivery_time_minutes.median():.1f} min")
        with c4: kpi("90th percentile", f"{view.delivery_time_minutes.quantile(.9):.1f} min")
        left,right = st.columns(2)
        bar = px.bar(view.groupby("emirate",as_index=False).delivery_time_minutes.mean().sort_values("delivery_time_minutes"), x="emirate", y="delivery_time_minutes", color_discrete_sequence=[BLUE])
        monthly = view.assign(month=view.dispatch_datetime.dt.to_period("M").astype(str)).groupby("month",as_index=False).delivery_time_minutes.mean()
        line = px.line(monthly, x="month", y="delivery_time_minutes", color_discrete_sequence=[NAVY], markers=True)
        left.plotly_chart(styled_chart(bar,"Average duration by emirate"), width="stretch"); right.plotly_chart(styled_chart(line,"Monthly average delivery duration"), width="stretch")

elif page == "Data Quality":
    st.title("Data Quality"); st.caption("Evidence that the intentionally dirty input was assessed and improved."); synthetic_notice()
    audit = load_json(TABLES / "cleaning_audit.json"); c1,c2,c3,c4 = st.columns(4)
    with c1: kpi("Raw rows",f"{audit['raw_rows']:,}")
    with c2: kpi("Duplicates removed",f"{audit['exact_duplicates_removed']:,}")
    with c3: kpi("Invalid/future dates",f"{audit['invalid_or_future_dates']:,}")
    with c4: kpi("Clean rows",f"{audit['clean_rows']:,}")
    st.subheader("Cleaning decisions")
    st.write("Numeric text was parsed; categorical labels were standardised; invalid dates and impossible target values were removed; genuine positive long deliveries were retained; numeric gaps were median-imputed; categorical gaps became Unknown; and exact duplicates were removed. The final modelling data has zero missing cells.")
    st.dataframe(pd.read_csv(TABLES / "data_profile.csv"), width="stretch", hide_index=True)

elif page == "Exploratory Data Analysis":
    st.title("Exploratory Data Analysis"); st.caption("Charts are generated from the executed cleaning and modelling pipeline."); synthetic_notice()
    tabs = st.tabs(["Target distribution","Traffic","Distance","Correlations","Feature importance"])
    images = ["target_distribution.png","traffic_boxplot.png","distance_scatter.png","correlations.png","feature_importance.png"]
    captions = ["Delivery duration is the supervised regression target.","Traffic conditions are associated with different delivery-time distributions.","Route distance is a direct operational driver of duration.","Top numeric relationships with the target after cleaning.","The selected model's top transformed features."]
    for tab,image,caption in zip(tabs,images,captions):
        with tab: st.image(FIGURES / image, width="stretch"); st.caption(caption)
    st.subheader("Engineered features"); st.write("The pipeline adds calendar fields, weekend status, and sine/cosine encodings for dispatch hour so time-of-day is represented cyclically without leaking the target.")

elif page == "Model Performance":
    st.title("Model Performance"); st.caption("Validation-based model selection with a reserved chronological test set."); synthetic_notice()
    results = pd.read_csv(TABLES / "model_evaluation.csv"); validation = pd.read_csv(TABLES / "model_validation.csv"); metadata = load_json(METADATA); best = metadata["model_name"]; best_row = results.loc[results.Model.eq(best)].iloc[0]; best_validation = validation.loc[validation.Model.eq(best)].iloc[0]
    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi("Selected model",best,"lowest validation RMSE")
    with c2: kpi("Test MAE",f"{best_row.MAE:.2f} min","final 20% test")
    with c3: kpi("Test RMSE",f"{best_row.RMSE:.2f} min","final 20% test")
    with c4: kpi("Test R²",f"{best_row.R2:.4f}","final 20% test")
    tabs = st.tabs(["Model Comparison", "Error Diagnostics", "Hyperparameter Tuning and Features", "Model Improvement Investigation"])
    with tabs[0]:
        st.subheader("Chronological evaluation design")
        st.write("The cleaned data is ordered by dispatch time: the first 64% is used for training, the next 16% for validation-based model selection, and the final 20% is held out for final evaluation. The test set is not used for selection or tuning.")
        st.subheader("Validation results used for selection")
        st.dataframe(validation.style.format({"MAE":"{:.2f}","MSE":"{:.2f}","RMSE":"{:.2f}","R2":"{:.4f}"}), width="stretch", hide_index=True)
        validation_fig = px.bar(validation.sort_values("RMSE"), x="Model", y="RMSE", color_discrete_sequence=[BLUE])
        st.plotly_chart(styled_chart(validation_fig,"Validation RMSE — lower is better"), width="stretch")
        st.subheader("Final test results after validation selection")
        st.dataframe(results.style.format({"MAE":"{:.2f}","MSE":"{:.2f}","RMSE":"{:.2f}","R2":"{:.4f}"}), width="stretch", hide_index=True)
        test_fig = px.bar(results.sort_values("RMSE"), x="Model", y="RMSE", color_discrete_sequence=[NAVY])
        st.plotly_chart(styled_chart(test_fig,"Final chronological test RMSE — descriptive comparison"), width="stretch")
    with tabs[1]:
        st.subheader("Actual versus predicted and residual diagnostics")
        a,b = st.columns(2)
        a.image(FIGURES / "actual_vs_predicted.png", width="stretch", caption="Final test set: actual versus predicted delivery duration")
        b.image(FIGURES / "residual_distribution.png", width="stretch", caption="Final test residual distribution")
        st.image(FIGURES / "residuals_vs_predicted.png", width="stretch", caption="Final test residuals versus predictions")
        test_predictions = pd.read_csv(TABLES / "test_predictions.csv"); abs_error = test_predictions["absolute_error"]
        st.info(f"MAE averages absolute error, while RMSE squares errors before averaging and therefore emphasizes the right tail. In this test set, median absolute error is {abs_error.median():.2f} minutes; {int((abs_error > 30).sum()):,} errors exceed 30 minutes and {int((abs_error > 90).sum()):,} exceed 90 minutes. These tail errors explain why RMSE ({best_row.RMSE:.2f}) is above MAE ({best_row.MAE:.2f}).")
        st.subheader("Subgroup error analysis")
        st.dataframe(pd.read_csv(TABLES / "subgroup_error_analysis.csv").style.format({"MAE":"{:.2f}","MSE":"{:.2f}","RMSE":"{:.2f}","R2":"{:.4f}"}), width="stretch", hide_index=True)
    with tabs[2]:
        st.subheader("GridSearchCV and alternative model investigation")
        st.caption("All searches used training data only with chronological TimeSeriesSplit; validation RMSE selected the final model.")
        st.dataframe(pd.read_csv(TABLES / "hyperparameter_tuning.csv").style.format({"Best CV RMSE":"{:.2f}"}), width="stretch", hide_index=True)
        st.subheader("Permutation feature importance")
        importance = pd.read_csv(TABLES / "permutation_feature_importance.csv").head(20)
        imp_fig = px.bar(importance.sort_values("Importance (MAE increase)"), x="Importance (MAE increase)", y="Feature", orientation="h", color_discrete_sequence=[BLUE])
        left,right = st.columns([2,1]); left.plotly_chart(styled_chart(imp_fig,"Business-friendly permutation importance — test sample"), width="stretch"); right.dataframe(importance, width="stretch", hide_index=True)
    with tabs[3]:
        st.subheader("Promised delivery feature and business baseline")
        st.write("The promised duration is available before dispatch, so it is tested as both a model feature and a simple business baseline. The baseline predicts the promised duration directly; it is not treated as a trained model.")
        st.dataframe(pd.read_csv(TABLES / "promised_delivery_comparison.csv").style.format({"MAE":"{:.2f}","MSE":"{:.2f}","RMSE":"{:.2f}","R2":"{:.4f}"}), width="stretch", hide_index=True)
        st.subheader("Feature-engineering ablation")
        st.write("The ablation compares raw operational inputs before feature engineering with the same models after adding calendar, weekend and cyclical dispatch-hour features. Results are validation-only.")
        st.dataframe(pd.read_csv(TABLES / "feature_engineering_ablation.csv").style.format({"MAE":"{:.2f}","MSE":"{:.2f}","RMSE":"{:.2f}","R2":"{:.4f}"}), width="stretch", hide_index=True)
        st.subheader("Target outlier investigation")
        audit = load_json(TABLES / "cleaning_audit.json")
        st.write(f"The raw target contained {audit['target_missing_or_unparseable']:,} missing/unparseable values, {audit['target_nonpositive_removed']:,} non-positive values and {audit['target_impossible_over_720_removed']:,} values above 720 minutes, treated as injected impossible extremes. Positive deliveries from 180 to 720 minutes were retained as genuine long-delivery candidates; the cleaned target maximum is {audit['target_max']:.1f} minutes.")

elif page == "Delivery Time Prediction":
    st.title("Delivery Time Prediction"); st.caption("Validated inputs are passed to the actual saved Tuned Random Forest pipeline."); synthetic_notice()
    df = load_data(); model = load_model(); min_date,max_date = date(2024,1,1),date(2026,9,30)
    st.info("Use a dispatch date between 1 Jan 2024 and 30 Sep 2026, the supported period represented in the training data.")
    with st.form("prediction_form"):
        c1,c2,c3 = st.columns(3); dispatch_date=c1.date_input("Dispatch date",value=max_date,min_value=min_date,max_value=max_date); dispatch_time=c2.time_input("Dispatch time",value=time(12,0)); emirate=c3.selectbox("Emirate",sorted(df.emirate.unique()))
        delivery_zone=c1.selectbox("Delivery zone",sorted(df.delivery_zone.unique())); distance=c2.number_input("Distance (km)",min_value=.1,max_value=100.,value=10.,step=.1); traffic=c3.selectbox("Traffic level",["Light","Moderate","Heavy"])
        weather=c1.selectbox("Weather",sorted(df.weather_condition.unique())); vehicle=c2.selectbox("Vehicle type",sorted(df.vehicle_type.unique())); service=c3.selectbox("Service type",sorted(df.service_type.unique()))
        package=c1.selectbox("Package category",sorted(df.package_category.unique())); weight=c2.number_input("Package weight (kg)",min_value=.01,max_value=40.,value=2.,step=.1); stops=c3.number_input("Planned stops before delivery",min_value=0,max_value=8,value=1)
        workload=c1.number_input("Driver workload",min_value=1,max_value=18,value=8); experience=c2.number_input("Driver experience (months)",min_value=1,max_value=180,value=24); prior=c3.number_input("Driver prior average (minutes)",min_value=15.,max_value=80.,value=38.)
        road=c1.selectbox("Road type",sorted(df.road_type.unique())); address=c2.selectbox("Address quality",sorted(df.address_quality.unique())); access=c3.selectbox("Building access",sorted(df.building_access.unique())); payment=c1.selectbox("Payment method",sorted(df.payment_method.unique())); promised=c2.number_input("Promised delivery (minutes)",min_value=15,max_value=240,value=60)
        submitted=st.form_submit_button("Estimate delivery time",type="primary",width="stretch")
    if submitted:
        dt=pd.Timestamp(datetime.combine(dispatch_date,dispatch_time)); hub=df.loc[df.emirate.eq(emirate),"hub_code"].mode().iat[0]; day_of_week=dt.day_of_week
        row={"dispatch_hour":dt.hour,"dispatch_minute":dt.minute,"distance_km":distance,"package_weight_kg":weight,"planned_stops_before_delivery":stops,"driver_workload":workload,"driver_experience_months":experience,"driver_prior_avg_delivery_minutes":prior,"promised_delivery_minutes":promised,"dispatch_year":dt.year,"dispatch_month":dt.month,"dispatch_dayofweek":day_of_week,"dispatch_is_weekend":int(day_of_week>=5),"dispatch_hour_sin":math.sin(2*math.pi*dt.hour/24),"dispatch_hour_cos":math.cos(2*math.pi*dt.hour/24),"emirate":emirate,"delivery_zone":delivery_zone,"hub_code":hub,"traffic_level":traffic,"weather_condition":weather,"vehicle_type":vehicle,"service_type":service,"package_category":package,"package_size":"Large" if weight>6 else ("Medium" if weight>1.5 else "Small"),"payment_method":payment,"road_type":road,"address_quality":address,"building_access":access}
        prediction=max(0.,float(model.predict(pd.DataFrame([row]))[0])); arrival=dt+timedelta(minutes=prediction); c1,c2=st.columns(2)
        with c1: kpi("Estimated duration",f"{prediction:.1f} minutes","actual saved model")
        with c2: kpi("Estimated arrival",arrival.strftime("%d %b %Y, %H:%M"),"planning estimate")
        st.success("Prediction generated successfully from the validated scenario inputs.")

elif page == "About Project":
    st.title("About Project"); st.caption("Technical scope, limitations and rubric readiness."); synthetic_notice()
    st.markdown("**Smart Logistics Intelligence and Delivery Time Prediction**\n\nCDS4003 Data Science for Business Application. This project demonstrates the seven-stage workflow from business framing through deployment.")
    st.subheader("Public project links")
    st.markdown("- **Live Streamlit application:** [smart-logistics-intelligence.streamlit.app](https://smart-logistics-intelligence.streamlit.app/)\n- **GitHub repository:** [github.com/shahadkz3/smart-logistics-intelligence](https://github.com/shahadkz3/smart-logistics-intelligence)")
    st.subheader("Rubric readiness checklist")
    checklist=pd.DataFrame({"Requirement":["Business problem and measurable objectives","250,000 rows / 25 columns and target variable","Missing values, duplicates, inconsistent formats and invalid values","EDA, visualisations and feature engineering","Baseline plus Linear Regression, Decision Tree, Random Forest and Extra Trees","64/16/20 chronological split with validation-based selection","GridSearchCV, four metrics and final reserved test","Promised-duration baseline, ablation and residual/subgroup diagnostics","Interactive seven-page Streamlit app","README, data dictionary, generation script and AI disclosure"],"Evidence":["README.md and notebook 01","Data profile and raw dataset","Data Quality page and cleaning_audit.json","EDA page and outputs/figures","Model Performance page and model_validation.csv","model_metadata.json and model_validation.csv","model_evaluation.csv and Model Comparison tab","Model Improvement Investigation and Error Diagnostics tabs","Sidebar navigation and prediction form","Repository docs and README"]})
    st.dataframe(checklist,width="stretch",hide_index=True)
    st.subheader("Model governance"); st.write("The data is synthetic and intentionally dirty, generated for this assessment. Results should not be interpreted as real UAE logistics performance. Before operational use, monitor drift, compare predictions with actual durations, assess subgroup performance, and review the synthetic-data approval requirement with the course instructor.")
    st.subheader("AI coding assistance"); st.write("AI coding assistance supported code scaffolding, debugging suggestions and documentation structure. The code was reviewed and executed by the student. Under the CDS4003 policy, the individual written assessment must be written independently in the student's own words.")
