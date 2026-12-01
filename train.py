
import os, sys, json, joblib, warnings
from pathlib import Path
import pandas as pd, numpy as np
from src.data_preprocessing import load_and_select, prepare_daily_series, KEYS
from src.feature_engineering import add_features, FEATURES
from src.regime_discovery import choose_and_fit, label_regimes
from src.evaluation import separation_summary, yearly_stability, monthly_baseline, evaluate_silhouette, cluster_balance
from src.algorithm_comparison import compare_algorithms
from src.selling_analysis import historical_waiting_outcomes

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"data/raw/Agriculture_price_dataset.csv"
PROC=ROOT/"data/processed"; MODELS=ROOT/"models"; REPORTS=ROOT/"outputs/reports"; FIGS=ROOT/"outputs/figures"
for p in [PROC,MODELS,REPORTS,FIGS]: p.mkdir(parents=True,exist_ok=True)

selected, state_summary, audit=load_and_select(RAW)
daily, clean_audit=prepare_daily_series(selected)
featured=add_features(daily)
model_data=featured.dropna(subset=FEATURES).copy()
if len(model_data)<100: raise RuntimeError("Insufficient feature-complete records for clustering.")
# Chronological holdout: reserve latest 20% of unique reporting dates.
dates=np.sort(model_data["Price Date"].dropna().unique())
cutoff=dates[max(1,int(len(dates)*0.8))-1]
train=model_data[model_data["Price Date"]<=cutoff].copy()
test=model_data[model_data["Price Date"]>cutoff].copy()
if len(train)<100: raise RuntimeError("Insufficient chronological training records.")
X_train=train[FEATURES]
# Compare K-Means, DBSCAN and Agglomerative on one shared training-period sample.
algorithm_comparison = compare_algorithms(X_train, REPORTS)
# Clip extreme feature values using training-period quantiles only; preserve source prices.
clip_bounds={c:[float(X_train[c].quantile(0.005)),float(X_train[c].quantile(0.995))] for c in FEATURES}
for c,(lo,hi) in clip_bounds.items():
    model_data[c]=model_data[c].clip(lo,hi)
train=model_data[model_data["Price Date"]<=cutoff].copy()
test=model_data[model_data["Price Date"]>cutoff].copy()
scaler,model,k_results,best_k=choose_and_fit(train[FEATURES])
# Assign all observations for historical regime analysis; model itself trained only on earlier period.
labelled,mapping=label_regimes(model,scaler,model_data[FEATURES],model_data[KEYS+["Price Date","Modal_Price"]])
labelled["Year"]=labelled["Price Date"].dt.year
test_labelled=labelled[labelled["Price Date"]>cutoff].copy()
silhouette=evaluate_silhouette(model,scaler,test[FEATURES]) if len(test)>10 else float("nan")
sep=separation_summary(labelled)
yearly=yearly_stability(labelled)
balance=cluster_balance(labelled)
baseline=monthly_baseline(labelled)
# Baseline comparison: monthly bands and discovered regimes, with price separation summaries.
base_summary=baseline.groupby("Baseline_Band")["Modal_Price"].agg(
    observations="count",median_price="median",mean_price="mean").reset_index()
# historical waiting outcomes on chronologically held-out period for less optimistic reporting
outcomes=historical_waiting_outcomes(test_labelled)
outcome_summary=(outcomes.groupby(["regime","horizon_days"]).agg(
    matched_observations=("gross_change_pct","size"),
    median_gross_change_pct=("gross_change_pct","median"),
    favourable_frequency_pct=("gross_change_pct",lambda x:(x>0).mean()*100),
    unfavourable_frequency_pct=("gross_change_pct",lambda x:(x<0).mean()*100),
    median_observation_gap_days=("future_observation_gap_days","median")).reset_index()
    if len(outcomes) else pd.DataFrame())
# Mandi coverage and reporting summaries
mandi_summary=(daily.groupby(KEYS).agg(
    observations=("Modal_Price","size"),unique_reporting_dates=("Price Date","nunique"),
    first_date=("Price Date","min"),last_date=("Price Date","max"),
    median_price=("Modal_Price","median")).reset_index())
mandi_summary["coverage_days"]=(mandi_summary["last_date"]-mandi_summary["first_date"]).dt.days
# transparent eligibility marker: at least 40 observations and 90 calendar-day span
mandi_summary["coverage_eligible"]=(mandi_summary["observations"]>=40)&(mandi_summary["coverage_days"]>=90)
# save outputs
selected.to_csv(PROC/"potato_selected_three_states_audit.csv",index=False)
daily.to_csv(PROC/"potato_daily_series.csv",index=False)
model_data.to_csv(PROC/"potato_featured.csv",index=False)
labelled.to_csv(PROC/"potato_regime_labelled.csv",index=False)
mandi_summary.to_csv(PROC/"mandi_coverage_summary.csv",index=False)
sep.to_csv(REPORTS/"regime_price_separation.csv",index=False)
yearly.to_csv(REPORTS/"yearly_regime_stability.csv",index=False)
balance.to_csv(REPORTS/"cluster_balance.csv",index=False)
baseline.to_csv(REPORTS/"monthly_average_baseline.csv",index=False)
base_summary.to_csv(REPORTS/"monthly_average_baseline_summary.csv",index=False)
outcomes.to_csv(REPORTS/"historical_waiting_outcomes.csv",index=False)
outcome_summary.to_csv(REPORTS/"waiting_outcome_summary.csv",index=False)
state_summary.to_csv(REPORTS/"potato_state_summary.csv")
with open(REPORTS/"data_audit.json","w") as f: json.dump({"selection":audit,"cleaning":clean_audit},f,indent=2,default=str)
with open(REPORTS/"cluster_selection.json","w") as f: json.dump({"candidates":k_results,"selected_k":best_k,"chronological_cutoff":str(cutoff),"test_silhouette":silhouette,"cluster_name_mapping":{str(k):v for k,v in mapping.items()},"cluster_balance":balance.to_dict(orient="records"),"feature_clip_bounds":clip_bounds},f,indent=2)
metadata={"commodity":"Potato","selected_states":audit["selected_states"],"features":FEATURES,"feature_clip_bounds":clip_bounds,
          "cluster_mapping":{str(k):v for k,v in mapping.items()},"selected_k":best_k,
          "training_cutoff":str(cutoff),"latest_data_date":str(daily["Price Date"].max()),
          "min_mandi_observations":40,"min_mandi_coverage_days":90,
          "algorithm_comparison":algorithm_comparison,
          "note":"Historical observational analysis only; not a price forecast or guaranteed sell/hold recommendation."}
joblib.dump(model,MODELS/"regime_model.pkl")
joblib.dump(scaler,MODELS/"scaler.pkl")
with open(MODELS/"model_metadata.json","w") as f: json.dump(metadata,f,indent=2)
# Evaluation plots
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.figure(figsize=(9,5))
plt.bar(sep["regime"],sep["median_price"])
plt.xticks(rotation=20,ha="right"); plt.ylabel("Median modal price (dataset units)")
plt.title("Median realised price by discovered regime"); plt.tight_layout()
plt.savefig(FIGS/"regime_price_separation.png",dpi=160); plt.close()
plt.figure(figsize=(9,5))
for name,g in yearly.groupby("regime"):
    plt.plot(g["Year"],g["median_price"],marker="o",label=name)
plt.ylabel("Median modal price"); plt.title("Regime price characteristics across years")
plt.legend(fontsize=7); plt.tight_layout(); plt.savefig(FIGS/"yearly_stability.png",dpi=160); plt.close()
# K-Means elbow diagnostic; not applicable to DBSCAN/Agglomerative.
elbow_curve=pd.read_csv(REPORTS/"kmeans_elbow_curve.csv")
plt.figure(figsize=(8,5)); plt.plot(elbow_curve["k"],elbow_curve["inertia"],marker="o")
plt.xlabel("Number of clusters (k)"); plt.ylabel("Inertia")
plt.title("K-Means elbow diagnostic (interpret cautiously)")
plt.tight_layout(); plt.savefig(FIGS/"kmeans_elbow.png",dpi=160); plt.close()
print("TRAINING COMPLETE")
print("selected states",audit["selected_states"])
print("selected raw rows",audit["selected_rows"],"daily rows",len(daily),"feature rows",len(model_data))
print("train",len(train),"test",len(test),"cutoff",cutoff)
print("k results",k_results,"best",best_k,"test silhouette",silhouette)
print("algorithm comparison", json.dumps(algorithm_comparison, indent=2))
print("regime separation\n",sep.to_string(index=False))
print("cluster balance\n",balance.to_string(index=False))
print("year-wise stability diagnostics\n",yearly.to_string(index=False))
print("mandis",len(mandi_summary),"eligible",int(mandi_summary["coverage_eligible"].sum()))
print("outcomes",len(outcomes))
print("output root",ROOT)
