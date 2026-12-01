import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

def separation_summary(frame):
    return frame.groupby("regime")["Modal_Price"].agg(
        observations="count",median_price="median",mean_price="mean",
        q25=lambda x:x.quantile(.25),q75=lambda x:x.quantile(.75)).reset_index()

def yearly_stability(frame):
    """Describe year-wise regime prevalence and realised-price characteristics.

    This is a descriptive stability diagnostic, not a formal test of temporal
    cluster invariance. Shares are calculated within each calendar year.
    """
    x=frame.copy()
    x["Year"]=x["Price Date"].dt.year
    counts=x.groupby(["Year","regime"]).size().rename("observations").reset_index()
    totals=x.groupby("Year").size().rename("year_total").reset_index()
    out=(x.groupby(["Year","regime"]).agg(
        median_price=("Modal_Price","median"),mean_price=("Modal_Price","mean"),
        price_q25=("Modal_Price",lambda s:s.quantile(.25)),
        price_q75=("Modal_Price",lambda s:s.quantile(.75))).reset_index()
        .merge(counts,on=["Year","regime"]).merge(totals,on="Year"))
    out["regime_share_pct"]=out["observations"] / out["year_total"] * 100
    out=out.sort_values(["regime","Year"])
    out["median_price_change_pct_vs_prior_year"]=(
        out.groupby("regime")["median_price"].pct_change()*100)
    return out.sort_values(["Year","regime"]).reset_index(drop=True)

def cluster_balance(frame):
    counts=frame["regime"].value_counts().rename_axis("regime").rename("observations").reset_index()
    counts["share_pct"]=counts["observations"] / max(1,len(frame))*100
    return counts

def monthly_baseline(frame):
    # A leakage-safe baseline: compare each observation with the previous
    # completed calendar month's average for the same mandi/variety/grade series.
    x=frame.copy()
    x["Month"]=x["Price Date"].dt.to_period("M")
    monthly=(x.groupby(["STATE","District Name","Market Name","Variety","Grade","Month"])
        ["Modal_Price"].mean().rename("Monthly_Average").reset_index())
    monthly=monthly.sort_values(["STATE","District Name","Market Name","Variety","Grade","Month"])
    monthly["Previous_Month_Average"]=monthly.groupby(
        ["STATE","District Name","Market Name","Variety","Grade"]
    )["Monthly_Average"].shift(1)
    x=x.merge(monthly[["STATE","District Name","Market Name","Variety","Grade","Month","Previous_Month_Average"]],
        on=["STATE","District Name","Market Name","Variety","Grade","Month"],how="left")
    x["Baseline_Band"]=np.where(x["Previous_Month_Average"].isna(),"No prior-month baseline",
        np.where(x["Modal_Price"]>=x["Previous_Month_Average"],
                 "At/above previous-month average","Below previous-month average"))
    return x

def evaluate_silhouette(model,scaler,X,random_state=42):
    n=min(12000,len(X))
    sample=X.sample(n,random_state=random_state) if len(X)>n else X
    transformed=scaler.transform(sample)
    labels=model.predict(transformed)
    if len(np.unique(labels))<2: return float("nan")
    return float(silhouette_score(transformed,labels))
