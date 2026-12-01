from pathlib import Path
import json
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
FEATURE_PATH = ROOT / "data" / "processed" / "potato_featured.csv"
LABEL_PATH = ROOT / "data" / "processed" / "potato_regime_labelled.csv"
OUTCOME_PATH = ROOT / "outputs" / "reports" / "historical_waiting_outcomes.csv"
MODEL_PATH = ROOT / "models" / "regime_model.pkl"
SCALER_PATH = ROOT / "models" / "scaler.pkl"
META_PATH = ROOT / "models" / "model_metadata.json"
EVAL_PATH = ROOT / "outputs" / "reports" / "cluster_selection.json"
SEPARATION_PATH = ROOT / "outputs" / "reports" / "regime_price_separation.csv"
YEARLY_PATH = ROOT / "outputs" / "reports" / "yearly_regime_stability.csv"
BALANCE_PATH = ROOT / "outputs" / "reports" / "cluster_balance.csv"
BASELINE_SUMMARY_PATH = ROOT / "outputs" / "reports" / "monthly_average_baseline_summary.csv"
ALGORITHM_COMPARISON_PATH = ROOT / "outputs" / "reports" / "algorithm_comparison.json"
ALGORITHM_METRICS_PATH = ROOT / "outputs" / "reports" / "algorithm_metrics.csv"
ELBOW_PATH = ROOT / "outputs" / "reports" / "kmeans_elbow_curve.csv"

FEATURES = [
    "price_vs_7obs", "price_vs_30obs", "return_1obs", "momentum_7obs",
    "volatility_7obs", "volatility_30obs", "intraday_spread"
]

class MandiLensService:
    def __init__(self):
        required = [FEATURE_PATH, LABEL_PATH, MODEL_PATH, SCALER_PATH, META_PATH]
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError("Missing project artifacts: " + ", ".join(missing))
        self.featured = pd.read_csv(FEATURE_PATH, parse_dates=["Price Date"])
        self.labelled = pd.read_csv(LABEL_PATH, parse_dates=["Price Date"])
        self.outcomes = pd.read_csv(OUTCOME_PATH, parse_dates=["Price Date", "Target_Date", "Future_Date"]) if OUTCOME_PATH.exists() else pd.DataFrame()
        self.model = joblib.load(MODEL_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        self.metadata = json.loads(META_PATH.read_text(encoding="utf-8"))
        self.evaluation = json.loads(EVAL_PATH.read_text(encoding="utf-8")) if EVAL_PATH.exists() else {}
        self.separation = pd.read_csv(SEPARATION_PATH) if SEPARATION_PATH.exists() else pd.DataFrame()
        self.yearly = pd.read_csv(YEARLY_PATH) if YEARLY_PATH.exists() else pd.DataFrame()
        self.balance = pd.read_csv(BALANCE_PATH) if BALANCE_PATH.exists() else pd.DataFrame()
        self.baseline_summary = pd.read_csv(BASELINE_SUMMARY_PATH) if BASELINE_SUMMARY_PATH.exists() else pd.DataFrame()
        self.algorithm_comparison = json.loads(ALGORITHM_COMPARISON_PATH.read_text(encoding="utf-8")) if ALGORITHM_COMPARISON_PATH.exists() else {}
        self.algorithm_metrics = pd.read_csv(ALGORITHM_METRICS_PATH) if ALGORITHM_METRICS_PATH.exists() else pd.DataFrame()
        self.elbow_curve = pd.read_csv(ELBOW_PATH) if ELBOW_PATH.exists() else pd.DataFrame()

    @staticmethod
    def _clean(value):
        return str(value).strip()

    def options(self):
        states = sorted(self.featured["STATE"].dropna().unique().tolist())
        return {"states": states}

    def districts(self, state):
        d = self.featured[self.featured["STATE"] == state]
        return sorted(d["District Name"].dropna().unique().tolist())

    def markets(self, state, district):
        d = self.featured[(self.featured["STATE"] == state) & (self.featured["District Name"] == district)]
        return sorted(d["Market Name"].dropna().unique().tolist())

    def varieties(self, state, district, market):
        d = self.featured[(self.featured["STATE"] == state) & (self.featured["District Name"] == district) & (self.featured["Market Name"] == market)]
        return sorted(d["Variety"].dropna().unique().tolist())

    def grades(self, state, district, market, variety):
        d = self.featured[(self.featured["STATE"] == state) & (self.featured["District Name"] == district) & (self.featured["Market Name"] == market) & (self.featured["Variety"] == variety)]
        return sorted(d["Grade"].dropna().unique().tolist())

    def _filter(self, df, state, district, market, variety, grade):
        mask = (
            (df["STATE"] == state) &
            (df["District Name"] == district) &
            (df["Market Name"] == market) &
            (df["Variety"] == variety) &
            (df["Grade"] == grade)
        )
        return df.loc[mask].sort_values("Price Date").copy()

    def market_data(self, state, district, market, variety, grade):
        series = self._filter(self.featured, state, district, market, variety, grade)
        history = self._filter(self.labelled, state, district, market, variety, grade)
        if series.empty:
            return None
        latest = series.iloc[-1]
        x = latest[FEATURES].astype(float).to_frame().T
        for col, bounds in self.metadata.get("feature_clip_bounds", {}).items():
            x[col] = x[col].clip(float(bounds[0]), float(bounds[1]))
        cluster = int(self.model.predict(self.scaler.transform(x[FEATURES]))[0])
        regime = self.metadata.get("cluster_mapping", {}).get(str(cluster), f"Cluster {cluster}")
        date = pd.Timestamp(latest["Price Date"])
        age = (pd.Timestamp.now().normalize() - date.normalize()).days
        h = history.tail(180)
        return {
            "market": market, "district": district, "state": state, "variety": variety, "grade": grade,
            "latest_price": float(latest["Modal_Price"]),
            "latest_min": float(latest["Min_Price"]) if pd.notna(latest["Min_Price"]) else None,
            "latest_max": float(latest["Max_Price"]) if pd.notna(latest["Max_Price"]) else None,
            "latest_date": date.strftime("%Y-%m-%d"), "data_age_days": int(age),
            "regime": regime, "cluster": cluster,
            "price_dates": [d.strftime("%Y-%m-%d") for d in series.tail(90)["Price Date"]],
            "price_values": [round(float(v), 2) for v in series.tail(90)["Modal_Price"]],
            "history_dates": [d.strftime("%Y-%m-%d") for d in h["Price Date"]],
            "history_prices": [round(float(v), 2) for v in h["Modal_Price"]],
            "history_regimes": h["regime"].tolist(),
            "history_count": int(len(history))
        }

    def selling_outcomes(self, state, district, market, variety, grade, regime=None, horizon=None):
        if self.outcomes.empty:
            return {"summary": [], "rows": []}
        d = self._filter(self.outcomes, state, district, market, variety, grade)
        if regime:
            d = d[d["regime"] == regime]
        if horizon:
            d = d[d["horizon_days"] == int(horizon)]
        if d.empty:
            return {"summary": [], "rows": []}
        summary = []
        for h, g in d.groupby("horizon_days"):
            summary.append({
                "horizon_days": int(h), "cases": int(len(g)),
                "median_change_pct": round(float(g["gross_change_pct"].median()), 2),
                "higher_price_pct": round(float((g["gross_change_pct"] > 0).mean() * 100), 1),
                "lower_price_pct": round(float((g["gross_change_pct"] < 0).mean() * 100), 1)
            })
        rows = []
        for _, r in d.head(250).iterrows():
            rows.append({
                "sale_date": r["Price Date"].strftime("%Y-%m-%d"),
                "sale_price": round(float(r["Modal_Price"]), 2),
                "future_date": r["Future_Date"].strftime("%Y-%m-%d"),
                "future_price": round(float(r["Future_Price"]), 2),
                "change_pct": round(float(r["gross_change_pct"]), 2),
                "outcome": str(r["outcome"]),
                "horizon_days": int(r["horizon_days"])
            })
        return {"summary": summary, "rows": rows}

    def overview(self):
        latest = self.featured["Price Date"].max()
        return {
            "observations": int(len(self.featured)),
            "mandi_series": int(len(pd.read_csv(ROOT / "data/processed/mandi_coverage_summary.csv"))),
            "coverage_eligible": int(pd.read_csv(ROOT / "data/processed/mandi_coverage_summary.csv")["coverage_eligible"].sum()),
            "latest_date": latest.strftime("%Y-%m-%d"),
            "first_date": self.featured["Price Date"].min().strftime("%Y-%m-%d"),
            "states": self.metadata.get("selected_states", []),
            "selected_k": self.metadata.get("selected_k"),
            "training_cutoff": str(self.metadata.get("training_cutoff", ""))[:10],
            "silhouette": self.evaluation.get("test_silhouette"),
            "regime_counts": self.labelled["regime"].value_counts().to_dict(),
            "separation": self.separation.to_dict(orient="records"),
            "yearly": self.yearly.replace({float("nan"): None}).to_dict(orient="records"),
            "balance": self.balance.to_dict(orient="records"),
            "baseline_summary": self.baseline_summary.to_dict(orient="records"),
            "candidates": self.evaluation.get("candidates", []),
            "algorithm_comparison": self.algorithm_comparison,
            "algorithm_metrics": self.algorithm_metrics.replace({float("nan"): None}).to_dict(orient="records"),
            "elbow_curve": self.elbow_curve.to_dict(orient="records")
        }
