import pandas as pd
import numpy as np

RAW_COLUMNS = ["STATE","District Name","Market Name","Commodity","Variety","Grade",
               "Min_Price","Max_Price","Modal_Price","Price Date"]
CATEGORICAL = ["STATE","District Name","Market Name","Commodity","Variety","Grade"]
KEYS = ["STATE","District Name","Market Name","Variety","Grade"]

def load_and_select(path, selected_states=None):
    df = pd.read_csv(path)
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    original_rows = len(df)
    df = df.copy()
    for c in CATEGORICAL:
        df[c] = df[c].astype("string").str.strip()
    df["Price Date Raw"] = df["Price Date"].astype("string")
    # The supplied file uses M/D/YYYY; explicit parsing prevents day/month ambiguity.
    df["Price Date"] = pd.to_datetime(df["Price Date"], format="%m/%d/%Y", errors="coerce")
    for c in ["Min_Price","Max_Price","Modal_Price"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    potato = df[df["Commodity"].str.casefold() == "potato"].copy()
    state_summary = (potato.groupby("STATE").agg(
        Total_Records=("Modal_Price","count"),
        Total_Districts=("District Name","nunique"),
        Total_Mandis=("Market Name","nunique")
    ).sort_values("Total_Records", ascending=False))
    if selected_states is None:
        selected_states = state_summary.head(3).index.tolist()
    selected_states = list(selected_states)
    selected = potato[potato["STATE"].isin(selected_states)].copy()
    audit = {
        "original_rows": int(original_rows),
        "potato_rows": int(len(potato)),
        "selected_rows": int(len(selected)),
        "selected_states": selected_states,
        "excluded_from_potato": int(len(potato)-len(selected)),
        "invalid_dates": int(selected["Price Date"].isna().sum()),
        "missing_by_column": selected[RAW_COLUMNS].isna().sum().to_dict(),
        "exact_duplicates": int(selected.duplicated(subset=RAW_COLUMNS).sum()),
        "zero_prices": {c:int((selected[c]==0).sum()) for c in ["Min_Price","Max_Price","Modal_Price"]},
        "negative_prices": {c:int((selected[c]<0).sum()) for c in ["Min_Price","Max_Price","Modal_Price"]},
        "price_order_violations": int(((selected["Min_Price"]>selected["Modal_Price"]) |
            (selected["Modal_Price"]>selected["Max_Price"]) |
            (selected["Min_Price"]>selected["Max_Price"])).sum())
    }
    return selected, state_summary, audit

def prepare_daily_series(selected):
    df = selected.copy()
    # Exclude only rows that cannot support dated price analysis or have invalid/nonpositive modal prices.
    # Keep zero min/max and price-order anomalies in the audit; modal price is the core signal.
    valid = df["Price Date"].notna() & df["Modal_Price"].notna() & (df["Modal_Price"] > 0)
    clean = df.loc[valid].copy()
    # Collapse multiple same-day reports for an identical mandi/variety/grade series using medians.
    group_cols = KEYS + ["Price Date"]
    daily = (clean.groupby(group_cols, dropna=False)
        .agg(Modal_Price=("Modal_Price","median"),
             Min_Price=("Min_Price","median"),
             Max_Price=("Max_Price","median"),
             Source_Records=("Modal_Price","size"))
        .reset_index())
    daily = daily.sort_values(KEYS+["Price Date"]).reset_index(drop=True)
    return daily, {"input_rows":int(len(df)), "retained_rows_before_daily_aggregation":int(len(clean)),
                   "excluded_invalid_date_or_modal":int(len(df)-len(clean)),
                   "daily_series_rows":int(len(daily)),
                   "same_day_reports_collapsed":int(len(clean)-len(daily))}
