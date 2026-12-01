"""Append latest Potato mandi observations from the official data.gov.in API.

Set DATA_GOV_IN_API_KEY in your environment (or in a local .env file).
This script preserves the original raw file by making a timestamped backup.
"""
from __future__ import annotations
import os, sys, time, shutil
from pathlib import Path
from datetime import datetime
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw" / "Agriculture_price_dataset.csv"
RESOURCE_ID = "9ef84268-d588-465a-a308-a864a43d0070"
ENDPOINT = f"https://api.data.gov.in/resource/{RESOURCE_ID}"
REQUIRED_API_FIELDS = ["state", "district", "market", "commodity", "variety", "grade", "arrival_date", "min_price", "max_price", "modal_price"]
OUTPUT_COLUMNS = ["STATE", "District Name", "Market Name", "Commodity", "Variety", "Grade", "Min_Price", "Max_Price", "Modal_Price", "Price Date"]


def read_api_key():
    key = os.getenv("DATA_GOV_IN_API_KEY", "").strip()
    env_file = ROOT / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("DATA_GOV_IN_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"\'')
                break
    return key


def main():
    key = read_api_key()
    if not key or key == "YOUR_DATA_GOV_IN_API_KEY":
        raise SystemExit("Missing API key. Copy .env.example to .env and add your data.gov.in API key.")
    if not RAW.exists():
        raise SystemExit(f"Raw dataset not found: {RAW}")

    existing = pd.read_csv(RAW, dtype={c: "string" for c in OUTPUT_COLUMNS[:6]})
    if "STATE" not in existing.columns:
        raise SystemExit("Raw dataset schema is not recognised; no changes made.")
    keep_states = set(existing.loc[existing["Commodity"].astype(str).str.casefold().eq("potato"), "STATE"].dropna().astype(str).str.strip())
    state_aliases = {"tamil nadu": "Tamilnadu", "tamilnadu": "Tamilnadu"}

    session = requests.Session()
    session.headers.update({"User-Agent": "MandiLens-SIH26132/1.0 (student research project)"})
    fetched, offset, limit = [], 0, 1000
    while True:
        params = {"api-key": key, "format": "json", "limit": limit, "offset": offset, "filters[commodity]": "Potato"}
        response = session.get(ENDPOINT, params=params, timeout=45)
        response.raise_for_status()
        payload = response.json()
        records = payload.get("records", [])
        if not isinstance(records, list):
            raise RuntimeError("Unexpected data.gov.in response: 'records' is not a list.")
        fetched.extend(records)
        total = int(payload.get("total", len(fetched)) or len(fetched))
        print(f"Fetched {len(fetched):,} / {total:,} Potato records", flush=True)
        if not records or len(fetched) >= total or len(records) < limit:
            break
        offset += limit
        time.sleep(0.35)

    if not fetched:
        raise SystemExit("The API returned no Potato records. Existing dataset was not changed.")
    fresh = pd.DataFrame(fetched)
    missing = [c for c in REQUIRED_API_FIELDS if c not in fresh.columns]
    if missing:
        raise SystemExit(f"API response missing expected fields: {missing}. Existing dataset was not changed.")

    fresh = fresh[REQUIRED_API_FIELDS].rename(columns={
        "state": "STATE", "district": "District Name", "market": "Market Name",
        "commodity": "Commodity", "variety": "Variety", "grade": "Grade",
        "min_price": "Min_Price", "max_price": "Max_Price", "modal_price": "Modal_Price",
        "arrival_date": "Price Date"
    })
    for c in OUTPUT_COLUMNS[:6]:
        fresh[c] = fresh[c].astype("string").str.strip()
    fresh["STATE"] = fresh["STATE"].map(lambda v: state_aliases.get(str(v).casefold(), str(v)))
    fresh = fresh[fresh["STATE"].isin(keep_states)].copy()
    # The API commonly emits DD/MM/YYYY; normalise to the project's MM/DD/YYYY format.
    parsed = pd.to_datetime(fresh["Price Date"], errors="coerce", dayfirst=True)
    fresh["Price Date"] = parsed.dt.strftime("%m/%d/%Y")
    for c in ["Min_Price", "Max_Price", "Modal_Price"]:
        fresh[c] = pd.to_numeric(fresh[c], errors="coerce")
    fresh = fresh.dropna(subset=["STATE", "District Name", "Market Name", "Price Date", "Modal_Price"])
    fresh = fresh[fresh["Modal_Price"] > 0]
    fresh = fresh[OUTPUT_COLUMNS]

    before = len(existing)
    combined = pd.concat([existing[OUTPUT_COLUMNS], fresh], ignore_index=True)
    combined = combined.drop_duplicates(subset=OUTPUT_COLUMNS, keep="last")
    added = len(combined) - before
    if added <= 0:
        print("No new unique Potato observations were added. Existing dataset is already up to date.")
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = RAW.with_name(f"{RAW.stem}_backup_{stamp}{RAW.suffix}")
    shutil.copy2(RAW, backup)
    combined.to_csv(RAW, index=False)
    latest = pd.to_datetime(combined["Price Date"], format="%m/%d/%Y", errors="coerce").max()
    print("\nSYNC COMPLETE")
    print(f"New unique records added: {added:,}")
    print(f"Raw dataset rows: {before:,} -> {len(combined):,}")
    print(f"Latest available observation: {latest.date() if pd.notna(latest) else 'unknown'}")
    print(f"Backup created: {backup}")
    print("Next: run python train.py from the project root, then restart the Flask dashboard.")

if __name__ == "__main__":
    main()
