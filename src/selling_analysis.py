import pandas as pd
import numpy as np
from .data_preprocessing import KEYS

def historical_waiting_outcomes(labelled, horizons=(7,15,30,60), tolerance_days=3):
    # For each sale-date observation, find the first later reported price at/after target horizon,
    # only if it falls within target date + tolerance. No fabricated daily interpolation.
    base=labelled.sort_values(KEYS+["Price Date"]).copy()
    outputs=[]
    for horizon in horizons:
        right=base[KEYS+["Price Date","Modal_Price"]].copy()
        right=right.rename(columns={"Price Date":"Future_Date","Modal_Price":"Future_Price"})
        left=base[KEYS+["Price Date","Modal_Price","regime"]].copy()
        left["Target_Date"]=left["Price Date"]+pd.to_timedelta(horizon,unit="D")
        left=left.sort_values(["Target_Date"]+KEYS)
        right=right.sort_values(["Future_Date"]+KEYS)
        matched=pd.merge_asof(left,right,left_on="Target_Date",right_on="Future_Date",
            by=KEYS,direction="forward",tolerance=pd.Timedelta(days=tolerance_days))
        matched=matched.dropna(subset=["Future_Price"])
        matched["horizon_days"]=horizon
        matched["future_observation_gap_days"]=(matched["Future_Date"]-matched["Price Date"]).dt.days
        matched["gross_change_pct"]=(matched["Future_Price"]/matched["Modal_Price"]-1)*100
        matched["outcome"]=np.where(matched["gross_change_pct"]>0,"Higher later price",
                             np.where(matched["gross_change_pct"]<0,"Lower later price","Unchanged"))
        outputs.append(matched)
    return pd.concat(outputs,ignore_index=True) if outputs else pd.DataFrame()
