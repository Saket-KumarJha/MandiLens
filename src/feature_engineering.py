import numpy as np
import pandas as pd
from .data_preprocessing import KEYS

FEATURES = ["price_vs_7obs","price_vs_30obs","return_1obs",
            "momentum_7obs","volatility_7obs","volatility_30obs","intraday_spread"]

def add_features(daily):
    parts=[]
    for _, g in daily.groupby(KEYS, sort=False, dropna=False):
        g=g.sort_values("Price Date").copy()
        p=g["Modal_Price"].astype(float)
        g["log_price"]=np.log(p.clip(lower=0.01))
        ma7=p.shift(1).rolling(7,min_periods=3).mean()
        ma30=p.shift(1).rolling(30,min_periods=10).mean()
        g["price_vs_7obs"]=p/ma7-1
        g["price_vs_30obs"]=p/ma30-1
        g["return_1obs"]=p.pct_change()
        g["momentum_7obs"]=p.pct_change(7)
        ret=g["return_1obs"].replace([np.inf,-np.inf],np.nan)
        g["volatility_7obs"]=ret.shift(1).rolling(7,min_periods=3).std()
        g["volatility_30obs"]=ret.shift(1).rolling(30,min_periods=10).std()
        g["intraday_spread"]=(g["Max_Price"]-g["Min_Price"])/p
        parts.append(g)
    out=pd.concat(parts,ignore_index=True)
    out[FEATURES]=out[FEATURES].replace([np.inf,-np.inf],np.nan)
    return out
