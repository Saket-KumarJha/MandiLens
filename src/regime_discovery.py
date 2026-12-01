import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

def choose_and_fit(X_train, random_state=42):
    scaler=StandardScaler()
    Xt=scaler.fit_transform(X_train)
    results=[]
    sample_n=min(12000,len(Xt))
    rng=np.random.RandomState(random_state)
    sample_idx=rng.choice(len(Xt),sample_n,replace=False) if sample_n<len(Xt) else np.arange(len(Xt))
    for k in range(2,6):
        if len(Xt)<=k: continue
        model=KMeans(n_clusters=k,random_state=random_state,n_init=10,max_iter=300)
        labels=model.fit_predict(Xt)
        score=silhouette_score(Xt[sample_idx],labels[sample_idx]) if len(np.unique(labels[sample_idx]))>1 else -1
        results.append({"k":k,"silhouette_sample":float(score),"inertia":float(model.inertia_)})
    if not results: raise ValueError("Not enough training rows to fit clustering.")
    best=max(results,key=lambda x:x["silhouette_sample"])
    model=KMeans(n_clusters=best["k"],random_state=random_state,n_init=10,max_iter=300)
    model.fit(Xt)
    return scaler,model,results,best["k"]

def label_regimes(model, scaler, X, prices):
    labels=model.predict(scaler.transform(X))
    frame=prices.copy()
    frame["cluster"]=labels
    med=frame.groupby("cluster")["Modal_Price"].median().sort_values()
    if len(med.index)==2:
        names=["Relatively low-price behaviour","Relatively high-price behaviour"]
    elif len(med.index)==3:
        names=["Relatively low-price behaviour","Typical / middle-price behaviour",
               "Relatively high-price behaviour"]
    else:
        names=["Relatively low-price behaviour","Typical / middle-price behaviour",
               "Relatively high-price behaviour","Additional distinct behaviour",
               "Additional distinct behaviour"]
    mapping={int(c):names[min(i,len(names)-1)] for i,c in enumerate(med.index)}
    frame["regime"]=frame["cluster"].map(mapping)
    return frame,mapping
