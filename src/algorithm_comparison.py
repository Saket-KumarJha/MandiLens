"""Comparable exploratory clustering benchmarks for K-Means, DBSCAN and Agglomerative.

All algorithms are compared on the same deterministic sample from the chronological
training period. Internal metrics are descriptive, not proof of temporal stability or
farmer usefulness. DBSCAN noise points are excluded from its silhouette/DBI scores;
noise coverage is reported separately.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler


def _metrics(X, labels, noise_label=None):
    labels = np.asarray(labels)
    keep = labels != noise_label if noise_label is not None else np.ones(len(labels), dtype=bool)
    Xv, yv = X[keep], labels[keep]
    clusters = np.unique(yv)
    out = {
        "n_observations": int(len(labels)),
        "n_clusters": int(len(clusters)),
        "noise_count": int((~keep).sum()),
        "noise_pct": float((~keep).mean() * 100),
        "silhouette": None,
        "davies_bouldin": None,
        "metric_observations": int(len(yv)),
        "metric_scope": "non-noise points only" if noise_label is not None else "all sample points",
    }
    if len(clusters) >= 2 and len(yv) > len(clusters) and len(yv) >= 3:
        out["silhouette"] = float(silhouette_score(Xv, yv))
        out["davies_bouldin"] = float(davies_bouldin_score(Xv, yv))
    return out


def compare_algorithms(X_train: pd.DataFrame, output_dir, random_state=42,
                       sample_size=2500):
    """Fit all three algorithms on a shared sample; persist metrics and diagnostics."""
    output_dir = str(output_dir)
    rng = np.random.RandomState(random_state)
    n = min(sample_size, len(X_train))
    idx = rng.choice(len(X_train), size=n, replace=False) if n < len(X_train) else np.arange(n)
    raw = X_train.iloc[idx].copy()
    scaler = StandardScaler()
    X = scaler.fit_transform(raw)

    rows = []
    elbow = []
    # K-Means: internal metrics and inertia curve. Elbow is diagnostic only.
    for k in range(2, 11):
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10, max_iter=300)
        labels = km.fit_predict(X)
        m = _metrics(X, labels)
        rows.append({"algorithm": "K-Means", "configuration": f"k={k}", **m})
        elbow.append({"k": k, "inertia": float(km.inertia_)})

    # DBSCAN: eps candidates derived from empirical k-nearest-neighbour distances.
    min_samples_values = sorted(set([5, 10, 15]))
    db_rows = []
    for min_samples in min_samples_values:
        nn = NearestNeighbors(n_neighbors=min_samples).fit(X)
        distances, _ = nn.kneighbors(X)
        kth = distances[:, -1]
        eps_candidates = sorted(set(float(np.quantile(kth, q)) for q in [0.85, 0.90, 0.95, 0.97, 0.99]))
        for eps in eps_candidates:
            labels = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit_predict(X)
            m = _metrics(X, labels, noise_label=-1)
            record = {"algorithm": "DBSCAN", "eps": eps, "min_samples": min_samples, **m}
            db_rows.append(record)
            rows.append({"algorithm": "DBSCAN", "configuration": f"eps={eps:.5g}, min_samples={min_samples}", **m})

    # Select DBSCAN candidate with valid metrics and moderate noise; rank silhouette,
    # then lower DBI. Keep all configurations in the report for transparency.
    valid_db = [r for r in db_rows if r["silhouette"] is not None and r["noise_pct"] < 95]
    best_db = None
    if valid_db:
        best_db = sorted(valid_db, key=lambda r: (-r["silhouette"], r["davies_bouldin"]))[0]

    # Agglomerative: Ward/Euclidean plus average/complete/Euclidean configurations.
    agg_rows = []
    for linkage in ["ward", "average", "complete"]:
        for k in range(2, 7):
            metric = "euclidean" if linkage == "ward" else "euclidean"
            try:
                model = AgglomerativeClustering(n_clusters=k, linkage=linkage, metric=metric)
                labels = model.fit_predict(X)
            except TypeError:  # compatibility with older scikit-learn
                model = AgglomerativeClustering(n_clusters=k, linkage=linkage, affinity=metric)
                labels = model.fit_predict(X)
            m = _metrics(X, labels)
            rec = {"algorithm": "Agglomerative", "linkage": linkage, "n_clusters_requested": k, **m}
            agg_rows.append(rec)
            rows.append({"algorithm": "Agglomerative", "configuration": f"linkage={linkage}, k={k}", **m})

    db_df = pd.DataFrame(db_rows)
    agg_df = pd.DataFrame(agg_rows)
    metrics_df = pd.DataFrame(rows)
    elbow_df = pd.DataFrame(elbow)
    db_df.to_csv(f"{output_dir}/dbscan_parameter_search.csv", index=False)
    agg_df.to_csv(f"{output_dir}/agglomerative_parameter_search.csv", index=False)
    metrics_df.to_csv(f"{output_dir}/algorithm_metrics.csv", index=False)
    elbow_df.to_csv(f"{output_dir}/kmeans_elbow_curve.csv", index=False)

    # Best configurations are surfaced only as exploratory candidates.
    valid_agg = [r for r in agg_rows if r["silhouette"] is not None]
    best_agg = sorted(valid_agg, key=lambda r: (-r["silhouette"], r["davies_bouldin"]))[0] if valid_agg else None
    best_km = sorted([r for r in rows if r["algorithm"] == "K-Means" and r["silhouette"] is not None],
                     key=lambda r: (-r["silhouette"], r["davies_bouldin"]))[0]
    summary = {
        "sample_size": int(n),
        "sample_source": "deterministic random sample from chronological training partition",
        "scaling": "StandardScaler fitted on the shared comparison sample",
        "metrics": "Silhouette (higher is better); Davies-Bouldin (lower is better)",
        "kmeans_best_internal": best_km,
        "dbscan_best_internal": best_db,
        "agglomerative_best_internal": best_agg,
        "deployment_decision": "K-Means remains the operational model pending temporal validation and prediction-capability review.",
        "limitations": [
            "Internal clustering metrics do not prove economic usefulness or temporal stability.",
            "DBSCAN silhouette and Davies-Bouldin are calculated after excluding noise; noise percentage and metric coverage must be considered together.",
            "DBSCAN and Agglomerative do not provide a native predict method for unseen future observations.",
            "Agglomerative and DBSCAN results depend on sample size, distance metric, scaling and hyperparameters.",
            "The elbow curve applies to K-Means inertia only; inertia decreases as k increases and the elbow can be subjective or absent.",
            "Elbow is not a valid model-selection method for DBSCAN or Agglomerative clustering."
        ],
        "elbow_cautions": [
            "K-Means inertia is non-increasing as k grows, so lower inertia alone always favours larger k.",
            "A curve may have no clear elbow; choosing k visually is subjective.",
            "The elbow depends on scaling, features, outliers and sample composition.",
            "Use silhouette, Davies-Bouldin, cluster sizes, regime price separation and year-wise stability together."
        ]
    }
    with open(f"{output_dir}/algorithm_comparison.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=float)
    return summary
