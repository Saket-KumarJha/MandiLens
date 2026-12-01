# Clustering algorithm evaluation — MandiLens

## Scope
The same potato dataset and engineered features are used. K-Means, DBSCAN and Agglomerative Clustering are benchmarked on the same deterministic sample (up to 2,500 rows) drawn from the chronological training partition. StandardScaler is fitted on that shared sample for this comparative experiment.

## Metrics
- **Silhouette coefficient:** higher is generally better; measures cohesion and separation.
- **Davies–Bouldin Index (DBI):** lower is generally better; compares within-cluster scatter with between-cluster separation.
- **Cluster count and cluster balance:** reveal fragmentation or highly imbalanced solutions.
- **DBSCAN noise percentage:** essential context because DBSCAN marks some observations as noise (`-1`). DBSCAN silhouette and DBI are calculated only on non-noise points; always read the metric coverage and noise percentage together.
- **K-Means inertia / elbow curve:** inertia is the within-cluster sum of squared distances. It decreases as `k` increases, so it cannot be minimized alone to select `k`.

## Elbow method pitfalls
1. There may be no clear elbow; selecting one visually is subjective.
2. Inertia always tends to fall as more clusters are added, even when extra clusters are not useful.
3. The curve depends on feature scaling, feature selection, outliers and sample composition.
4. Elbow is a K-Means inertia diagnostic only. It is not a model-selection method for DBSCAN or Agglomerative clustering.
5. Select regimes using multiple diagnostics: Silhouette, DBI, cluster balance, DBSCAN noise coverage, realised-price separation and year-wise stability.

## Important algorithm limitations
- DBSCAN has no native `predict` method for future unseen rows in scikit-learn.
- AgglomerativeClustering is transductive and has no native `predict` method for unseen rows.
- For this reason, the existing chronological K-Means model remains the dashboard's operational model for current-regime assignment. DBSCAN and Agglomerative are trained and compared as candidate discovery methods; they are not silently substituted into production inference.
- Internal metrics do not prove temporal stability, causal impact, profitability or farmer usefulness. These require separate time-based and domain validation.

## Generated files
- `algorithm_metrics.csv`: all tested configurations and internal metrics.
- `dbscan_parameter_search.csv`: DBSCAN `eps` / `min_samples` grid and noise coverage.
- `agglomerative_parameter_search.csv`: linkage / cluster-count grid.
- `kmeans_elbow_curve.csv`: K-Means inertia for k=2..10.
- `algorithm_comparison.json`: best internal candidates, comparison protocol and caveats.
- `kmeans_elbow.png`: visual elbow diagnostic.

## Reproduce
Run `python train.py` from the project root. The script regenerates the clustering benchmark, existing K-Means artifacts, evaluation reports and plots from the same source dataset.
