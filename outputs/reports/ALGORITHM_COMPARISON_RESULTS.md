# MandiLens clustering comparison — generated results

Comparison sample: **2,500 observations** from the chronological training partition.

| Algorithm | Best tested configuration | Clusters | Noise | Silhouette ↑ | Davies–Bouldin ↓ |
|---|---|---:|---:|---:|---:|
| K-Means | k=2 | 2 | 0.00% | 0.9873 | 0.0083 |
| DBSCAN | eps=0.74533, min_samples=5 | 2 | 0.88% | 0.8552 | 0.1186 |
| Agglomerative | linkage=ward, k=2 | 2 | 0.00% | 0.9873 | 0.0083 |

## Interpretation

- Silhouette is better when higher; Davies–Bouldin is better when lower. Neither metric alone selects a farmer-useful regime model.
- DBSCAN metrics exclude noise observations. Always read its noise percentage and `metric_observations` with the scores.
- The best K-Means and Ward Agglomerative two-cluster results can be numerically identical on this sample; that is a property of this tested sample/configuration, not proof the algorithms are generally equivalent.
- K-Means holdout silhouette from the chronological evaluation remains separately reported in `cluster_selection.json` (do not compare it as if it were computed on the same sample as this table).
- K-Means remains the production model for the current dashboard because DBSCAN and Agglomerative do not implement native prediction for unseen rows in scikit-learn. The comparison is for model assessment, not an automatic production switch.

## Elbow method caveats

- K-Means inertia is non-increasing as k grows, so lower inertia alone always favours larger k.
- A curve may have no clear elbow; choosing k visually is subjective.
- The elbow depends on scaling, features, outliers and sample composition.
- Use silhouette, Davies-Bouldin, cluster sizes, regime price separation and year-wise stability together.

## Method limitations

- Internal clustering metrics do not prove economic usefulness or temporal stability.
- DBSCAN silhouette and Davies-Bouldin are calculated after excluding noise; noise percentage and metric coverage must be considered together.
- DBSCAN and Agglomerative do not provide a native predict method for unseen future observations.
- Agglomerative and DBSCAN results depend on sample size, distance metric, scaling and hyperparameters.
- The elbow curve applies to K-Means inertia only; inertia decreases as k increases and the elbow can be subjective or absent.
- Elbow is not a valid model-selection method for DBSCAN or Agglomerative clustering.
