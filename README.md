# Customer Segmentation with K-Means

**Live project:** https://mall-customer-segmentation-pi.vercel.app

This project clusters mall customers using standardized age, annual income, and
spending score. Customer ID is excluded, and gender is reserved for post-cluster
profiling to avoid inventing an arbitrary gender distance.

## Method

- EDA and schema validation
- K-Means candidates from 2 through 10
- Primary selection by silhouette score, supported by the elbow curve
- PCA visualization fitted on the same standardized feature matrix
- Cluster profiles in original business units
- Marketing strategies derived from measured cluster centroids

Run `python run_analysis.py`, then `python -m pytest -q`.

## Results

Six clusters maximize the tested silhouette score (`0.427`). PCA's first two
components retain `77.6%` of standardized variance. The resulting groups range from
high-income/high-spending VIP customers to high-income/low-spending conversion
prospects and low-income/low-spending re-engagement candidates. Strategies are saved
beside the measured profiles in `outputs/metrics/cluster_profiles.csv`.
