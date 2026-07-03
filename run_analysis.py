"""Execute reproducible Mall Customer segmentation and persist outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "Mall_Customers.csv"
FEATURES = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
SEED = 42


def load_data(path: Path = DATA) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"CustomerID", "Gender", *FEATURES}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame["CustomerID"].duplicated().any():
        raise ValueError("CustomerID must be unique.")
    if frame[list(required)].isna().any().any():
        raise ValueError("Canonical dataset should contain no missing values.")
    return frame.copy()


def choose_k(scaled, candidates=range(2, 11)):
    rows = []
    for k in candidates:
        model = KMeans(n_clusters=k, init="k-means++", n_init=30, random_state=SEED)
        labels = model.fit_predict(scaled)
        rows.append({"k": k, "inertia": model.inertia_, "silhouette": silhouette_score(scaled, labels)})
    scores = pd.DataFrame(rows)
    # Silhouette provides the objective primary rule; profiling checks usefulness.
    return int(scores.loc[scores["silhouette"].idxmax(), "k"]), scores


def strategy(row):
    income, spending, age = row["Annual Income (k$)"], row["Spending Score (1-100)"], row["Age"]
    if income >= 70 and spending >= 60:
        return "VIP retention: early access, premium service, and referral rewards"
    if income >= 70 and spending < 45:
        return "Conversion: personalized premium trials and trust-building offers"
    if income < 45 and spending >= 60:
        return "Value loyalty: bundles, points multipliers, and affordable exclusives"
    if spending < 40:
        return "Re-engagement: low-cost win-back tests with strict contact limits"
    if age >= 48:
        return "Convenience nurture: service-led messaging and practical bundles"
    return "Growth nurture: cross-sell recommendations and event-led engagement"


def main():
    figures = ROOT / "outputs" / "figures"
    metrics = ROOT / "outputs" / "metrics"
    figures.mkdir(parents=True, exist_ok=True)
    metrics.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    frame = load_data()

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for feature, ax in zip(FEATURES, axes):
        sns.histplot(frame[feature], kde=True, ax=ax, color="#2563eb")
    fig.suptitle("Customer feature distributions")
    fig.tight_layout()
    fig.savefig(figures / "eda_distributions.png", dpi=160)
    plt.close(fig)

    scaler = StandardScaler()
    scaled = scaler.fit_transform(frame[FEATURES])
    selected_k, scores = choose_k(scaled)
    model = KMeans(n_clusters=selected_k, init="k-means++", n_init=50, random_state=SEED)
    frame["cluster"] = model.fit_predict(scaled)
    scores.to_csv(metrics / "k_selection.csv", index=False)

    pca = PCA(n_components=2)
    projection = pca.fit_transform(scaled)
    frame["PC1"], frame["PC2"] = projection[:, 0], projection[:, 1]
    profile = frame.groupby("cluster").agg(
        customers=("CustomerID", "size"),
        age=("Age", "mean"),
        income=("Annual Income (k$)", "mean"),
        spending=("Spending Score (1-100)", "mean"),
        female_share=("Gender", lambda s: (s == "Female").mean()),
    )
    profile.columns = ["customers", "Age", "Annual Income (k$)", "Spending Score (1-100)", "female_share"]
    profile["strategy"] = profile.apply(strategy, axis=1)
    profile.to_csv(metrics / "cluster_profiles.csv")
    frame.to_csv(metrics / "customers_with_clusters.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(scores["k"], scores["inertia"], marker="o")
    axes[0].set(title="Elbow curve", xlabel="k", ylabel="Inertia")
    axes[1].plot(scores["k"], scores["silhouette"], marker="o", color="#0f766e")
    axes[1].axvline(selected_k, linestyle="--", color="#dc2626")
    axes[1].set(title="Silhouette selection", xlabel="k", ylabel="Silhouette")
    fig.tight_layout(); fig.savefig(figures / "k_selection.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(data=frame, x="PC1", y="PC2", hue="cluster", palette="tab10", s=75, ax=ax)
    ax.set_title(f"PCA projection of {selected_k} customer segments")
    fig.tight_layout(); fig.savefig(figures / "pca_clusters.png", dpi=160); plt.close(fig)

    payload = {"rows": len(frame), "selected_k": selected_k, "silhouette": float(scores.loc[scores.k == selected_k, "silhouette"].iloc[0]), "pca_variance_explained": pca.explained_variance_ratio_.tolist()}
    (metrics / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(payload); print(profile.round(2).to_string())
    return payload, profile


if __name__ == "__main__":
    main()

