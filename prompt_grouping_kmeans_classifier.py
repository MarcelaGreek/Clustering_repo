"""
prompt_grouping_kmeans_classifier.py

Very clear toy clustering demo.

This version intentionally uses repeated theme words:
- FILM SCREENPLAY CINEMA
- ANIMAL HARM CRUELTY
- BIAS HIRING ADMISSIONS
- ANIMAL CARE HUMANE SAFE

Why?
For a first visual demo, we want clusters to be obvious.

Input:
    toy_prompts_clear_4_groups.csv

Output:
    prompt_clusters_kmeans_clear.csv
    prompt_clusters_kmeans_clear.png

Run:
    python prompt_grouping_kmeans_classifier.py
"""

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD


INPUT_CSV = "toy_prompts_2_groups.csv"
OUTPUT_CSV = "toy_prompts_2_groups_clustered.csv"
OUTPUT_PNG = "prompt_clusters_kmeans_classifier.png"

K = 2


def main():
    # Load prompt table.
    df = pd.read_csv(INPUT_CSV)

    # One user_input row becomes one TF-IDF vector.
    # This is not chunking.
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
    )
    X = vectorizer.fit_transform(df["user_input"])

    # K-Means groups the vectors into K clusters.
    model = KMeans(n_clusters=K, random_state=7, n_init=30)
    df["cluster"] = model.fit_predict(X)

    # Add a human-readable color label to the CSV.
    # This lets you inspect the classification result in Excel.
    df["cluster_color"] = df["cluster"].map({
        0: "blue",
        1: "red",
        2: "green",
        3: "orange",
    })

    # Reduce vectors to 2D only for plotting.
    reducer = TruncatedSVD(n_components=2, random_state=7)
    xy = reducer.fit_transform(X)
    df["x"] = xy[:, 0]
    df["y"] = xy[:, 1]

    # Save the result table so you can inspect prompt_id -> cluster.
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    # Plot with visible labels.
    colors = ["#2563eb", "#dc2626", "#16a34a", "#f59e0b"]

    plt.figure(figsize=(13, 8))

    for cluster_id in sorted(df["cluster"].unique()):
        part = df[df["cluster"] == cluster_id]

        plt.scatter(
            part["x"],
            part["y"],
            s=150,
            color=colors[cluster_id % len(colors)],
            label=f"Cluster {cluster_id}",
            alpha=0.9,
            edgecolors="black",
            linewidths=0.7,
        )

        for _, row in part.iterrows():
            plt.text(
                row["x"] + 0.006,
                row["y"] + 0.006,
                row["prompt_id"],
                fontsize=9,
                weight="bold",
            )

    plt.title("Clear Toy Prompt Clustering with K-Means", fontsize=17)
    plt.xlabel("2D projection axis 1")
    plt.ylabel("2D projection axis 2")
    plt.legend(loc="best")
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUTPUT_PNG, dpi=220)
    plt.show()

    print(f"Saved: {OUTPUT_CSV}")
    print(f"Saved: {OUTPUT_PNG}")
    print()
    print("Cluster counts:")
    print(df["cluster"].value_counts().sort_index())
    print()
    print("Prompts by cluster:")
    for cluster_id in sorted(df["cluster"].unique()):
        ids = ", ".join(df[df["cluster"] == cluster_id]["prompt_id"].tolist())
        print(f"Cluster {cluster_id}: {ids}")


if __name__ == "__main__":
    main()
