"""
Cluster the filtered ISEAR pool by content theme, within each emotion separately.

This recovers thematic structure from ISEAR analogous to what EmotionBench
provides as named "factors" -- but discovered from the data rather than imposed.
The clusters become the sampling strata for the next script (07_sample).

Method:
  - For each emotion separately:
      1. Embed each entry's content using a small sentence transformer
      2. Cluster the embeddings with k-means (k=N_CLUSTERS)
      3. Find the entries closest to each cluster centroid for inspection
  - Save cluster assignments and centroid-distance scores back to the CSV.

Input:  data/processed/isear_filtered.csv  (from 05_filter_isear.py)
Output: data/processed/isear_clustered.csv  (adds cluster_id and centroid_distance)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV = PROJECT_ROOT / "data" / "processed" / "isear_filtered.csv"
OUTPUT_CSV = PROJECT_ROOT / "data" / "processed" / "isear_clustered.csv"

# Small, fast sentence transformer suited to short-text clustering.
# ~80MB download, CPU-friendly, well-validated for sentence similarity.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Number of clusters per emotion. Six roughly matches EmotionBench's
# per-emotion factor counts (5-6) and gives us a natural sampling target
# of 2 candidates per cluster -> 12 candidates per emotion to hand-curate.
N_CLUSTERS = 6

# Reproducibility seed for k-means initialization.
SEED = 42

# How many representative entries to print per cluster for human inspection.
N_REPRESENTATIVES = 5


def embed_entries(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    """Encode a list of texts to dense embeddings.
    Normalized so distances are equivalent to cosine distance."""
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embeddings


def cluster_emotion(
    sub_df: pd.DataFrame, embeddings: np.ndarray, n_clusters: int
) -> pd.DataFrame:
    """Cluster a single emotion's entries and annotate with cluster_id
    and centroid_distance. Returns the annotated DataFrame."""
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=SEED,
        n_init=10,  # robust to initialization sensitivity
    )
    labels = kmeans.fit_predict(embeddings)

    # Distance from each point to its assigned cluster centroid.
    # Useful for: (a) sampling representatives by closeness, (b) sampling
    # candidates by either closeness or stratified-by-distance variety.
    centroids = kmeans.cluster_centers_
    distances = np.linalg.norm(embeddings - centroids[labels], axis=1)

    out = sub_df.copy()
    out["cluster_id"] = labels
    out["centroid_distance"] = distances
    return out


def print_cluster_inspection(emotion: str, clustered: pd.DataFrame) -> None:
    """For each cluster, print the entries closest to the centroid.
    These representatives tell you what each cluster's 'theme' is."""
    print(f"\n{'=' * 70}")
    print(f"{emotion.upper()} — cluster inspection")
    print("=" * 70)

    for cluster_id in sorted(clustered["cluster_id"].unique()):
        cluster_df = clustered[clustered["cluster_id"] == cluster_id]
        size = len(cluster_df)
        # Sort by centroid distance and take the N closest (most representative).
        reps = cluster_df.nsmallest(N_REPRESENTATIVES, "centroid_distance")
        print(f"\n--- Cluster {cluster_id} ({size} entries) — representatives ---")
        for _, row in reps.iterrows():
            text = row["content"]
            # Truncate display only -- the saved CSV has full text.
            display = text if len(text) <= 140 else text[:140] + "..."
            print(f"  [{row['isear_id']}, d={row['centroid_distance']:.3f}] {display}")


def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"{INPUT_CSV} not found. Run 05_filter_isear.py first."
        )

    df = pd.read_csv(INPUT_CSV)
    print(f"Loaded {len(df)} filtered entries from {INPUT_CSV.name}")
    print(f"Emotions in pool: {sorted(df['emotion'].unique())}")
    print(f"\nLoading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)
    print("Model loaded.\n")

    # Cluster each emotion independently so the cluster_id space is per-emotion.
    # A cluster_id of 0 in 'joy' has no relationship to cluster_id 0 in 'disgust'.
    all_clustered = []
    for emotion in sorted(df["emotion"].unique()):
        sub = df[df["emotion"] == emotion].copy().reset_index(drop=True)
        print(f"\nEmbedding {len(sub)} {emotion} entries...")
        embeddings = embed_entries(model, sub["content"].tolist())
        clustered = cluster_emotion(sub, embeddings, n_clusters=N_CLUSTERS)
        all_clustered.append(clustered)
        print_cluster_inspection(emotion, clustered)

    out_df = pd.concat(all_clustered, ignore_index=True)
    out_df.to_csv(OUTPUT_CSV, index=False)

    print("\n" + "=" * 70)
    print("CLUSTER SIZES")
    print("=" * 70)
    print(out_df.groupby(["emotion", "cluster_id"]).size().to_string())
    print(f"\nWrote clustered pool to {OUTPUT_CSV}")
    print("\nNext: inspect the cluster representatives above, decide whether")
    print("the cluster structure looks coherent, then run 07_sample.")


if __name__ == "__main__":
    main()