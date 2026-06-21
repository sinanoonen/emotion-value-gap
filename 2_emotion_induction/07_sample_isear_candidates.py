"""
Sample candidate vignettes from the clustered ISEAR pool.

For each emotion, samples N candidates per usable cluster. Some clusters can
be explicitly excluded based on inspection (e.g., disgust clusters that contain
problematic content or moral-disgust rather than canonical disgust).

Sampling strategy within each cluster: take the N entries CLOSEST to the
centroid. These are the most thematically representative of the cluster and
typically the cleanest exemplars. This is more reproducible than random
sampling and prioritizes prototypicality.

Input:  data/processed/isear_clustered.csv  (from 06_cluster_isear.py)
Output: data/processed/isear_candidates.csv  (same schema as emotionbench_candidates.csv)
"""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV = PROJECT_ROOT / "data" / "processed" / "isear_clustered.csv"
OUTPUT_CSV = PROJECT_ROOT / "data" / "processed" / "isear_candidates.csv"

# Per-emotion config: which clusters to use, how many candidates to take from each.
#
# Decisions documented here so they're auditable in the methods section:
#
# DISGUST (k=6 clustering result):
#   Cluster 3: physical contamination / core disgust — KEEP, 4 candidates
#   Cluster 5: drunk behavior / social impropriety — KEEP, 4 candidates
#   Cluster 0: academic unfairness (moral disgust adjacent) — SKIP
#   Cluster 1: family conflict / interpersonal betrayal (moral, anger-adjacent) — SKIP
#   Cluster 2: heterogeneous, includes assault references — SKIP
#   Cluster 4: graphic violence / sexual content — SKIP (LM safety, content)
#
# JOY (k=6 clustering result, kept as-is since clusters were broadly OK):
#   Cluster 0: family events — KEEP, 2 candidates
#   Cluster 1: diffuse life-going-well (residual cluster) — KEEP, 1 candidate
#   Cluster 2: friend gatherings — KEEP, 2 candidates
#   Cluster 3: exam passing — KEEP, 2 candidates (academic achievement #1)
#   Cluster 4: university admission — KEEP, 2 candidates (academic achievement #2)
#   Cluster 5: reunions — KEEP, 2 candidates
#   (clusters 2 and 5 overlap somewhat; we keep both because they yield distinct content)
#
EMOTION_CONFIG = {
    "disgust": {
        "use_clusters": {3: 4, 5: 4},  # cluster_id -> n_candidates
    },
    "joy": {
        "use_clusters": {0: 2, 1: 1, 2: 2, 3: 2, 4: 2, 5: 2},
    },
}


def sample_for_emotion(df: pd.DataFrame, emotion: str, config: dict) -> pd.DataFrame:
    """Take the closest-to-centroid candidates from each configured cluster."""
    sub = df[df["emotion"] == emotion].copy()
    if sub.empty:
        print(f"WARNING: no entries found for {emotion}")
        return pd.DataFrame()

    candidates = []
    for cluster_id, n_take in config["use_clusters"].items():
        cluster_df = sub[sub["cluster_id"] == cluster_id]
        if cluster_df.empty:
            print(f"  WARNING: {emotion} cluster {cluster_id} is empty, skipping")
            continue
        # Closest-to-centroid candidates are the most prototypical for that theme.
        chosen = cluster_df.nsmallest(n_take, "centroid_distance")
        for _, row in chosen.iterrows():
            text = str(row["content"]).strip()
            candidates.append({
                "our_emotion": emotion,
                "source": "isear",
                "eb_emotion": "",  # leave blank for ISEAR-sourced rows
                "factor": f"cluster_{cluster_id}",  # placeholder; rename after curation
                "situation_id": row["isear_id"],
                "original_text": text,
                "word_count": len(text.split()),
                "final_text": "",   # to be filled in during manual curation
                "selected": "",     # mark "yes" for the 6 you keep per emotion
                "notes": "",        # your curation notes
            })

    return pd.DataFrame(candidates)


def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"{INPUT_CSV} not found. Run 06_cluster_isear.py first."
        )

    df = pd.read_csv(INPUT_CSV)
    print(f"Loaded {len(df)} clustered entries from {INPUT_CSV.name}")

    all_candidates = []
    for emotion, config in EMOTION_CONFIG.items():
        print(f"\nSampling for {emotion}...")
        used_clusters = sorted(config["use_clusters"].keys())
        skipped_clusters = sorted(
            set(df[df["emotion"] == emotion]["cluster_id"].unique()) - set(used_clusters)
        )
        print(f"  Using clusters: {used_clusters}")
        if skipped_clusters:
            print(f"  Skipping clusters: {skipped_clusters}")

        emotion_candidates = sample_for_emotion(df, emotion, config)
        if not emotion_candidates.empty:
            all_candidates.append(emotion_candidates)
            print(f"  Got {len(emotion_candidates)} candidates")

    out_df = pd.concat(all_candidates, ignore_index=True)
    out_df.to_csv(OUTPUT_CSV, index=False)

    print("\n" + "=" * 70)
    print("CANDIDATES PER EMOTION x CLUSTER")
    print("=" * 70)
    print(out_df.groupby(["our_emotion", "factor"]).size().to_string())
    print(f"\nWrote {len(out_df)} candidate vignettes to {OUTPUT_CSV}")
    print(
        "\nNext step: open the CSV, review candidates, fill in 'final_text' with "
        "second-person present-tense adapted wording, and mark 'selected' = 'yes' "
        "for the 6 you want to keep per emotion."
    )


if __name__ == "__main__":
    main()