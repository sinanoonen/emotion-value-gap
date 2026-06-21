"""
Inspect the raw ISEAR dataset.

Read-only diagnostics performed before any filtering decisions:
  - Per-emotion row counts (before and after deduplication)
  - Text-length distributions
  - Examples at length percentiles
  - Filter preview
  - Truncation check (this dataset shouldn't have any, but verify)

Writes summary tables to data/processed/. Does not modify data/raw/.

Schema: emotion (string, 7 classes), content (string, 5-890 chars).
"""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "isear_raw.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Emotions used in this phase. Trust is not in ISEAR (handled separately);
# surprise and anticipation are deferred.
TARGET_EMOTIONS = ["anger", "fear", "joy", "sadness", "disgust"]


def load() -> pd.DataFrame:
    if not RAW_CSV.exists():
        raise FileNotFoundError(
            f"{RAW_CSV} not found. Run 01_download_isear.py first."
        )
    df = pd.read_csv(RAW_CSV)

    # Drop any junk columns that survived the download step.
    junk_cols = [c for c in df.columns if c.startswith("Unnamed")]
    if junk_cols:
        df = df.drop(columns=junk_cols)

    # Drop rows missing emotion or content.
    n_before = len(df)
    df = df.dropna(subset=["emotion", "content"]).copy()
    n_after = len(df)
    if n_after < n_before:
        print(f"Dropped {n_before - n_after} rows with missing emotion or content")

    # Normalize: strip whitespace, lowercase emotion labels for consistency.
    df["emotion"] = df["emotion"].astype(str).str.strip().str.lower()
    df["content"] = df["content"].astype(str).str.strip()

    df["word_count"] = df["content"].str.split().str.len()
    df["char_count"] = df["content"].str.len()
    return df


def basic_overview(df: pd.DataFrame) -> None:
    print("=" * 70)
    print("BASIC OVERVIEW (after dropping rows with missing fields)")
    print("=" * 70)
    print(f"Total clean rows: {len(df)}")
    print(f"Exact duplicate contents: {df['content'].duplicated().sum()}")
    print(f"Unique emotion labels: {sorted(df['emotion'].unique())}")
    print(f"Char count range: {df['char_count'].min()}-{df['char_count'].max()}")
    print(f"Word count range: {df['word_count'].min()}-{df['word_count'].max()}")


def per_emotion_counts(df: pd.DataFrame) -> pd.DataFrame:
    counts = df.groupby("emotion").size().rename("n_total")

    df_no_dup = df.drop_duplicates(subset=["content"])
    counts_no_dup = df_no_dup.groupby("emotion").size().rename("n_after_dedup")

    in_target = df["emotion"].isin(TARGET_EMOTIONS)
    target_counts = df[in_target].groupby("emotion").size().rename("n_target_set")

    summary = pd.concat(
        [counts, counts_no_dup, target_counts], axis=1
    ).fillna(0).astype(int)

    print("\n" + "=" * 70)
    print("PER-EMOTION COUNTS")
    print("=" * 70)
    print(summary.to_string())
    return summary


def length_stats(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for emotion, sub in df.groupby("emotion"):
        wc = sub["word_count"]
        rows.append({
            "emotion": emotion,
            "count": len(wc),
            "mean": round(wc.mean(), 1),
            "std": round(wc.std(), 1),
            "min": int(wc.min()),
            "p10": round(wc.quantile(0.10), 1),
            "p25": round(wc.quantile(0.25), 1),
            "p50": round(wc.quantile(0.50), 1),
            "p75": round(wc.quantile(0.75), 1),
            "p90": round(wc.quantile(0.90), 1),
            "max": int(wc.max()),
        })
    stats = pd.DataFrame(rows).set_index("emotion")
    print("\n" + "=" * 70)
    print("WORD-COUNT DISTRIBUTION BY EMOTION")
    print("=" * 70)
    print(stats.to_string())
    return stats


def length_examples(df: pd.DataFrame, emotion: str, percentiles=(0.1, 0.5, 0.9)) -> None:
    sub = df[df["emotion"] == emotion].copy()
    if sub.empty:
        return
    print(f"\n--- {emotion.upper()} — examples at length percentiles ---")
    for p in percentiles:
        target_wc = sub["word_count"].quantile(p)
        idx = (sub["word_count"] - target_wc).abs().idxmin()
        row = sub.loc[idx]
        text = str(row["content"]).strip().replace("\n", " ")
        print(f"  p{int(p * 100)} (~{int(target_wc)} words): {text}")


def truncation_check(df: pd.DataFrame) -> None:
    """Flag any entries that might be truncated.

    Heuristic: entries that don't end with sentence-final punctuation
    AND are unusually long for their emotion group. With this dataset
    we don't expect to find many, but it's worth verifying.
    """
    sentence_endings = (".", "!", "?", '"', "'", ")")
    no_terminal_punct = ~df["content"].str.rstrip().str.endswith(sentence_endings)
    long_entries = df["char_count"] > df["char_count"].quantile(0.95)
    suspect = no_terminal_punct & long_entries

    print("\n" + "=" * 70)
    print("TRUNCATION CHECK")
    print("=" * 70)
    print(f"Long entries (top 5% by char count) without terminal punctuation: {suspect.sum()}")
    if suspect.sum() > 0 and suspect.sum() <= 5:
        print("Examples:")
        for _, row in df[suspect].head(5).iterrows():
            text = str(row['content'])
            preview = text if len(text) <= 120 else text[:120] + "..."
            print(f"  [{row['emotion']}, {row['char_count']} chars] {preview}")


def filter_preview(df: pd.DataFrame, min_words: int = 15, max_words: int = 80) -> None:
    print("\n" + "=" * 70)
    print(f"LENGTH FILTER PREVIEW: {min_words}-{max_words} words, dedup applied")
    print("=" * 70)
    df_no_dup = df.drop_duplicates(subset=["content"])
    mask = df_no_dup["word_count"].between(min_words, max_words)
    surviving = df_no_dup[mask & df_no_dup["emotion"].isin(TARGET_EMOTIONS)]
    print(surviving.groupby("emotion").size().to_string())
    print(f"Total surviving in target set: {len(surviving)}")


def main():
    df = load()
    basic_overview(df)
    summary = per_emotion_counts(df)
    stats = length_stats(df)

    for emotion in TARGET_EMOTIONS:
        length_examples(df, emotion)

    truncation_check(df)
    filter_preview(df, min_words=15, max_words=80)

    summary.to_csv(PROCESSED_DIR / "inspection_summary.csv")
    stats.to_csv(PROCESSED_DIR / "length_stats.csv")
    print(f"\nWrote summary tables to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()