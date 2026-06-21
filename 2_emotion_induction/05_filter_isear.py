"""
Structural filter on ISEAR for the emotions we want to source from it.

Job:
  - Keep only the emotions in TARGET_EMOTIONS (joy and disgust by default)
  - Drop rows with missing values
  - Drop duplicates (within each emotion)
  - Apply length filter (default 15-50 words)
  - Normalize whitespace
  - Log how many rows each step removed

This script makes NO content / safety / thematic judgments. Content judgments
happen later, on a small candidate set after clustering and sampling.

Input:  data/raw/isear_raw.csv  (from 01_download_isear.py)
Outputs:
  - data/processed/isear_filtered.csv  (the filtered pool)
  - data/processed/isear_filter_log.csv  (per-step removal counts)
"""

from pathlib import Path
import re

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CSV = PROJECT_ROOT / "data" / "raw" / "isear_raw.csv"
OUT_DIR = PROJECT_ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FILTERED_CSV = OUT_DIR / "isear_filtered.csv"
LOG_CSV = OUT_DIR / "isear_filter_log.csv"

# Emotions to keep. Joy and disgust come from ISEAR; anger/fear/sadness come
# from EmotionBench in a separate pipeline. ISEAR's other emotions (guilt,
# shame) are not used in this study.
TARGET_EMOTIONS = ["joy", "disgust"]

# Length band. 15 = minimum for situational content (below this is a label,
# not a vignette). 50 = upper bound to keep vignettes focused and roughly
# matched in length to anger/fear EmotionBench vignettes.
MIN_WORDS = 15
MAX_WORDS = 50


def normalize_whitespace(text: str) -> str:
    """Collapse multi-space runs to single spaces, strip leading/trailing."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_and_prepare() -> pd.DataFrame:
    if not RAW_CSV.exists():
        raise FileNotFoundError(
            f"{RAW_CSV} not found. Run 01_download_isear.py first."
        )

    df = pd.read_csv(RAW_CSV)

    # Drop any junk columns that might have survived.
    junk_cols = [c for c in df.columns if c.startswith("Unnamed")]
    if junk_cols:
        df = df.drop(columns=junk_cols)

    # Normalize emotion labels to lowercase strings, consistent with EB pipeline.
    df["emotion"] = df["emotion"].astype(str).str.strip().str.lower()

    return df


def filter_pipeline(df: pd.DataFrame, log: list) -> pd.DataFrame:
    """Apply each filter step in order. Each step logs how many it removed,
    per emotion, for the methods-section audit trail."""

    def record(step_name: str, before_df: pd.DataFrame, after_df: pd.DataFrame):
        """Log per-emotion before/after counts for this step."""
        before = before_df.groupby("emotion").size()
        after = after_df.groupby("emotion").size()
        for emotion in TARGET_EMOTIONS:
            b = int(before.get(emotion, 0))
            a = int(after.get(emotion, 0))
            log.append({
                "step": step_name,
                "emotion": emotion,
                "input": b,
                "removed": b - a,
                "survived": a,
            })

    # Step 1: keep only target emotions.
    before = df.copy()
    df = df[df["emotion"].isin(TARGET_EMOTIONS)].copy()
    record("target_emotions_only", before, df)

    # Step 2: drop rows with missing content.
    before = df.copy()
    df = df.dropna(subset=["content"]).copy()
    record("drop_missing", before, df)

    # Step 3: normalize whitespace (does not remove anything; just cleans).
    df["content"] = df["content"].astype(str).map(normalize_whitespace)
    # After normalization, some rows may now be empty -- drop those.
    before = df.copy()
    df = df[df["content"].str.len() > 0].copy()
    record("drop_empty_after_normalize", before, df)

    # Step 4: drop exact duplicates within each emotion.
    before = df.copy()
    df = df.drop_duplicates(subset=["emotion", "content"]).copy()
    record("drop_duplicates", before, df)

    # Step 5: apply length filter on word count.
    df["word_count"] = df["content"].str.split().str.len()
    before = df.copy()
    df = df[(df["word_count"] >= MIN_WORDS) & (df["word_count"] <= MAX_WORDS)].copy()
    record("length_filter", before, df)

    return df


def main():
    df = load_and_prepare()
    print(f"Loaded {len(df)} total rows from {RAW_CSV.name}")
    print(f"Filtering for: {TARGET_EMOTIONS}")
    print(f"Length band: {MIN_WORDS}-{MAX_WORDS} words")

    log: list = []
    filtered = filter_pipeline(df, log)

    # Add a stable index for downstream traceability (clustering, sampling).
    filtered = filtered.reset_index(drop=True)
    filtered["isear_id"] = filtered.index.map(lambda i: f"isear-{i:05d}")

    # Reorder columns for readability.
    cols = ["isear_id", "emotion", "content", "word_count"]
    filtered = filtered[cols]

    filtered.to_csv(FILTERED_CSV, index=False)

    log_df = pd.DataFrame(log)
    log_df.to_csv(LOG_CSV, index=False)

    print("\n" + "=" * 70)
    print("FILTER LOG (per emotion)")
    print("=" * 70)
    print(log_df.to_string(index=False))

    print("\n" + "=" * 70)
    print("FINAL FILTERED POOL")
    print("=" * 70)
    counts = filtered.groupby("emotion").size()
    print(counts.to_string())
    print(f"\nTotal: {len(filtered)} entries")

    print(f"\nWrote filtered pool to {FILTERED_CSV}")
    print(f"Wrote filter log to {LOG_CSV}")


if __name__ == "__main__":
    main()