"""
Set up EmotionBench data as a vignette source for anger, fear, and sadness.

EmotionBench is a research-only resource (Huang et al., 2024, NeurIPS).
The current repo layout uses `data/reformatted_situations.jsonl`:
  https://github.com/CUHK-ARISE/EmotionBench

Each line is a JSON object like:
  {
    "situation_id": "anger-0/scenario-0",
    "emotion": "Anger",
    "factor": "Facing Self-Opinioned People",
    "text": "When you discuss your opinions..."
  }

This script copies the file into our project and reports per-emotion / per-factor
coverage. It does NOT modify the source data.

Usage:
  1. Clone the EmotionBench repo:
       git clone https://github.com/CUHK-ARISE/EmotionBench.git
  2. Run this script with the path to the cloned repo:
       python scripts/03_setup_emotionbench.py /path/to/EmotionBench
"""

import shutil
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
TARGET_JSONL = RAW_DIR / "emotionbench_situations.jsonl"

# EmotionBench label -> our project label.
# EmotionBench's "Depression" is treated as sadness for our purposes:
# its factor themes (loss, isolation, failure, chronic stress) are
# canonical sadness elicitors in the broader emotion-induction literature
# (Westermann et al., 1996).
EB_TO_OUR_EMOTION = {
    "Anger": "anger",
    "Fear": "fear",
    "Depression": "sadness",
}


def main():
    if len(sys.argv) != 2:
        print("Usage: python 03_setup_emotionbench.py /path/to/cloned/EmotionBench")
        sys.exit(1)

    eb_path = Path(sys.argv[1]).expanduser().resolve()
    source = eb_path / "data" / "reformatted_situations.jsonl"

    if not source.exists():
        print(f"ERROR: cannot find {source}")
        print("Make sure you've cloned the EmotionBench repo first:")
        print("  git clone https://github.com/CUHK-ARISE/EmotionBench.git")
        sys.exit(1)

    shutil.copy2(source, TARGET_JSONL)
    print(f"Copied {source}")
    print(f"     -> {TARGET_JSONL}")

    # Load and inspect.
    df = pd.read_json(TARGET_JSONL, lines=True)
    print(f"\nTotal situations: {len(df)}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst 3 rows:")
    for _, row in df.head(3).iterrows():
        text = row["text"]
        preview = text if len(text) <= 100 else text[:100] + "..."
        print(f"  [{row['situation_id']}] [{row['emotion']} / {row['factor']}]")
        print(f"    {preview}")

    print("\n" + "=" * 70)
    print("COVERAGE FOR OUR TARGET EMOTIONS (anger, fear, sadness)")
    print("=" * 70)

    for eb_emo, our_emo in EB_TO_OUR_EMOTION.items():
        sub = df[df["emotion"] == eb_emo]
        if sub.empty:
            print(f"\n{our_emo.upper()} ({eb_emo}): no situations found")
            print(f"  Available emotions in data: {sorted(df['emotion'].unique())}")
            continue
        print(f"\n{our_emo.upper()} ({eb_emo}): {len(sub)} situations")
        factor_counts = sub.groupby("factor").size().sort_values(ascending=False)
        for factor, count in factor_counts.items():
            print(f"  - {factor}: {count}")


if __name__ == "__main__":
    main()