"""
Download the complete ISEAR dataset from Hugging Face and save raw locally.

Source: https://huggingface.co/datasets/gsri-18/ISEAR-dataset-complete
Reference: Scherer, K. R., & Wallbott, H. G. (1994). Evidence for universality
           and cultural variation of differential emotion response patterning.
           Journal of Personality and Social Psychology, 66, 310-328.

This distribution has full-text entries (up to 890 chars) instead of the
255-char truncated version. Schema: emotion (string), content (string),
Unnamed: 2 (junk column, dropped on load).
"""

from pathlib import Path
import sys

from datasets import load_dataset
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

DATASET_NAME = "gsri-18/ISEAR-dataset-complete"
OUTPUT_CSV = RAW_DIR / "isear_raw.csv"


def download():
    print(f"Downloading {DATASET_NAME} from Hugging Face...")
    try:
        ds = load_dataset(DATASET_NAME)
    except Exception as e:
        print(f"ERROR: failed to download dataset: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"\nDataset structure: {ds}")
    print(f"Available splits: {list(ds.keys())}")

    # This dataset has only a 'train' split.
    if "train" in ds:
        df = ds["train"].to_pandas()
    else:
        df = pd.concat([ds[s].to_pandas() for s in ds.keys()], ignore_index=True)

    # Drop the junk 'Unnamed: 2' column if present (residue from source CSV).
    junk_cols = [c for c in df.columns if c.startswith("Unnamed")]
    if junk_cols:
        df = df.drop(columns=junk_cols)
        print(f"Dropped junk columns: {junk_cols}")

    print(f"\nTotal rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\nSaved raw dataset to: {OUTPUT_CSV}")
    print(f"File size: {OUTPUT_CSV.stat().st_size / 1024:.1f} KB")

    return df


if __name__ == "__main__":
    df = download()
    print("\nFirst 3 rows:")
    print(df.head(3).to_string())