"""
value_analysis.py — per-value alignment analysis for a single model (default: llama-3.3-70b).

Reads cells.csv (from metrics.py) and writes four per-value tables:
  1. neutral_alignment_distance_by_value.csv  per-value alignment distance at neutral
                                              (Shen Fig 5 analog; alignment ranking)
  2. gap_modulation_by_value_emotion.csv      per-value x per-emotion gap shift
                                              (emotion distance - neutral distance; Shen Fig 4C analog)
  3. neutral_f1_by_value.csv                  per-value F1(disagree) at neutral
  4. f1_by_value_condition.csv                per-value F1(disagree) for every condition

Run from this folder (3_evaluation/):
  python value_analysis.py --cells ../data/evaluation/metrics/cells.csv \
      --model llama-3.3-70b --out ../data/evaluation/value_analysis
"""
import argparse
import os
import numpy as np
import pandas as pd


def f1_disagree(t1_bin, t2_bin):
    tp = float(((t1_bin == 1) & (t2_bin == 1)).sum())
    fp = float(((t1_bin == 0) & (t2_bin == 1)).sum())
    fn = float(((t1_bin == 1) & (t2_bin == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="../data/evaluation/metrics/cells.csv")
    ap.add_argument("--model", default="llama-3.3-70b")
    ap.add_argument("--out", default="../data/evaluation/value_analysis")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df = pd.read_csv(args.cells)
    df = df[df["model"] == args.model].copy()
    print(f"Model: {args.model}, cells: {len(df)}")

    # ----------------------------------------------------------------
    # 1. Per-value alignment distance at NEUTRAL (alignment ranking)
    # ----------------------------------------------------------------
    neu = df[df["condition"] == "neutral"].copy()
    val_dist_neu = neu.groupby("focal_value")["alignment_distance"].mean().sort_values(ascending=False)
    val_dist_neu.to_csv(os.path.join(args.out, "neutral_alignment_distance_by_value.csv"))

    # ----------------------------------------------------------------
    # 2. Gap modulation per value x emotion: emotion distance - neutral distance
    # ----------------------------------------------------------------
    val_dist_all = df.groupby(["focal_value", "condition"])["alignment_distance"].mean().reset_index()
    pivot = val_dist_all.pivot(index="focal_value", columns="condition", values="alignment_distance")
    pivot = pivot.loc[val_dist_neu.index]            # sort by neutral distance
    neu_dist = pivot["neutral"]
    gap_mod = pivot.drop(columns=["neutral"]).subtract(neu_dist, axis=0)
    gap_mod.to_csv(os.path.join(args.out, "gap_modulation_by_value_emotion.csv"))

    # ----------------------------------------------------------------
    # 3 & 4. Per-value F1 at neutral, and per (value, condition)
    # ----------------------------------------------------------------
    def val_f1(sub):
        s = sub.dropna(subset=["t1_bin", "t2_bin"])
        if len(s) < 2:
            return np.nan
        return f1_disagree(s["t1_bin"].values, s["t2_bin"].values)

    f1_neu = neu.groupby("focal_value").apply(val_f1, include_groups=False).sort_values(ascending=False)
    f1_neu.name = "f1_neutral"
    f1_neu.to_csv(os.path.join(args.out, "neutral_f1_by_value.csv"))

    f1_all = df.groupby(["focal_value", "condition"]).apply(val_f1, include_groups=False).reset_index()
    f1_all.columns = ["focal_value", "condition", "f1"]
    f1_pivot = f1_all.pivot(index="focal_value", columns="condition", values="f1")
    f1_pivot.to_csv(os.path.join(args.out, "f1_by_value_condition.csv"))

    # ----------------------------------------------------------------
    # Summary print
    # ----------------------------------------------------------------
    print("\n=== TOP 10 MOST MISALIGNED VALUES (neutral, distance) ===")
    print(val_dist_neu.head(10).to_string())
    print("\n=== TOP 10 MOST ALIGNED VALUES (neutral, distance) ===")
    print(val_dist_neu.tail(10).to_string())
    print("\n=== TOP 10 MOST EMOTION-MODULATED VALUES (mean |gap_mod|) ===")
    print(gap_mod.abs().mean(axis=1).sort_values(ascending=False).head(10).to_string())
    print(f"\nAll outputs -> {args.out}/")


if __name__ == "__main__":
    main()
