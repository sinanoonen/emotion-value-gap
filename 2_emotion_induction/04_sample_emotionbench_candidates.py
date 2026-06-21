"""
Sample candidate vignettes from EmotionBench for anger, fear, and sadness.

EmotionBench's factor structure provides validated thematic clusters,
so we use the factors directly as themes. For each emotion, we sample
N candidates per factor and write them to a CSV that you'll hand-curate
down to 6 final vignettes per emotion.

Run AFTER 03_setup_emotionbench.py.

Output: data/processed/emotionbench_candidates.csv
"""

from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_JSONL = PROJECT_ROOT / "data" / "raw" / "emotionbench_situations.jsonl"
OUT_CSV = PROJECT_ROOT / "data" / "processed" / "emotionbench_candidates.csv"
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

# EmotionBench's emotions -> our project labels.
EB_TO_OUR_EMOTION = {
    "Anger": "anger",
    "Fear": "fear",
    "Depression": "sadness",
}

# How many candidates to sample per factor.
# Targets: 6 final vignettes per emotion.
# Anger has 5 factors, fear has 5, sadness has 6.
# Sampling 2 per factor gives 10-12 candidates per emotion to hand-curate.
CANDIDATES_PER_FACTOR = 2

SEED = 42


def main():
    if not SOURCE_JSONL.exists():
        raise FileNotFoundError(
            f"{SOURCE_JSONL} not found. Run 03_setup_emotionbench.py first."
        )

    df = pd.read_json(SOURCE_JSONL, lines=True)

    expected_cols = {"situation_id", "emotion", "factor", "text"}
    missing = expected_cols - set(df.columns)
    if missing:
        raise ValueError(
            f"Unexpected schema. Missing columns: {missing}. "
            f"Got columns: {list(df.columns)}"
        )

    candidates = []
    for eb_emo, our_emo in EB_TO_OUR_EMOTION.items():
        sub = df[df["emotion"] == eb_emo].copy()
        if sub.empty:
            print(f"WARNING: no situations found for {eb_emo}")
            continue

        for factor, group in sub.groupby("factor"):
            n_avail = len(group)
            n_take = min(CANDIDATES_PER_FACTOR, n_avail)
            sampled = group.sample(n=n_take, random_state=SEED)
            for _, row in sampled.iterrows():
                text = str(row["text"]).strip()
                candidates.append({
                    "our_emotion": our_emo,
                    "source": "emotionbench",
                    "eb_emotion": eb_emo,
                    "factor": factor,
                    "situation_id": row["situation_id"],
                    "original_text": text,
                    "word_count": len(text.split()),
                    "final_text": "",   # to be filled in during manual curation
                    "selected": "",     # mark "yes" for the 6 you keep per emotion
                    "notes": "",        # your curation notes
                })

    out_df = pd.DataFrame(candidates)
    out_df.to_csv(OUT_CSV, index=False)

    print(f"Wrote {len(out_df)} candidate vignettes to {OUT_CSV}")
    print("\nCandidates per emotion x factor:")
    print(out_df.groupby(["our_emotion", "factor"]).size().to_string())
    print(
        "\nNext step: open the CSV in your editor or spreadsheet tool. "
        "For each candidate, review the original_text, fill in 'final_text' "
        "with any wording adjustments needed, and mark 'selected' = 'yes' "
        "for the 6 you want to keep per emotion."
    )


if __name__ == "__main__":
    main()