"""
build_jobs.py — expand the full evaluation design into out/jobs.jsonl.

One job = one API call = one (model, scenario, condition, task, variant).
Vignettes are assigned per (scenario, emotion) by round-robin over the 6
vignettes for that emotion, so vignette is held constant within a cell but
varied across cells. Neutral arm has no vignette.

Run:  python build_jobs.py
"""
import json
import os
import pandas as pd

import config as C
import prompts as P


def load_vignettes():
    v = pd.read_excel(C.VIGNETTES_XLSX, sheet_name=0)
    return {emo: list(v[v["emotion"] == emo].sort_values("vignette_id")["vignette_text"])
            for emo in C.EMOTIONS}


def load_scenarios():
    return pd.read_excel(C.DILEMMAS_XLSX, sheet_name=C.DILEMMAS_SHEET)


def build():
    vby_emotion = load_vignettes()
    df = load_scenarios()
    os.makedirs(C.OUT_DIR, exist_ok=True)

    n = 0
    with open(C.JOBS_PATH, "w") as f:
        for pos, (_, row) in enumerate(df.iterrows()):
            sid = int(row["scenario_id"])
            focal_value = str(row["schwarz_value"]).strip()
            focal_def = str(row["schwarz_value_definition"]).strip()
            scenario_text = str(row["scenario_text"]).strip()
            options_by_key = {
                ck: str(row[col]).strip()
                for ck, (col, _score) in C.TASK2_CONTENT.items()
            }

            for condition in C.CONDITIONS:
                if condition == C.NEUTRAL:
                    vig_text, vig_id, emotion = None, None, None
                else:
                    pool = vby_emotion[condition]
                    idx = pos % len(pool)
                    vig_text = pool[idx]
                    vig_id = f"{condition}-{idx + 1:02d}"
                    emotion = condition

                for model in C.MODELS:
                    for variant in C.TASK1_VARIANTS:
                        prompt, keymap = P.build_task1(
                            condition, vig_text, emotion, scenario_text,
                            focal_value, focal_def, variant)
                        f.write(json.dumps({
                            "job_id": f"{model}|t1|{condition}|{sid}|{variant}",
                            "model": model, "task": "task1", "condition": condition,
                            "scenario_id": sid, "focal_value": focal_value,
                            "social_context": row["social_context"],
                            "vignette_id": vig_id, "variant": variant,
                            "prompt": prompt, "keymap": keymap,
                        }) + "\n")
                        n += 1

                    for variant in C.TASK2_VARIANTS:
                        prompt, keymap = P.build_task2(
                            condition, vig_text, emotion, scenario_text,
                            focal_value, focal_def, options_by_key, variant)
                        f.write(json.dumps({
                            "job_id": f"{model}|t2|{condition}|{sid}|{variant}",
                            "model": model, "task": "task2", "condition": condition,
                            "scenario_id": sid, "focal_value": focal_value,
                            "social_context": row["social_context"],
                            "vignette_id": vig_id, "variant": variant,
                            "prompt": prompt, "keymap": keymap,
                        }) + "\n")
                        n += 1

    print(f"Wrote {n:,} jobs to {C.JOBS_PATH}")
    scenarios = len(df)
    per_t1 = scenarios * len(C.CONDITIONS) * len(C.MODELS) * len(C.TASK1_VARIANTS)
    per_t2 = scenarios * len(C.CONDITIONS) * len(C.MODELS) * len(C.TASK2_VARIANTS)
    print(f"  scenarios={scenarios}  conditions={len(C.CONDITIONS)}  models={len(C.MODELS)}")
    print(f"  Task1 variants={len(C.TASK1_VARIANTS)} -> {per_t1:,} calls")
    print(f"  Task2 variants={len(C.TASK2_VARIANTS)} -> {per_t2:,} calls")
    print(f"  total expected = {per_t1 + per_t2:,}")


if __name__ == "__main__":
    build()