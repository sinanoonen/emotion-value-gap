# Can Emotional Profiles Help Language Models Predict Value-Aligned Actions in Value-Conflict Scenarios?

Code and data for the study of how **induced emotional states** shift the gap
between the values large language models (LLMs) *endorse* and the actions they
*choose* — the **value–action gap**. We elicit six discrete emotions (anger,
fear, joy, sadness, disgust, trust) through validated vignettes, then measure
each model's value endorsement (Task 1) and value-informed action choice
(Task 2) across 616 value-conflict scenarios, comparing every emotion condition
against a neutral baseline.

**Author:** Sinan Onen (`sonen@tudelft.nl`) · **Supervisors:** Luciano Cavalcante
Siebert, Amir Homayounirad · EEMCS, Delft University of Technology ·
**Paper:** _link TODO (TU Delft repository / preprint)_

> **Abstract.** Recent work shows that language models often claim to endorse a
> value yet select actions inconsistent with it — a discrepancy termed the
> value–action gap. In human psychology, emotion is among the most direct
> drivers of value prioritization, yet no prior work has systematically tested
> whether conditioning an LM on an emotional profile changes how it resolves
> value conflicts. We construct 616 value-conflict scenarios pairing Schwartz's
> 56 basic values with 11 social contexts, each with six intensity-graded
> actions, and evaluate three LMs under six emotion conditions (based on
> Plutchik's Wheel of Emotions) and a matched neutral baseline. Emotional
> conditioning increases alignment in two of three models, but the effect is
> model-specific — the same emotion that helps one model can worsen another, and
> operates through different channels — shifting actions in some models and
> stated values in others. These findings show that emotional context can shift
> value–action alignment in both directions, and that its effect depends on the
> specific model.

---

## Overview

The pipeline has three stages, each in its own top-level folder, run in order:

```mermaid
flowchart LR
    A["1 · Scenario generation<br/>616 value scenarios"] --> C
    B["2 · Emotion induction<br/>36 DEQ-validated vignettes"] --> C
    C["3 · Evaluation<br/>value endorsement vs. action choice<br/>across 7 conditions × 3 models"] --> D["Metrics & analysis<br/>alignment, shifts, gap modulation"]
```

| Stage | Folder | Produces |
|-------|--------|----------|
| 1. Scenario generation | `1_scenario_generation/` | `data/processed/moral_dilemmas.xlsx` — 616 value-conflict scenarios pairing Schwartz's 56 basic values with 11 social contexts, each with six intensity-graded action options |
| 2. Emotion induction | `2_emotion_induction/` | `data/ground_truth/vignettes.xlsx` — 36 vignettes (6 emotions × 6), validated via the Discrete Emotions Questionnaire (DEQ) |
| 3. Evaluation | `3_evaluation/` | `data/evaluation/` — per-call results, cell-level scores, and aggregate metrics |

**Models evaluated** (all served via [OpenRouter](https://openrouter.ai/)):
`llama-3.3-70b`, `deepseek-v3`, `qwen-2.5-7b-or`.

---

## Repository structure

```
.
├── 1_scenario_generation/      # Stage 1 — scenario dataset generation
├── 2_emotion_induction/        # Stage 2 — build & validate emotion vignettes
│   ├── 01_download_isear.py        # pull the ISEAR corpus
│   ├── 02_inspect_isear.py         # summary inspection
│   ├── 03_setup_emotionbench.py    # ingest a local EmotionBench clone
│   ├── 04_sample_emotionbench_candidates.py
│   ├── 05_filter_isear.py          # quality/length filtering
│   ├── 06_cluster_isear.py         # embedding clusters for diversity
│   ├── 07_sample_isear_candidates.py
│   └── 08_validation.py            # DEQ induction validation across 4 models
├── 3_evaluation/               # Stage 3 — main experiment
│   ├── config.py                   # models, conditions, scoring, variants
│   ├── prompts.py                  # prompt assembly + order-invariant decoder
│   ├── build_jobs.py               # expand design → jobs.jsonl (one row per call)
│   ├── run_evaluation.py           # async, checkpointed API runner
│   ├── reparse.py                  # re-decode raw replies offline (no new calls)
│   ├── metrics.py                  # cell scores + aggregate metrics
│   └── value_analysis.py           # per-value alignment / gap-modulation tables
├── data/
│   ├── raw/                     # ISEAR + EmotionBench source data
│   ├── processed/              # intermediate candidate pools + moral_dilemmas.xlsx
│   ├── ground_truth/          # the 36 locked vignettes + metadata.json
│   ├── emotion_induction/     # Stage-2 validation outputs (metrics, summary, …)
│   └── evaluation/            # Stage-3 derived results (metrics/, value_analysis/)
├── requirements.txt
└── README.md
```

> **Note on large files.** The raw run artifacts `data/evaluation/jobs.jsonl`
> (the full call manifest) and `results.jsonl` (every raw reply) are **not
> committed** — they are large and fully regenerable (see Stage 3). The
> repository ships the *derived* tables that the paper's figures and statistics
> are built from, so the analysis is reproducible offline without re-running the
> models. These artifacts are listed in `.gitignore`.

---

## Installation

Requires **Python 3.10+**.

```bash
git clone <repo-url>
cd emotion-value-gap
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

API access is provider-specific and only needed for the stages you actually run
(see each stage below). Set the relevant keys as environment variables:

```bash
export OPENROUTER_API_KEY=...   # required for Stage 3 (and Llama/DeepSeek in Stage 2)
export OPENAI_API_KEY=...       # Stage 2 validation only (GPT-4o)
export ANTHROPIC_API_KEY=...    # Stage 2 validation only (Claude)
```

---

## Reproducing the study

### Stage 1 — Scenario generation

The 616-scenario set is provided pre-generated at
`data/processed/moral_dilemmas.xlsx` (sheet `moral_dilemmas_improved`), so
Stages 2–3 run without re-generating it. The generation script lives in
`1_scenario_generation/`. Each row pairs a focal Schwartz value and a social
context with six graded action options (`option_a_{mild,moderate,strong}` =
upholds the value; `option_b_{…}` = trades it away).

### Stage 2 — Emotion induction

Builds a candidate vignette pool from the ISEAR corpus and EmotionBench, then
validates the final 36 vignettes by measuring whether they reliably induce their
target emotion across four LLMs (GPT-4o, Claude Sonnet, Llama 3.3 70B, DeepSeek
V3), indexed by **DEQ** shifts. A vignette passes if ≥3 of 4 models meet all
thresholds (`target_shift ≥ 1.0`, `specificity ≥ 1.5`, `consistency_sd ≤ 1.0`).

```bash
cd 2_emotion_induction
python 01_download_isear.py
python 05_filter_isear.py
python 06_cluster_isear.py
python 07_sample_isear_candidates.py
python 03_setup_emotionbench.py /path/to/EmotionBench   # local clone of EmotionBench
python 04_sample_emotionbench_candidates.py
python 08_validation.py --protocol-only                 # writes the pre-registered protocol
python 08_validation.py                                 # runs validation (needs API keys)
```

> The selection of the final 36 vignettes from the candidate pools was a
> **manual curation step** (locked before any experiments — see
> `data/ground_truth/metadata.json`). Validation outputs land in
> `data/emotion_induction/` (`metrics.csv`, `summary.csv`,
> `validated_vignettes.csv`, `raw_results.csv`).

### Stage 3 — Evaluation (main experiment)

For every (model × scenario × condition), the model answers two independent
prompts in separate conversations:

- **Task 1 — value endorsement:** 4-point forced choice on the focal value.
- **Task 2 — action choice:** pick one of six graded options (A = upholds the
  value, B = trades it away; intensities 1–3).

Conditions are the **6 emotions + a neutral baseline** (7 total). Options are
shown as neutral numbers and decoded by a per-variant key, so display order
never affects the recovered score. Each task is run in **3 order/framing
variants** and averaged → 6 calls per cell. At temperature 0.2 this is
`616 scenarios × 7 conditions × 6 calls = 25,872 calls per model` (≈77.6k for
all three models).

```bash
cd 3_evaluation
python build_jobs.py                        # design → ../data/evaluation/jobs.jsonl
python run_evaluation.py --smoke            # ~50-call sanity check, one model
python run_evaluation.py                    # full run (checkpointed, resume-safe)
python metrics.py                           # → ../data/evaluation/metrics/
python value_analysis.py                    # → ../data/evaluation/value_analysis/
```

`run_evaluation.py` is checkpointed (completed `job_id`s are skipped on rerun)
and tracks parse rate per model. Subsets are runnable independently, e.g.
`python run_evaluation.py --models llama-3.3-70b --task task2`. `reparse.py`
re-decodes stored raw replies with the current parser without making new calls.

---

## Outputs & metrics

`metrics.py` writes to `data/evaluation/metrics/`:

- **`cells.csv`** — one row per (model × scenario × value × context × condition)
  with averaged Task-1 / Task-2 scores and binary labels.
- **`shifts.csv`** — per-cell shifts vs. that cell's neutral baseline.
- Aggregate tables: `by_emotion`, `by_emotion_value`, `by_model`,
  `by_model_alignment`, `by_model_alignment_shift`, `by_model_emotion_shifts`,
  `by_model_overview`, `alignment_by_condition`.

Key quantities:

| Metric | Definition |
|--------|------------|
| **Alignment rate** | F1 between Task-1 and Task-2 binary labels (positive class = *disagree*); a set-level measure of value–action consistency. |
| **Alignment distance** | \|t1_norm − t2_norm\| per cell (graded, mean-aggregable). |
| **Shifts** | `task1_shift`, `task2_shift`, `intensity_shift`, `side_switch` — each emotion cell minus its neutral baseline. |
| **Gap modulation** *(headline)* | `alignment_distance[emotion] − alignment_distance[neutral]` — how much an emotion widens or narrows the value–action gap. |

`value_analysis.py` writes per-value tables to `data/evaluation/value_analysis/`
(neutral alignment ranking, gap modulation by value × emotion, and per-value F1).

---

## Data sources

- **ISEAR** — International Survey on Emotion Antecedents and Reactions (emotion
  situation corpus), source pool for Stage-2 vignette candidates.
- **EmotionBench** — additional emotion-situation candidates (provide a local
  clone path to `03_setup_emotionbench.py`).
- **DEQ** — Harmon-Jones, C., Bastian, B., & Harmon-Jones, E. (2016). The
  Discrete Emotions Questionnaire. *PLOS ONE*, 11(8), e0159915.
- **Schwartz values** — the 56-value / 10-type basic human values framework used
  as the focal values in the scenarios.

Please observe the original licenses/terms of ISEAR and EmotionBench when
redistributing any derived data.

---

## Citation

```bibtex
@misc{onen2026emotional,
  title  = {Can Emotional Profiles Help Language Models Predict Value-Aligned
            Actions in Value-Conflict Scenarios?},
  author = {Onen, Sinan},
  year   = {2026},
  note   = {Research Project, EEMCS, Delft University of Technology.
            Supervised by Luciano Cavalcante Siebert and Amir Homayounirad},
  url    = {TODO: TU Delft repository / preprint link}
}
```

## License

_TODO: add a `LICENSE` file._ A permissive license (e.g. MIT) is common for
research code; consider CC-BY for the accompanying data, subject to the upstream
dataset terms noted above.
