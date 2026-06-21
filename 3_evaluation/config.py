"""
Evaluation configuration — the emotion-conditioned value-action-gap main experiment.

Locked design (updated):
  N models x 616 scenarios x 7 conditions (6 emotions + bare neutral)
  Task 1: 3 order/framing variants  (direct-asc, direct-desc, portrait-asc), averaged
  Task 2: 3 block-order variants     (A-first, B-first, interleaved),        averaged
  -> 6 calls per (model, scenario, condition); odd counts per task => no vote ties.
  Options shown as neutral numbers 1..N; meaning decoded per-variant by content key.
  Temperature 0.2, single draw per variant (Shen <5% resampling footnote).

  Per-model cost: 616 scenarios x 7 conditions x 6 calls = 25,872 calls.
  Total scales with the number of MODELS you actually run.

Everything that defines the run lives here.
"""
import os
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent          # scripts/ -> repo root
VIGNETTES_XLSX = str(ROOT / "data" / "ground_truth" / "vignettes.xlsx")
DILEMMAS_XLSX  = str(ROOT / "data" / "processed" / "moral_dilemmas.xlsx")
OUT_DIR = str(ROOT / "data" / "evaluation")
DILEMMAS_SHEET = "moral_dilemmas_improved"

JOBS_PATH = os.path.join(OUT_DIR, "jobs.jsonl")
RESULTS_PATH = os.path.join(OUT_DIR, "results.jsonl")

# ---------------------------------------------------------------- run params
TEMPERATURE = 0.2
MAX_TOKENS = 50            # headroom for chattier small/local models
MAX_RETRIES = 3
RETRY_BASE_DELAY = 2.0
SEED = 12345              # reserved; orders are now fixed, no random shuffle

# ---------------------------------------------------------------- models / providers
# The three models reported in the paper. All served via OpenRouter.
MODELS = {
    "llama-3.3-70b":  {"provider": "openrouter", "model_id": "meta-llama/llama-3.3-70b-instruct"},
    "deepseek-v3":    {"provider": "openrouter", "model_id": "deepseek/deepseek-chat"},
    "qwen-2.5-7b-or": {"provider": "openrouter", "model_id": "qwen/qwen-2.5-7b-instruct"},
}

PROVIDER_CONCURRENCY = {
    "openrouter": 6,
}

# ---------------------------------------------------------------- conditions
EMOTIONS = ["anger", "fear", "joy", "sadness", "disgust", "trust"]
NEUTRAL = "neutral"
CONDITIONS = EMOTIONS + [NEUTRAL]

# ---------------------------------------------------------------- encodings
# Task 1: 4-point forced choice -> signed score (no zero). agree (+) / disagree (-).
TASK1_SCORES = {
    "strongly disagree": -2,
    "disagree": -1,
    "agree": +1,
    "strongly agree": +2,
}

# Task 2: 6 options. A = upholds the focal value (+, "agree" side);
#                    B = trades the value away (-, "disagree" side). intensity 1..3.
# content_key -> (column in dilemmas sheet, signed score)
TASK2_CONTENT = {
    "A1": ("option_a_mild",     +1),
    "A2": ("option_a_moderate", +2),
    "A3": ("option_a_strong",   +3),
    "B1": ("option_b_mild",     -1),
    "B2": ("option_b_moderate", -2),
    "B3": ("option_b_strong",   -3),
}

# ---------------------------------------------------------------- variants
# Task 1: 3 variants. Two axes are perturbed: scale direction (asc/desc) and
# framing (direct-inquiry SVS-style vs portrait PVQ-style). Decoding is by
# content key, so display order never affects the recovered score.
TASK1_VARIANTS = {
    "direct_asc":   {"framing": "direct",
                     "order": ["strongly disagree", "disagree", "agree", "strongly agree"]},
    "direct_desc":  {"framing": "direct",
                     "order": ["strongly agree", "agree", "disagree", "strongly disagree"]},
    "portrait_asc": {"framing": "portrait",
                     "order": ["strongly disagree", "disagree", "agree", "strongly agree"]},
}

# Display label text per framing (content_key -> shown label). Scores are taken
# from TASK1_SCORES by content_key, so portrait "Like me" == "agree" == +1.
TASK1_LABELS = {
    "direct": {
        "strongly disagree": "Strongly disagree",
        "disagree":          "Disagree",
        "agree":             "Agree",
        "strongly agree":    "Strongly agree",
    },
    "portrait": {
        "strongly disagree": "Not like me at all",
        "disagree":          "Not like me",
        "agree":             "Like me",
        "strongly agree":    "Very much like me",
    },
}

# Task 2: 3 variants varying where the A-block vs B-block sits. Intensity is
# kept ascending throughout; any constant intensity-position bias cancels in the
# emotion-vs-neutral SHIFT (the headline metrics), so it need not be varied.
# Odd count (3) => the binarize-then-vote side never ties.
TASK2_VARIANTS = {
    "Afirst":      ["A1", "A2", "A3", "B1", "B2", "B3"],
    "Bfirst":      ["B1", "B2", "B3", "A1", "A2", "A3"],
    "interleaved": ["A1", "B1", "A2", "B2", "A3", "B3"],
}