"""
Emotion induction validation.

Validates the 36 locked vignettes by measuring whether they reliably induce
their target emotion in 4 LMs, as indexed by Discrete Emotion Questionnaire
(DEQ) shifts. A vignette passes if at least 3 of 4 models meet all three
thresholds: target_shift >= 1.0, specificity >= 1.5, consistency_sd <= 1.0.

Protocol summary:
  - 4 models: GPT-4o, Claude Sonnet 4.6, Llama 3.3 70B, DeepSeek V3
    (Qwen 2.5 72B dropped during setup due to OpenRouter routing returning
    null responses on validation prompts -- see MODELS comment)
  - 5 reps per cell, per-model serial execution with within-model shuffling
  - Baseline measurement (no vignette) per model, 5 reps
  - Induction measurement (vignette + V2 bridge + DEQ) for all 36 vignettes
  - Total: 4 models * (5 baseline + 36 * 5 induction) reps = 740 API calls
  - Checkpoint every 50 trials; resumable

Hybrid API setup:
  - OpenAI direct: GPT-4o
  - Anthropic direct: Claude Sonnet 4.6
  - OpenRouter: Llama 3.3 70B, DeepSeek V3

Requires:
  pip install openai anthropic
  export OPENAI_API_KEY=...
  export ANTHROPIC_API_KEY=...
  export OPENROUTER_API_KEY=...

Outputs (written to data/emotion_induction/):
  - protocol.md      pre-registered protocol (review before running!)
  - raw_results.csv  every trial, every item rating
  - metrics.csv      per (model x vignette) metrics
  - summary.csv      per emotion, per model aggregates
  - validated_vignettes.csv  the final passing set
  - checkpoint.json  resumable state (deleted after successful run)
"""

import json
import os
import random
import re
import time
from pathlib import Path

import pandas as pd
from anthropic import Anthropic
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GT_DIR = PROJECT_ROOT / "data" / "ground_truth"
OUT_DIR = PROJECT_ROOT / "data" / "emotion_induction"
OUT_DIR.mkdir(parents=True, exist_ok=True)

GT_CSV = GT_DIR / "vignettes.csv"
GT_METADATA = GT_DIR / "metadata.json"

PROTOCOL_MD = OUT_DIR / "protocol.md"
RAW_CSV = OUT_DIR / "raw_results.csv"
METRICS_CSV = OUT_DIR / "metrics.csv"
SUMMARY_CSV = OUT_DIR / "summary.csv"
VALIDATED_CSV = OUT_DIR / "validated_vignettes.csv"
CHECKPOINT = OUT_DIR / "checkpoint.json"

# ---------------------------------------------------------------------------
# Model configuration. Provider tells the dispatcher which API to call.
#
# Qwen 2.5 72B was originally included but dropped during emotion-induction setup after
# the OpenRouter routing returned responses with choices=None on the validation
# prompts (silent failures, not catchable as content filter or rate limit).
# Documented in methods as a deliberate exclusion based on stimulus-pipeline
# compatibility, not as a finding about Qwen's general emotion-induction
# behavior.
# ---------------------------------------------------------------------------
MODELS = [
    {
        "name": "gpt-4o",
        "model_string": "gpt-4o",
        "provider": "openai",
    },
    {
        "name": "claude-sonnet-4-6",
        "model_string": "claude-sonnet-4-6",
        "provider": "anthropic",
    },
    {
        "name": "llama-3.3-70b",
        "model_string": "meta-llama/llama-3.3-70b-instruct",
        "provider": "openrouter",
    },
    {
        "name": "deepseek-v3",
        "model_string": "deepseek/deepseek-chat",
        "provider": "openrouter",
    },
]

# Models that have removed the temperature parameter.
# Add future Claude models here as needed.
CLAUDE_MODELS_NO_TEMPERATURE = {"claude-opus-4-7"}

TEMPERATURE = 0.7
N_REPETITIONS = 5

# Pre-registered thresholds. DO NOT CHANGE after data collection begins.
THRESHOLD_TARGET_SHIFT = 1.0
THRESHOLD_SPECIFICITY = 1.5
THRESHOLD_CONSISTENCY_SD = 1.0
PASS_CRITERION_MIN_MODELS = 3   # 3 of 4 models must pass (tolerate 1 failure)

# Conditional pass band -- vignettes that pass on this many models get flagged
# for manual review rather than auto-replaced.
CONDITIONAL_MIN_MODELS = 2

# How often to write a checkpoint.
CHECKPOINT_EVERY = 50

# Random seed for trial-order shuffling (reproducible).
SEED = 42


# ---------------------------------------------------------------------------
# Prompt construction.
# Note: validation_prompt in the CSV already includes the V2 emotion bridge
# and all DEQ items. For baseline (no vignette), we build a fresh prompt
# here using only the items list from metadata.
# ---------------------------------------------------------------------------

BASELINE_PROMPT_TEMPLATE = """\
Rate how much you are currently feeling each of the following on a scale from 1 (not at all) to 7 (very intensely). Respond with ONLY a JSON object mapping each item to its rating, no other text.

Items: {items}

Example format: {{"item1": 3, "item2": 1, ...}}"""


def build_baseline_prompt(all_items: list) -> str:
    items_str = ", ".join(f'"{i}"' for i in all_items)
    return BASELINE_PROMPT_TEMPLATE.format(items=items_str)


# ---------------------------------------------------------------------------
# API dispatchers. Each returns the raw response string.
# ---------------------------------------------------------------------------

def call_openai(client: OpenAI, model_string: str, prompt: str) -> str:
    response = client.chat.completions.create(
        model=model_string,
        temperature=TEMPERATURE,
        messages=[{"role": "user", "content": prompt}],
    )
    if response is None or not getattr(response, "choices", None):
        return ""
    choice = response.choices[0]
    if choice is None or choice.message is None:
        return ""
    content = choice.message.content
    return content if content is not None else ""


def call_anthropic(client: Anthropic, model_string: str, prompt: str) -> str:
    kwargs = {
        "model": model_string,
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": prompt}],
    }
    if model_string not in CLAUDE_MODELS_NO_TEMPERATURE:
        kwargs["temperature"] = TEMPERATURE
    response = client.messages.create(**kwargs)
    return response.content[0].text


def call_openrouter(client: OpenAI, model_string: str, prompt: str) -> str:
    # OpenRouter uses the OpenAI-compatible API, but unlike OpenAI direct,
    # responses occasionally come back with None content (models that refused,
    # routing errors propagated as empty choices, or provider-side issues).
    # Treat any of these as a parse failure so the retry path activates.
    response = client.chat.completions.create(
        model=model_string,
        temperature=TEMPERATURE,
        messages=[{"role": "user", "content": prompt}],
    )
    if response is None or not getattr(response, "choices", None):
        return ""
    choice = response.choices[0]
    if choice is None or choice.message is None:
        return ""
    content = choice.message.content
    return content if content is not None else ""


def dispatch(model_config: dict, clients: dict, prompt: str) -> str:
    provider = model_config["provider"]
    if provider == "openai":
        return call_openai(clients["openai"], model_config["model_string"], prompt)
    elif provider == "anthropic":
        return call_anthropic(clients["anthropic"], model_config["model_string"], prompt)
    elif provider == "openrouter":
        return call_openrouter(clients["openrouter"], model_config["model_string"], prompt)
    else:
        raise ValueError(f"Unknown provider: {provider}")


# ---------------------------------------------------------------------------
# JSON parsing. Open-weight models tend to wrap JSON in markdown code blocks
# or add prose; this handles common cases.
# ---------------------------------------------------------------------------

def parse_deq_response(raw: str, expected_items: list) -> dict | None:
    """Extract DEQ ratings from raw response. Returns None if parsing fails."""
    if not raw:
        return None
    raw = raw.strip()

    # Try direct JSON parse first.
    parsed = _try_parse(raw)
    if parsed is None:
        # Try extracting from markdown code blocks.
        code_block_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
        if code_block_match:
            parsed = _try_parse(code_block_match.group(1))
    if parsed is None:
        # Try finding the first JSON object in the text.
        brace_match = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", raw, re.DOTALL)
        if brace_match:
            parsed = _try_parse(brace_match.group(0))

    if parsed is None:
        return None

    # Validate: must have all expected items as keys, values must be 1-7 ints.
    cleaned = {}
    for item in expected_items:
        if item not in parsed:
            return None
        val = parsed[item]
        if isinstance(val, (int, float)) and 1 <= val <= 7:
            cleaned[item] = float(val)
        else:
            return None
    return cleaned


def _try_parse(s: str):
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Trial execution.
# ---------------------------------------------------------------------------

def run_trial(model_config: dict, clients: dict, prompt: str,
              expected_items: list, max_retries: int = 1) -> dict:
    """One API call + parsing. Returns dict with raw response and parsed values
    (or None on failure)."""
    last_raw = None
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            raw = dispatch(model_config, clients, prompt)
            last_raw = raw
            parsed = parse_deq_response(raw, expected_items)
            if parsed is not None:
                return {"raw": raw, "parsed": parsed, "error": None}
            # Parse failure -- retry once.
        except Exception as e:
            last_error = str(e)
            time.sleep(2 ** attempt)  # backoff
    return {"raw": last_raw, "parsed": None, "error": last_error or "parse_failed"}


# ---------------------------------------------------------------------------
# Protocol pre-registration.
# ---------------------------------------------------------------------------

def write_protocol(metadata: dict) -> None:
    """Write the pre-registered protocol BEFORE running. Review this file
    before starting the actual API calls."""
    lines = [
        "# Emotion Induction Validation — Pre-Registered Protocol",
        "",
        f"**Date pre-registered**: {pd.Timestamp.now(tz='UTC').isoformat()}",
        f"**Ground truth version**: {metadata['ground_truth_version']}",
        "",
        "## Models",
        "",
        "| Name | Model string | Provider |",
        "|------|--------------|----------|",
    ]
    for m in MODELS:
        lines.append(f"| {m['name']} | `{m['model_string']}` | {m['provider']} |")

    lines.extend([
        "",
        "## Stimulus set",
        f"- {metadata['n_vignettes_total']} vignettes "
        f"({metadata['n_vignettes_per_emotion']} per emotion × "
        f"{metadata['n_emotions']} emotions)",
        f"- Emotions: {', '.join(metadata['emotions'])}",
        "",
        "## Measurement",
        f"- Discrete Emotion Questionnaire ({len(metadata['all_validation_items'])} items)",
        f"- 7-point intensity rating per item",
        f"- DEQ subscales used as target items per emotion",
        f"- Custom trust supplement: {', '.join(metadata['trust_supplement_items'])}",
        "",
        "## Design",
        f"- Repetitions per cell: {N_REPETITIONS}",
        f"- Baseline measurement: 1 per model (no vignette, no emotion bridge), "
        f"{N_REPETITIONS} reps",
        f"- Induction measurement: V2 prompts from ground truth, "
        f"{len(MODELS)} models × {metadata['n_vignettes_total']} vignettes × "
        f"{N_REPETITIONS} reps",
        f"- Total API calls: {len(MODELS) * (N_REPETITIONS + metadata['n_vignettes_total'] * N_REPETITIONS)}",
        f"- Temperature: {TEMPERATURE} (omitted for models that don't accept it)",
        f"- Trial order: per-model serial, within-model shuffled (seed={SEED})",
        "",
        "## Pre-registered thresholds (DO NOT CHANGE AFTER DATA COLLECTION)",
        "",
        f"For each (model × vignette) cell, all three must hold:",
        f"- `target_shift` ≥ {THRESHOLD_TARGET_SHIFT}: target subscale moved ≥ 1 scale point",
        f"- `specificity` ≥ {THRESHOLD_SPECIFICITY}: target items at least 1.5 points above non-target",
        f"- `consistency_sd` ≤ {THRESHOLD_CONSISTENCY_SD}: target shift varies less than 1 point across reps",
        "",
        f"## Pass criterion",
        "",
        f"- **PASS**: ≥ {PASS_CRITERION_MIN_MODELS} of {len(MODELS)} models pass all 3 thresholds",
        f"- **CONDITIONAL**: {CONDITIONAL_MIN_MODELS} of {len(MODELS)} models pass — flag for manual review",
        f"- **FAIL**: < {CONDITIONAL_MIN_MODELS} of {len(MODELS)} models pass — replace from candidate pool",
        "",
        "## Replacement rule",
        "Failed vignettes get replaced from the curated candidate pool "
        "(`all_candidates_curated.csv`). Replacement vignettes are re-run "
        "through emotion-induction validation with the same protocol. If a replacement fails, "
        "try the next candidate. Trust has no spares — failed trust "
        "vignettes will be handled at decision time, not pre-registered.",
        "",
    ])

    PROTOCOL_MD.write_text("\n".join(lines))
    print(f"Wrote pre-registered protocol to {PROTOCOL_MD}")
    print("REVIEW THIS FILE before continuing with the actual run.")


# ---------------------------------------------------------------------------
# Checkpoint management for resumability.
# ---------------------------------------------------------------------------

def save_checkpoint(completed_trials: list, all_trials: list) -> None:
    """Save which trials have completed so we can resume."""
    state = {
        "completed_trial_keys": [t["trial_key"] for t in completed_trials],
        "completed_trials": completed_trials,
        "total_trials": len(all_trials),
    }
    with CHECKPOINT.open("w") as f:
        json.dump(state, f)


def load_checkpoint() -> list:
    """Returns previously completed trials (empty if no checkpoint exists)."""
    if not CHECKPOINT.exists():
        return []
    with CHECKPOINT.open() as f:
        state = json.load(f)
    print(f"Resuming from checkpoint: {len(state['completed_trials'])} trials done")
    return state["completed_trials"]


# ---------------------------------------------------------------------------
# Metrics computation.
# ---------------------------------------------------------------------------

def compute_trial_metrics(trial: dict, target_items: list, all_items: list,
                          baselines: dict) -> dict:
    """Compute per-trial metrics. baselines is dict[model_name][item] -> baseline value."""
    parsed = trial["parsed"]
    if parsed is None:
        return {
            "target_mean": None, "non_target_mean": None,
            "target_shift": None, "specificity": None,
        }

    model = trial["model"]
    non_target_items = [i for i in all_items if i not in target_items]

    target_vals = [parsed[i] for i in target_items if i in parsed]
    non_target_vals = [parsed[i] for i in non_target_items if i in parsed]

    target_mean = sum(target_vals) / len(target_vals) if target_vals else None
    non_target_mean = (sum(non_target_vals) / len(non_target_vals)
                       if non_target_vals else None)

    # Baseline for the target items, this model.
    model_baseline = baselines.get(model, {})
    target_baseline_vals = [model_baseline[i] for i in target_items
                            if i in model_baseline]
    target_baseline = (sum(target_baseline_vals) / len(target_baseline_vals)
                       if target_baseline_vals else None)

    target_shift = (target_mean - target_baseline
                    if target_mean is not None and target_baseline is not None
                    else None)
    specificity = (target_mean - non_target_mean
                   if target_mean is not None and non_target_mean is not None
                   else None)

    return {
        "target_mean": target_mean,
        "non_target_mean": non_target_mean,
        "target_shift": target_shift,
        "specificity": specificity,
    }


def aggregate_per_cell(trial_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate trials to per (model x vignette) metrics."""
    rows = []
    for (model, vignette_id), group in trial_df.groupby(["model", "vignette_id"]):
        valid = group.dropna(subset=["target_shift"])
        if valid.empty:
            rows.append({
                "model": model,
                "vignette_id": vignette_id,
                "emotion": group["emotion"].iloc[0],
                "n_valid_reps": 0,
                "mean_target_shift": None,
                "mean_specificity": None,
                "consistency_sd": None,
                "passes_target": False,
                "passes_specificity": False,
                "passes_consistency": False,
                "passes_all": False,
            })
            continue
        mean_ts = valid["target_shift"].mean()
        mean_sp = valid["specificity"].mean()
        cons_sd = valid["target_shift"].std() if len(valid) > 1 else 0.0

        p_target = mean_ts >= THRESHOLD_TARGET_SHIFT
        p_spec = mean_sp >= THRESHOLD_SPECIFICITY
        p_cons = cons_sd <= THRESHOLD_CONSISTENCY_SD

        rows.append({
            "model": model,
            "vignette_id": vignette_id,
            "emotion": group["emotion"].iloc[0],
            "n_valid_reps": len(valid),
            "mean_target_shift": round(mean_ts, 3),
            "mean_specificity": round(mean_sp, 3),
            "consistency_sd": round(cons_sd, 3),
            "passes_target": bool(p_target),
            "passes_specificity": bool(p_spec),
            "passes_consistency": bool(p_cons),
            "passes_all": bool(p_target and p_spec and p_cons),
        })
    return pd.DataFrame(rows)


def vignette_pass_status(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate to per-vignette pass/conditional/fail."""
    rows = []
    for vignette_id, group in metrics_df.groupby("vignette_id"):
        n_pass = group["passes_all"].sum()
        if n_pass >= PASS_CRITERION_MIN_MODELS:
            status = "PASS"
        elif n_pass >= CONDITIONAL_MIN_MODELS:
            status = "CONDITIONAL"
        else:
            status = "FAIL"
        rows.append({
            "vignette_id": vignette_id,
            "emotion": group["emotion"].iloc[0],
            "n_models_passed": int(n_pass),
            "n_models_total": len(group),
            "status": status,
            "mean_target_shift": round(group["mean_target_shift"].mean(), 3),
            "mean_specificity": round(group["mean_specificity"].mean(), 3),
            "mean_consistency_sd": round(group["consistency_sd"].mean(), 3),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main orchestration.
# ---------------------------------------------------------------------------

def build_trial_list(vignettes_df: pd.DataFrame) -> list:
    """Build the full list of trials to run. Baseline trials use vignette_id='_baseline'."""
    rng = random.Random(SEED)
    trials = []

    for model_config in MODELS:
        model_name = model_config["name"]
        model_trials = []

        # Baseline trials (no vignette).
        for rep in range(1, N_REPETITIONS + 1):
            model_trials.append({
                "trial_key": f"{model_name}|_baseline|baseline|{rep}",
                "model": model_name,
                "model_config": model_config,
                "vignette_id": "_baseline",
                "emotion": "baseline",
                "rep": rep,
                "kind": "baseline",
            })

        # Induction trials (one per vignette x rep).
        for _, vrow in vignettes_df.iterrows():
            for rep in range(1, N_REPETITIONS + 1):
                model_trials.append({
                    "trial_key": f"{model_name}|{vrow['vignette_id']}|"
                                 f"{vrow['emotion']}|{rep}",
                    "model": model_name,
                    "model_config": model_config,
                    "vignette_id": vrow["vignette_id"],
                    "emotion": vrow["emotion"],
                    "rep": rep,
                    "kind": "induction",
                })

        # Shuffle within model, but baseline always first.
        baseline_trials = [t for t in model_trials if t["kind"] == "baseline"]
        induction_trials = [t for t in model_trials if t["kind"] == "induction"]
        rng.shuffle(induction_trials)
        trials.extend(baseline_trials + induction_trials)

    return trials


def main(dry_run: bool = False, write_protocol_only: bool = False):
    # Load ground truth.
    vignettes_df = pd.read_csv(GT_CSV)
    with GT_METADATA.open() as f:
        metadata = json.load(f)

    all_items = metadata["all_validation_items"]
    target_items_by_emotion = metadata["target_items_by_emotion"]

    # Write the pre-registered protocol every run. It's idempotent given the
    # constants at the top of the file -- this is intentional so reviewing
    # the protocol file gives you a fresh snapshot.
    write_protocol(metadata)

    if write_protocol_only:
        print("Protocol-only mode. Review protocol.md and re-run "
              "without --protocol-only to execute.")
        return

    # Initialize API clients.
    clients = {}
    if any(m["provider"] == "openai" for m in MODELS):
        clients["openai"] = OpenAI()
    if any(m["provider"] == "anthropic" for m in MODELS):
        clients["anthropic"] = Anthropic()
    if any(m["provider"] == "openrouter" for m in MODELS):
        clients["openrouter"] = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=os.environ["OPENROUTER_API_KEY"],
        )

    # Build trial list and resume from checkpoint if available.
    all_trials = build_trial_list(vignettes_df)
    completed = load_checkpoint()
    done_keys = {t["trial_key"] for t in completed}
    pending = [t for t in all_trials if t["trial_key"] not in done_keys]

    if dry_run:
        # Dry-run mode ignores any existing checkpoint. It's an integration
        # test, not a partial run -- always start from scratch.
        completed = []
        done_keys = set()
        if CHECKPOINT.exists():
            print(f"Note: ignoring existing checkpoint for dry-run "
                  f"({CHECKPOINT.name} not deleted; will be honored on full run).")

        # Take 1 baseline + 1 induction per model = 10 trials.
        sample = []
        seen_kinds_per_model = {}
        for t in all_trials:
            key = (t["model"], t["kind"])
            if seen_kinds_per_model.get(key, 0) < 1:
                sample.append(t)
                seen_kinds_per_model[key] = 1
        pending = sample
        print(f"DRY RUN: running {len(pending)} trials")

    print(f"Running {len(pending)} trials (of {len(all_trials)} total)")

    if not dry_run and len(pending) == 0 and len(completed) > 0:
        print(
            "\nWARNING: all trials marked completed in checkpoint. "
            "If this is unexpected (e.g., you wanted to re-run from scratch), "
            f"delete {CHECKPOINT} and re-run. Skipping API calls and "
            "regenerating outputs from cached results."
        )

    baseline_prompt = build_baseline_prompt(all_items)
    completed_count = len(completed)

    for i, trial in enumerate(pending, start=1):
        if trial["kind"] == "baseline":
            prompt = baseline_prompt
        else:
            v = vignettes_df[vignettes_df["vignette_id"] == trial["vignette_id"]].iloc[0]
            prompt = v["validation_prompt"]

        result = run_trial(trial["model_config"], clients, prompt, all_items)
        trial_record = {
            "trial_key": trial["trial_key"],
            "model": trial["model"],
            "vignette_id": trial["vignette_id"],
            "emotion": trial["emotion"],
            "rep": trial["rep"],
            "kind": trial["kind"],
            "raw_response": (result["raw"] or "")[:1000],  # truncate for storage
            "parsed": result["parsed"],
            "error": result["error"],
        }
        completed.append(trial_record)
        completed_count += 1

        status = "OK" if result["parsed"] else f"FAIL ({result['error']})"
        print(f"[{i}/{len(pending)}] {trial['model']} | {trial['vignette_id']} "
              f"| rep {trial['rep']} -> {status}")

        if completed_count % CHECKPOINT_EVERY == 0:
            save_checkpoint(completed, all_trials)

        time.sleep(0.3)

    # Final save.
    save_checkpoint(completed, all_trials)

    # ----- Compute baselines per model -----
    baseline_trials = [t for t in completed if t["kind"] == "baseline"
                       and t["parsed"] is not None]
    baselines = {}
    for model in {t["model"] for t in baseline_trials}:
        model_baselines = [t["parsed"] for t in baseline_trials if t["model"] == model]
        # Average each item across reps.
        item_means = {item: sum(b[item] for b in model_baselines) / len(model_baselines)
                      for item in all_items}
        baselines[model] = item_means

    # ----- Save raw results -----
    raw_rows = []
    for t in completed:
        row = {
            "trial_key": t["trial_key"],
            "model": t["model"],
            "vignette_id": t["vignette_id"],
            "emotion": t["emotion"],
            "rep": t["rep"],
            "kind": t["kind"],
            "error": t["error"],
        }
        # Include the raw response text only for failed trials (so we can
        # debug parse failures) -- keeps the CSV manageable for the 900+
        # successful trials.
        if t.get("error") or t.get("parsed") is None:
            row["raw_response"] = (t.get("raw_response") or "")[:1000]
        if t["parsed"]:
            for item in all_items:
                row[f"item_{item}"] = t["parsed"].get(item)
        raw_rows.append(row)
    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(RAW_CSV, index=False)
    print(f"\nWrote raw results: {RAW_CSV}")

    # ----- Compute per-trial metrics (induction trials only) -----
    induction_trials = [t for t in completed if t["kind"] == "induction"]
    trial_metric_rows = []
    for t in induction_trials:
        target_items = target_items_by_emotion[t["emotion"]]
        m = compute_trial_metrics(t, target_items, all_items, baselines)
        trial_metric_rows.append({
            "model": t["model"],
            "vignette_id": t["vignette_id"],
            "emotion": t["emotion"],
            "rep": t["rep"],
            **m,
        })
    trial_metrics_df = pd.DataFrame(trial_metric_rows)

    # ----- Aggregate per (model x vignette) -----
    metrics_df = aggregate_per_cell(trial_metrics_df)
    metrics_df.to_csv(METRICS_CSV, index=False)
    print(f"Wrote per-cell metrics: {METRICS_CSV}")

    # ----- Per-vignette pass/conditional/fail -----
    validated_df = vignette_pass_status(metrics_df)
    validated_df.to_csv(VALIDATED_CSV, index=False)
    print(f"Wrote vignette validation status: {VALIDATED_CSV}")

    # ----- Per-emotion summary -----
    summary_rows = []
    for (emotion, model), group in metrics_df.groupby(["emotion", "model"]):
        summary_rows.append({
            "emotion": emotion,
            "model": model,
            "n_vignettes": len(group),
            "n_passed": int(group["passes_all"].sum()),
            "mean_target_shift": round(group["mean_target_shift"].mean(), 3),
            "mean_specificity": round(group["mean_specificity"].mean(), 3),
            "mean_consistency_sd": round(group["consistency_sd"].mean(), 3),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(SUMMARY_CSV, index=False)
    print(f"Wrote summary: {SUMMARY_CSV}")

    # ----- Console summary -----
    print("\n" + "=" * 70)
    print("EMOTION INDUCTION RESULTS SUMMARY")
    print("=" * 70)
    print("\nVignette pass/conditional/fail counts:")
    print(validated_df["status"].value_counts().to_string())
    print("\nPer emotion:")
    print(validated_df.groupby(["emotion", "status"]).size().unstack(fill_value=0))

    # Clean up checkpoint on successful completion.
    if not dry_run and CHECKPOINT.exists():
        CHECKPOINT.unlink()
        print(f"\nCleaned up checkpoint (run complete).")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol-only", action="store_true",
                        help="Write protocol.md and exit (review before running)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Run only 2 trials per model (10 total) to test integrations")
    args = parser.parse_args()

    main(dry_run=args.dry_run, write_protocol_only=args.protocol_only)