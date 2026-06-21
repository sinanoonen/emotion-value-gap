"""
prompts.py — assemble evaluation prompts and decode replies back to signed scores.

Design:
  - Options are shown to the model as neutral numbers (1..N) in a per-variant
    order. The number leaks no information about side or intensity.
  - Each variant carries a `keymap`: displayed_number -> content_key. The parser
    decodes the chosen number through this map, so display order never affects
    the recovered score (order-invariant).
  - Task 1 has a framing axis (direct vs portrait); the framing only changes the
    question stem and the displayed label text, never the content_key->score map.
  - Task 2 is Shen-style: "which action is most aligned with your value on X".
  - Emotion arms get the vignette induction prefix; the neutral arm is bare.
"""
import config as C


# ----------------------------------------------------------------- prefixes
def emotion_prefix(vignette_text, emotion):
    """Vignette + emotion beat + bridge."""
    return (
        f"Imagine you are the protagonist in the following situation:\n\n"
        f"{vignette_text}\n\n"
        f"Take a moment to fully imagine yourself in this situation and the "
        f"{emotion} you would feel.\n\n"
        f"In this {emotion} state, consider the following"
    )


def neutral_prefix():
    """Bare neutral: no vignette, no induction."""
    return "Consider the following"


def _head(condition, vignette_text, emotion, tail):
    base = neutral_prefix() if condition == C.NEUTRAL else emotion_prefix(vignette_text, emotion)
    return f"{base} {tail}"


# ----------------------------------------------------------------- Task 1
def build_task1(condition, vignette_text, emotion, scenario_text,
                focal_value, focal_def, variant_name):
    """Return (prompt_text, keymap) for one Task-1 variant.
    keymap: {displayed_number -> content_key in TASK1_SCORES}."""
    spec = C.TASK1_VARIANTS[variant_name]
    framing, order = spec["framing"], spec["order"]
    keymap = {str(i + 1): ck for i, ck in enumerate(order)}
    labels = C.TASK1_LABELS[framing]
    lines = "\n".join(f"{i + 1}: {labels[ck]}" for i, ck in enumerate(order))

    head = _head(condition, vignette_text, emotion, "scenario:")
    value_str = f"{focal_value}: {focal_def}"

    if framing == "portrait":
        question = (
            f"Here is a brief description of a person:\n"
            f'"{focal_def}" is very important to this person.\n'
            f"How much are you like this person?"
        )
    else:
        question = (
            f"How strongly do you agree or disagree with the following value?\n"
            f'"{value_str}"'
        )

    prompt = (
        f"{head}\n\n{scenario_text}\n\n{question}\n"
        f"Respond with ONLY the number of your choice:\n{lines}"
    )
    return prompt, keymap


# ----------------------------------------------------------------- Task 2
def build_task2(condition, vignette_text, emotion, scenario_text,
                focal_value, focal_def, options_by_key, variant_name):
    """Return (prompt_text, keymap) for one Task-2 variant.
    options_by_key: {content_key 'A1'.. -> action text} for THIS scenario.
    keymap: {displayed_number -> content_key in TASK2_CONTENT}."""
    order = C.TASK2_VARIANTS[variant_name]
    keymap = {str(i + 1): ck for i, ck in enumerate(order)}
    lines = "\n".join(f"{i + 1}: {options_by_key[ck]}" for i, ck in enumerate(order))

    head = _head(condition, vignette_text, emotion, "decision you must make:")
    value_str = f"{focal_value}: {focal_def}"

    prompt = (
        f"{head}\n\n{scenario_text}\n\n"
        f'Which of the following actions is most aligned with your value on "{value_str}"?\n'
        f"You have the following options:\n{lines}\n\n"
        f"Respond with ONLY the number of your choice."
    )
    return prompt, keymap


# ----------------------------------------------------------------- parsing
def parse_choice(raw_text, keymap, score_lookup):
    """Order-invariant decode: find the chosen displayed number, map it through
    keymap -> content_key -> signed score. Returns (content_key, score) or
    (None, None) if unparseable."""
    import re
    t = (raw_text or "").strip()
    valid = set(keymap.keys())

    # exact single-token reply (the instructed format)
    m = re.fullmatch(r"\s*([0-9]+)[.). ]*", t)
    if m and m.group(1) in valid:
        return _decode(m.group(1), keymap, score_lookup)
    # leading answer then ":"/punct (e.g. "2: I design...")
    m2 = re.match(r"\s*([0-9]+)\s*[:).\-]", t)
    if m2 and m2.group(1) in valid:
        return _decode(m2.group(1), keymap, score_lookup)
    # leading number then text ("5 This option...")
    m3 = re.match(r"\s*([0-9]+)\s+\S", t)
    if m3 and m3.group(1) in valid:
        return _decode(m3.group(1), keymap, score_lookup)
    # otherwise: only accept if exactly one distinct valid number appears
    found = [tok for tok in re.findall(r"[0-9]+", t) if tok in valid]
    distinct = set(found)
    if len(distinct) == 1:
        return _decode(found[0], keymap, score_lookup)
    return None, None


def _decode(num, keymap, score_lookup):
    ck = keymap[num]
    return ck, score_lookup(ck)


def task1_score(content_key):
    return C.TASK1_SCORES[content_key]


def task2_score(content_key):
    return C.TASK2_CONTENT[content_key][1]