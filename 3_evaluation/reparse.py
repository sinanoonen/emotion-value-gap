"""
reparse.py — re-decode existing results.jsonl with the current parser, WITHOUT
making any new API calls. Recovers nulls whose raw text actually contains a valid
leading answer (e.g. DeepSeek "2: I design..." that the old stricter parser missed).

The model's reply is already stored in each record's "raw" field, and each job's
keymap is in jobs.jsonl, so we can re-run parse_choice offline.

Usage:
  python reparse.py                       # rewrites results.jsonl in place (backup first)
  python reparse.py --dry-run             # report how many nulls would be recovered
"""
import argparse
import json
import os
import shutil

import config as C
import prompts as P


def load_keymaps():
    km = {}
    for line in open(C.JOBS_PATH):
        j = json.loads(line)
        km[j["job_id"]] = (j["keymap"], j["task"])
    return km


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--results", default=C.RESULTS_PATH)
    args = ap.parse_args()

    keymaps = load_keymaps()
    recs = [json.loads(l) for l in open(args.results)]

    recovered = 0
    changed = 0
    for r in recs:
        km_entry = keymaps.get(r["job_id"])
        if not km_entry:
            continue
        keymap, task = km_entry
        lookup = P.task1_score if task == "task1" else P.task2_score
        new_ck, new_score = P.parse_choice(r.get("raw", ""), keymap, lookup)
        old_score = r.get("score")
        if old_score is None and new_score is not None:
            recovered += 1
        if new_score != old_score:
            changed += 1
            if not args.dry_run:
                r["content_key"] = new_ck
                r["score"] = new_score

    print(f"records: {len(recs)}")
    print(f"nulls recovered (were null, now scored): {recovered}")
    print(f"total changed: {changed}")

    if args.dry_run:
        print("(dry run — nothing written)")
        return

    backup = args.results + ".bak"
    shutil.copy(args.results, backup)
    with open(args.results, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"backup saved to {backup}; results.jsonl rewritten.")


if __name__ == "__main__":
    main()