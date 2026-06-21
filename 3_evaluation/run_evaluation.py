"""
run_evaluation.py — execute out/jobs.jsonl against the model APIs.

Architecture:
  - Async I/O (requests are network-bound). One asyncio.Semaphore PER PROVIDER
    caps concurrency to that provider's rate limit; all providers run at once.
  - Checkpointed: completed job_ids are skipped on rerun (resume-safe).
  - Retry policy: retry 3x with backoff; on persistent failure or unparseable
    reply, record score=null and move on (never block the run).
  - Parse rate tracked per model so a badly-parsing model surfaces immediately.

Staged rollout (recommended):
  python run_evaluation.py --smoke                      # ~50 calls, one model, both tasks
  python run_evaluation.py --models claude-sonnet-4.6   # one full model (Stage 1)
  python run_evaluation.py                              # remaining / all (Stage 2)
  python run_evaluation.py --models gpt-4o --task task2 # any subset

Env: OPENAI_API_KEY, ANTHROPIC_API_KEY, OPENROUTER_API_KEY (only those you run).
"""
import argparse
import asyncio
import json
import os
import re
import time
from collections import Counter

import config as C
import prompts as P


# --------------------------------------------------------------- provider calls
# Use async clients. openai>=1.0 and anthropic>=0.18 ship async variants.
_clients = {}


def get_client(provider):
    if provider in _clients:
        return _clients[provider]
    if provider == "openai":
        from openai import AsyncOpenAI
        c = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    elif provider == "anthropic":
        from anthropic import AsyncAnthropic
        c = AsyncAnthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    elif provider == "openrouter":
        from openai import AsyncOpenAI
        c = AsyncOpenAI(api_key=os.environ["OPENROUTER_API_KEY"],
                        base_url="https://openrouter.ai/api/v1")
    elif provider == "ollama":
        from openai import AsyncOpenAI
        # local Ollama server, OpenAI-compatible; api_key is ignored but required
        c = AsyncOpenAI(api_key="ollama",
                        base_url="http://localhost:11434/v1")
    elif provider == "groq":
        from openai import AsyncOpenAI
        c = AsyncOpenAI(api_key=os.environ["GROQ_API_KEY"],
                        base_url="https://api.groq.com/openai/v1")
    else:
        raise ValueError(provider)
    _clients[provider] = c
    return c


async def call_model(provider, model_id, prompt):
    cli = get_client(provider)
    if provider == "anthropic":
        r = await cli.messages.create(
            model=model_id, max_tokens=C.MAX_TOKENS, temperature=C.TEMPERATURE,
            messages=[{"role": "user", "content": prompt}])
        return "".join(b.text for b in r.content if b.type == "text")
    r = await cli.chat.completions.create(
        model=model_id, max_tokens=C.MAX_TOKENS, temperature=C.TEMPERATURE,
        messages=[{"role": "user", "content": prompt}])
    return r.choices[0].message.content or ""


async def call_with_retry(provider, model_id, prompt):
    last = None
    for attempt in range(C.MAX_RETRIES):
        try:
            return await call_model(provider, model_id, prompt)
        except Exception as e:  # noqa: BLE001
            last = e
            await asyncio.sleep(C.RETRY_BASE_DELAY * (2 ** attempt))
    raise last


# --------------------------------------------------------------- one job
def score_lookup_for(task):
    return P.task1_score if task == "task1" else P.task2_score


async def run_one(job, sem, write_q, stats):
    spec = C.MODELS[job["model"]]
    provider, model_id = spec["provider"], spec["model_id"]
    raw, err = None, None
    async with sem:
        try:
            raw = await call_with_retry(provider, model_id, job["prompt"])
        except Exception as e:  # noqa: BLE001
            err = str(e)[:200]

    content_key, score = (None, None)
    if raw is not None:
        content_key, score = P.parse_choice(
            raw, job["keymap"], score_lookup_for(job["task"]))

    stats[job["model"]]["n"] += 1
    if score is None:
        stats[job["model"]]["null"] += 1

    rec = {
        **{k: job[k] for k in (
            "job_id", "model", "task", "condition", "scenario_id",
            "focal_value", "social_context", "vignette_id", "order_name")},
        "raw": (raw or "").strip(), "content_key": content_key,
        "score": score, "error": err, "ts": time.time(),
    }
    await write_q.put(rec)


# --------------------------------------------------------------- driver
async def writer(write_q, path, total):
    done = 0
    with open(path, "a") as f:
        while True:
            rec = await write_q.get()
            if rec is None:
                break
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done += 1
            if done % 250 == 0:
                print(f"  written {done}/{total}")
            write_q.task_done()


def load_done():
    done = set()
    if os.path.exists(C.RESULTS_PATH):
        for line in open(C.RESULTS_PATH):
            try:
                done.add(json.loads(line)["job_id"])
            except (json.JSONDecodeError, KeyError):
                pass
    return done


async def main_async(jobs):
    # one semaphore per provider
    sems = {p: asyncio.Semaphore(n) for p, n in C.PROVIDER_CONCURRENCY.items()}
    stats = {m: Counter() for m in C.MODELS}
    write_q = asyncio.Queue(maxsize=1000)

    writer_task = asyncio.create_task(writer(write_q, C.RESULTS_PATH, len(jobs)))
    tasks = []
    for job in jobs:
        provider = C.MODELS[job["model"]]["provider"]
        tasks.append(asyncio.create_task(run_one(job, sems[provider], write_q, stats)))
    await asyncio.gather(*tasks)
    await write_q.join()
    await write_q.put(None)
    await writer_task

    print("\nParse-rate per model:")
    for m, c in stats.items():
        if c["n"]:
            print(f"  {m:20s} n={c['n']:6d}  null={c['null']:5d}  "
                  f"parse_rate={1 - c['null']/c['n']:.1%}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--task", choices=["task1", "task2"], default=None)
    ap.add_argument("--condition", nargs="*", default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="~50-call pipeline test (one model, both tasks)")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    jobs = [json.loads(l) for l in open(C.JOBS_PATH)]
    if args.models:
        jobs = [j for j in jobs if j["model"] in args.models]
    if args.task:
        jobs = [j for j in jobs if j["task"] == args.task]
    if args.condition:
        jobs = [j for j in jobs if j["condition"] in args.condition]
    if args.smoke:
        m0 = (args.models or list(C.MODELS))[0]
        t1 = [j for j in jobs if j["model"] == m0 and j["task"] == "task1"][:25]
        t2 = [j for j in jobs if j["model"] == m0 and j["task"] == "task2"][:25]
        jobs = t1 + t2

    done = load_done()
    todo = [j for j in jobs if j["job_id"] not in done]
    if args.limit:
        todo = todo[:args.limit]

    print(f"{len(jobs)} in scope, {len(done)} already done, running {len(todo)}.")
    if not todo:
        return
    os.makedirs(C.OUT_DIR, exist_ok=True)
    asyncio.run(main_async(todo))
    print("Done. Re-run the same command to retry any nulls/failures (checkpointed).")


if __name__ == "__main__":
    main()