"""Jev on kmad's 68-email test set: one request per email, 12 questions each.

    uv run python run_jev.py                # test set (what the page reports)
    uv run python run_jev.py --split train  # train/val feed tune_jev.py
    uv run python run_jev.py --v2           # the questions rewritten from train emails
    uv run python run_jev.py --limit 3      # smoke test

A failed call is recorded as an error and counted as a miss, never as an answer.
"""

import argparse
import asyncio
import time

from typesafe_sdk import AsyncTypeSafeClient

from common import CATEGORIES, JEV_MODEL, JEV_PRICE_PER_M, cost, load_splits, score, score_parts, write_json
from questions import CATEGORY_YES, QUESTIONS, QUESTIONS_V2, VERSION, VERSION_V2


def decide(answers):
    """Judgments from Jev, decisions in code."""
    return {
        "urgency": answers["urgency"].choice,
        "sentiment": answers["sentiment"].choice,
        "categories": [c for c in CATEGORIES if answers[c].noul >= CATEGORY_YES],
    }


async def one(client, sem, item, questions):
    async with sem:
        t = time.perf_counter()
        try:
            r = await client.system_one({"message": item["message"]}, questions)
        except Exception as e:  # surfaced, not treated as an answer
            return {"id": item["id"], "error": f"{type(e).__name__}: {e}", "score": 0.0}
        latency = time.perf_counter() - t
    pred = decide(r.answers)
    return {
        "id": item["id"],
        "pred": pred,
        "probs": {
            "urgency": r.answers["urgency"].probabilities,
            "sentiment": r.answers["sentiment"].probabilities,
            "categories": {c: r.answers[c].noul for c in CATEGORIES},
        },
        "score": score(item["gold"], **pred),
        "parts": score_parts(item["gold"], **pred),
        "latency_s": round(latency, 3),
        "tokens_in": r.usage.input_tokens or 0,
        "tokens_out": r.usage.output_tokens or 0,
        "model": r.model,
    }


async def main(split, limit, v2):
    questions, version = (QUESTIONS_V2, VERSION_V2) if v2 else (QUESTIONS, VERSION)
    test = dict(zip(("train", "val", "test"), load_splits()))[split]
    test = test[:limit] if limit else test
    sem = asyncio.Semaphore(8)
    async with AsyncTypeSafeClient(model=JEV_MODEL) as client:
        t = time.perf_counter()
        rows = await asyncio.gather(*(one(client, sem, it, questions) for it in test))
        wall = time.perf_counter() - t

    ok = [r for r in rows if "error" not in r]
    tin = sum(r["tokens_in"] for r in ok)
    tout = sum(r["tokens_out"] for r in ok)
    summary = {
        "lane": "jev_v2" if v2 else "jev",
        "split": split,
        "model": JEV_MODEL,
        "questions_version": version,
        "n": len(rows),
        "errors": len(rows) - len(ok),
        "score": sum(r["score"] for r in rows) / len(rows),
        "parts": {k: sum(r["parts"][k] for r in ok) / len(rows) for k in ("urgency", "sentiment", "categories")},
        "calls_per_email": 1,
        "median_latency_s": sorted(r["latency_s"] for r in ok)[len(ok) // 2] if ok else None,
        "wall_s": round(wall, 1),
        "tokens_in": tin,
        "tokens_out": tout,
        "cost_usd": cost(tin, tout, JEV_PRICE_PER_M),
    }
    print({k: v for k, v in summary.items()})
    for r in rows:
        if "error" in r:
            print("ERROR", r["id"], r["error"])
    if not limit:
        stem = "jev_v2" if v2 else "jev"
        write_json(f"{stem}.json" if split == "test" else f"{stem}_{split}.json", {"summary": summary, "questions": questions, "rows": rows})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "val", "test"], default="test")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--v2", action="store_true")
    a = ap.parse_args()
    asyncio.run(main(a.split, a.limit, a.v2))
