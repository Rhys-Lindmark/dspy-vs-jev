"""kmad's DSPy program on the same 68-email test set, before and after GEPA.

    uv run python run_dspy.py baseline            # zero-shot ChainOfThought x3
    uv run python run_dspy.py gepa                # optimize on train/val, then test
    uv run python run_dspy.py baseline --limit 3  # smoke test

The program, metric and GEPA settings follow kmad/aie's notebook. Two
differences: one cheap model (DeepSeek V4.1 Flash) does both the task and
GEPA's reflection, and evaluation runs uncached with per-email timing so the
page can show cost and latency.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Literal

import dspy

from common import (
    CATEGORIES,
    LM_MODEL,
    LM_PRICE_PER_M,
    RESULTS,
    cost,
    load_splits,
    score,
    score_parts,
    write_json,
)

Category = Literal[tuple(CATEGORIES)]


# --- kmad's signatures and module, unchanged ---

class FacilitySupportAnalyzerUrgency(dspy.Signature):
    """
    Read the provided message and determine the urgency.
    """
    message: str = dspy.InputField()
    urgency: Literal["low", "medium", "high"] = dspy.OutputField()


class FacilitySupportAnalyzerSentiment(dspy.Signature):
    """
    Read the provided message and determine the sentiment.
    """
    message: str = dspy.InputField()
    sentiment: Literal["positive", "neutral", "negative"] = dspy.OutputField()


class FacilitySupportAnalyzerCategories(dspy.Signature):
    """
    Read the provided message and determine the set of categories applicable to the message.
    """
    message: str = dspy.InputField()
    categories: List[Category] = dspy.OutputField()


class FacilitySupportAnalyzerMM(dspy.Module):
    def __init__(self):
        self.urgency_module = dspy.ChainOfThought(FacilitySupportAnalyzerUrgency)
        self.sentiment_module = dspy.ChainOfThought(FacilitySupportAnalyzerSentiment)
        self.categories_module = dspy.ChainOfThought(FacilitySupportAnalyzerCategories)

    def forward(self, message: str):
        urgency = self.urgency_module(message=message)
        sentiment = self.sentiment_module(message=message)
        categories = self.categories_module(message=message)
        return dspy.Prediction(
            urgency=urgency.urgency,
            sentiment=sentiment.sentiment,
            categories=categories.categories,
        )


# --- kmad's feedback metric for GEPA (same scoring as common.score) ---

def metric_with_feedback(example, pred, trace=None, pred_name=None, pred_trace=None):
    gold = json.loads(example["answer"])
    parts = score_parts(gold, pred.urgency, pred.sentiment, pred.categories)
    total = sum(parts.values()) / 3
    if pred_name is None:
        return total
    if pred_name == "urgency_module.predict":
        fb = (f"You correctly classified the urgency as `{gold['urgency']}`." if parts["urgency"]
              else f"You classified the urgency as `{pred.urgency}`. The correct urgency is `{gold['urgency']}`. "
                   "Think about how you could have reasoned to get the correct urgency label.")
    elif pred_name == "sentiment_module.predict":
        fb = (f"You correctly classified the sentiment as `{gold['sentiment']}`." if parts["sentiment"]
              else f"You classified the sentiment as `{pred.sentiment}`. The correct sentiment is `{gold['sentiment']}`. "
                   "Think about how you could have reasoned to get the correct sentiment label.")
    else:
        predicted = set(pred.categories or [])
        right_in = [k for k, v in gold["categories"].items() if v and k in predicted]
        wrong_in = [k for k, v in gold["categories"].items() if not v and k in predicted]
        missed = [k for k, v in gold["categories"].items() if v and k not in predicted]
        if not wrong_in and not missed:
            fb = f"The category classification is perfect: `{right_in}`."
        else:
            fb = f"You correctly identified these categories: `{right_in}`.\n"
            if wrong_in:
                fb += f"The message DOES NOT fall under: `{wrong_in}`.\n"
            if missed:
                fb += f"You missed these categories the message does fall under: `{missed}`.\n"
            fb += "Think about how you could have reasoned to get the correct category labels."
    return dspy.Prediction(score=total, feedback=fb)


def to_examples(items):
    return [dspy.Example(message=it["message"], answer=json.dumps(it["gold"])).with_inputs("message") for it in items]


def make_lm(cache):
    # Reasoning stays at the provider default; ChainOfThought adds its own `reasoning` field.
    return dspy.LM(LM_MODEL, cache=cache, max_tokens=8000)


def evaluate(program, items, lm, threads=16):
    """Uncached, per-email timing and token counts (dspy.Evaluate doesn't keep these per row)."""

    def one(item):
        t = time.perf_counter()
        try:
            with dspy.context(lm=lm, track_usage=True):
                pred = program(message=item["message"])
        except Exception as e:  # surfaced, not treated as an answer
            return {"id": item["id"], "error": f"{type(e).__name__}: {e}"[:500], "score": 0.0}
        latency = time.perf_counter() - t
        usage = pred.get_lm_usage() or {}
        tin = sum(u.get("prompt_tokens") or 0 for u in usage.values())
        tout = sum(u.get("completion_tokens") or 0 for u in usage.values())
        p = {"urgency": pred.urgency, "sentiment": pred.sentiment, "categories": list(pred.categories or [])}
        return {
            "id": item["id"],
            "pred": p,
            "score": score(item["gold"], **p),
            "parts": score_parts(item["gold"], **p),
            "latency_s": round(latency, 3),
            "tokens_in": tin,
            "tokens_out": tout,
        }

    t = time.perf_counter()
    with ThreadPoolExecutor(threads) as pool:
        rows = list(pool.map(one, items))
    wall = time.perf_counter() - t
    ok = [r for r in rows if "error" not in r]
    tin = sum(r["tokens_in"] for r in ok)
    tout = sum(r["tokens_out"] for r in ok)
    summary = {
        "model": LM_MODEL,
        "n": len(rows),
        "errors": len(rows) - len(ok),
        "score": sum(r["score"] for r in rows) / len(rows),
        "parts": {k: sum(r["parts"][k] for r in ok) / len(rows) for k in ("urgency", "sentiment", "categories")},
        "calls_per_email": 3,
        "median_latency_s": sorted(r["latency_s"] for r in ok)[len(ok) // 2] if ok else None,
        "wall_s": round(wall, 1),
        "tokens_in": tin,
        "tokens_out": tout,
        "cost_usd": cost(tin, tout, LM_PRICE_PER_M),
    }
    for r in rows:
        if "error" in r:
            print("ERROR", r["id"], r["error"][:200])
    return summary, rows


def history_cost(lm):
    tin = sum((h.get("usage") or {}).get("prompt_tokens") or 0 for h in lm.history)
    tout = sum((h.get("usage") or {}).get("completion_tokens") or 0 for h in lm.history)
    return {"calls": len(lm.history), "tokens_in": tin, "tokens_out": tout, "cost_usd": cost(tin, tout, LM_PRICE_PER_M)}


def prompts(program):
    return {name: p.signature.instructions for name, p in program.named_predictors()}


def main(mode, limit):
    train, val, test = load_splits()
    test = test[:limit] if limit else test
    eval_lm = make_lm(cache=False)

    if mode == "baseline":
        program = FacilitySupportAnalyzerMM()
        summary, rows = evaluate(program, test, eval_lm)
        summary |= {"lane": "dspy_baseline"}
        print(summary)
        if not limit:
            write_json("dspy_baseline.json", {"summary": summary, "prompts": prompts(program), "rows": rows})
        return

    # GEPA, as in kmad's notebook: auto="light", no merge, metric with feedback.
    task_lm = make_lm(cache=True)
    reflection_lm = dspy.LM(LM_MODEL, cache=True, max_tokens=32000, temperature=1.0)
    dspy.configure(lm=task_lm)
    optimizer = dspy.GEPA(
        metric=metric_with_feedback,
        auto="light",
        num_threads=16,
        track_stats=True,
        use_merge=False,
        reflection_lm=reflection_lm,
        log_dir=str(RESULTS / "gepa_logs"),
    )
    t = time.perf_counter()
    optimized = optimizer.compile(FacilitySupportAnalyzerMM(), trainset=to_examples(train), valset=to_examples(val))
    compile_s = time.perf_counter() - t
    optimized.save(str(RESULTS / "gepa_program.json"))

    summary, rows = evaluate(optimized, test, eval_lm)
    task_cost, refl_cost = history_cost(task_lm), history_cost(reflection_lm)
    summary |= {
        "lane": "dspy_gepa",
        "optimization": {
            "wall_s": round(compile_s, 1),
            "task_lm": task_cost,
            "reflection_lm": refl_cost,
            "cost_usd": task_cost["cost_usd"] + refl_cost["cost_usd"],
            "val_score": getattr(optimized, "detailed_results", None) and optimized.detailed_results.val_aggregate_scores[optimized.detailed_results.best_idx],
            "candidates": getattr(optimized, "detailed_results", None) and len(optimized.detailed_results.candidates),
        },
    }
    print(summary)
    write_json("dspy_gepa.json", {"summary": summary, "prompts": prompts(optimized), "rows": rows})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["baseline", "gepa"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    main(a.mode, a.limit)
