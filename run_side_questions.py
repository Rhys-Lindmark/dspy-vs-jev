"""SideQuestions (github.com/cmpnd-ai/dspy-side-questions) on the facility-support emails.

The student is one dspy.Predict that asks Jev the 12 original questions from
questions.py (v1, never tuned) as typed outputs: 2 Choices and 10 Nouls. Then
SideQuestions learns from the same 66 train + 66 val emails as GEPA:
a reflection LM reads the student's mistakes and proposes yes/no side
questions, Jev answers them in the same request, and a small regression per
output learns how much each answer should move that output.

    uv run python run_side_questions.py            # compile, then test both programs
    uv run python run_side_questions.py --limit 3  # smoke test: the student only

The reflection LM is the same DeepSeek V4.1 Flash that did GEPA's reflection.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import dspy
from dspy.experimental import Choice, Noul
from dspy_side_questions import SideQuestions

from common import CATEGORIES, JEV_MODEL, LM_MODEL, LM_PRICE_PER_M, RESULTS, cost, load_splits, score, score_parts, write_json
from questions import QUESTIONS

INSTRUCTIONS = "Read a support email sent to ProCare, a facilities company, and answer each question about it."


def build_signature():
    fields = {"message": (str, dspy.InputField(desc="The email, with its subject line."))}
    for name, q in QUESTIONS.items():
        if q["type"] == "choice":
            kind = Choice[tuple(q["criteria"].items())]
        else:
            kind = Noul[(True, q["criteria"]["true"]), (False, q["criteria"]["false"])]
        fields[name] = (kind, dspy.OutputField(desc=q["instructions"]))
    return dspy.Signature(fields, INSTRUCTIONS)


def to_labels(pred):
    return {
        "urgency": pred.urgency.value,
        "sentiment": pred.sentiment.value,
        "categories": [c for c in CATEGORIES if getattr(pred, c).value],
    }


def metric(example, pred, trace=None, *args, **kwargs):
    return score(example.gold, **to_labels(pred))


def examples(items):
    return [dspy.Example(message=it["message"], gold=it["gold"], id=it["id"]).with_inputs("message") for it in items]


def evaluate(program, items, lm, threads=8):
    start = len(lm.history)

    def one(item):
        t = time.perf_counter()
        try:
            pred = program(message=item["message"])
        except Exception as e:  # surfaced, not treated as an answer
            return {"id": item["id"], "error": f"{type(e).__name__}: {e}"[:500], "score": 0.0}
        p = to_labels(pred)
        return {
            "id": item["id"],
            "pred": p,
            "score": score(item["gold"], **p),
            "parts": score_parts(item["gold"], **p),
            "latency_s": round(time.perf_counter() - t, 3),
        }

    t = time.perf_counter()
    with ThreadPoolExecutor(threads) as pool:
        rows = list(pool.map(one, items))
    wall = time.perf_counter() - t
    calls = lm.history[start:]
    ok = [r for r in rows if "error" not in r]
    tin = sum((h.get("usage") or {}).get("prompt_tokens") or 0 for h in calls)
    tout = sum((h.get("usage") or {}).get("completion_tokens") or 0 for h in calls)
    summary = {
        "model": JEV_MODEL,
        "n": len(rows),
        "errors": len(rows) - len(ok),
        "score": sum(r["score"] for r in rows) / len(rows),
        "parts": {k: sum(r["parts"][k] for r in ok) / len(rows) for k in ("urgency", "sentiment", "categories")},
        "calls_per_email": round(len(calls) / len(rows), 2),
        "median_latency_s": sorted(r["latency_s"] for r in ok)[len(ok) // 2] if ok else None,
        "wall_s": round(wall, 1),
        "tokens_in": tin,
        "tokens_out": tout,
        "cost_usd": sum(h.get("cost") or 0 for h in calls),
    }
    for r in rows:
        if "error" in r:
            print("ERROR", r["id"], r["error"][:200])
    return summary, rows


def history_cost(lm, start=0):
    calls = lm.history[start:]
    tin = sum((h.get("usage") or {}).get("prompt_tokens") or 0 for h in calls)
    tout = sum((h.get("usage") or {}).get("completion_tokens") or 0 for h in calls)
    return {"calls": len(calls), "tokens_in": tin, "tokens_out": tout, "cost_usd": sum(h.get("cost") or 0 for h in calls)}


def main(limit):
    train, val, test = load_splits()
    test = test[:limit] if limit else test
    sig = build_signature()

    eval_lm = dspy.LM(f"typesafe:{JEV_MODEL}", cache=False)
    student = dspy.Predict(sig)
    student.set_lm(eval_lm)
    s_summary, s_rows = evaluate(student, test, eval_lm)
    s_summary |= {"lane": "jev_dspy_student"}
    print("student", {k: s_summary[k] for k in ("score", "parts", "errors", "median_latency_s", "cost_usd")})
    if limit:
        return

    compile_lm = dspy.LM(f"typesafe:{JEV_MODEL}", cache=True)
    reflection_lm = dspy.LM(LM_MODEL, cache=True, max_tokens=32000, temperature=1.0)
    student.set_lm(compile_lm)
    optimizer = SideQuestions(metric, reflection_lm=reflection_lm, num_threads=8)
    t = time.perf_counter()
    program = optimizer.compile(student, trainset=examples(train), valset=examples(val))
    compile_s = time.perf_counter() - t
    program.save(str(RESULTS / "side_questions_program.json"))

    for p in program.predictors():
        p.set_lm(eval_lm)
    p_summary, p_rows = evaluate(program, test, eval_lm)
    jev_cost, refl_cost = history_cost(compile_lm), history_cost(reflection_lm)
    refl_cost["cost_usd"] = cost(refl_cost["tokens_in"], refl_cost["tokens_out"], LM_PRICE_PER_M)
    p_summary |= {
        "lane": "jev_side_questions",
        "optimization": {
            "wall_s": round(compile_s, 1),
            "jev": jev_cost,
            "reflection_lm": refl_cost,
            "cost_usd": jev_cost["cost_usd"] + refl_cost["cost_usd"],
        },
    }
    print("side questions", {k: p_summary[k] for k in ("score", "parts", "errors", "median_latency_s", "cost_usd")})
    print("report", json.dumps(optimizer.report, default=str)[:3000])
    write_json("side_questions.json", {
        "student": {"summary": s_summary, "rows": s_rows},
        "program": {"summary": p_summary, "rows": p_rows},
        "report": json.loads(json.dumps(optimizer.report, default=str)),
        "instructions": INSTRUCTIONS,
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    main(ap.parse_args().limit)
