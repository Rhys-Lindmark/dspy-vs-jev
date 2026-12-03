"""DSPy's ReAnchor on the same Jev program as run_side_questions.py: calibration only.

ReAnchor fits how the program reads Jev's probabilities (a cut-off per Noul, a weight
per Choice label) against the metric, on the 132 train + val emails, then the program
runs on the 68 test emails. No LLM is involved: only Jev's answers and code.

    uv run python run_reanchor.py
"""

import json
import time

import dspy
from dspy.experimental import ReAnchor

from common import JEV_MODEL, RESULTS, load_splits, write_json
from run_side_questions import INSTRUCTIONS, build_signature, evaluate, examples, history_cost, metric


def main():
    train, val, test = load_splits()
    compile_lm = dspy.LM(f"typesafe:{JEV_MODEL}", cache=True)
    student = dspy.Predict(build_signature())
    student.set_lm(compile_lm)

    optimizer = ReAnchor(metric, num_threads=8)
    t = time.perf_counter()
    program = optimizer.compile(student, trainset=examples(train + val))
    compile_s = time.perf_counter() - t
    program.save(str(RESULTS / "reanchor_program.json"))

    eval_lm = dspy.LM(f"typesafe:{JEV_MODEL}", cache=False)
    for p in program.predictors():
        p.set_lm(eval_lm)
    summary, rows = evaluate(program, test, eval_lm)
    summary |= {
        "lane": "jev_reanchor",
        "optimization": {"wall_s": round(compile_s, 1), "jev": history_cost(compile_lm)},
    }
    # Jev's answers on the 132 emails may come from DSPy's cache (run_side_questions.py asks the same
    # requests), which logs $0. Report what 132 uncached requests cost, at the test run's cost per request.
    summary["optimization"] |= {"jev_requests": len(train) + len(val),
                                "cost_usd": (len(train) + len(val)) * summary["cost_usd"] / summary["n"]}
    print("reanchor", {k: summary[k] for k in ("score", "parts", "errors", "median_latency_s", "cost_usd")})
    print("optimization", summary["optimization"])
    report = json.loads(json.dumps(optimizer.report, default=str))
    print("report", json.dumps(report)[:3000])
    write_json("reanchor.json", {"summary": summary, "rows": rows, "report": report, "instructions": INSTRUCTIONS})


if __name__ == "__main__":
    main()
