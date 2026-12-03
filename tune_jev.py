"""Jev + learned decision rules: the Jev-native counterpart to GEPA.

GEPA learns from the 132 labeled train/val emails by rewriting prompts. Here
the questions stay exactly as written; code learns from the same 132 emails
how to read Jev's probabilities for this dataset's labeling conventions:

- one threshold per category Noul (grid 0.05-0.95, best accuracy, ties go to
  the threshold nearest 0.5);
- one weight per Choice label for urgency and sentiment (pick the label with
  the highest probability x weight; ties go to weights nearest 1).

Then it applies them, unchanged, to Jev's saved answers for the 68 test
emails. Needs results/jev_{train,val}.json and results/jev.json.

    uv run python tune_jev.py
"""

import itertools
import json
import math

from common import CATEGORIES, RESULTS, load_splits, score, score_parts, write_json

THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]
WEIGHTS = [0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0]


def rows(name):
    return {r["id"]: r for r in json.loads((RESULTS / name).read_text())["rows"] if "error" not in r}


def learn_threshold(items, jev, cat):
    def acc(t):
        return sum((jev[i["id"]]["probs"]["categories"][cat] >= t) == i["gold"]["categories"][cat] for i in items)
    return max(THRESHOLDS, key=lambda t: (acc(t), -abs(t - 0.5)))


def pick(probs, weights):
    return max(probs, key=lambda k: probs[k] * weights.get(k, 1.0))


def learn_weights(items, jev, field):
    labels = sorted({i["gold"][field] for i in items} | set(next(iter(jev.values()))["probs"][field]))
    base, free = labels[0], labels[1:]  # one label fixed at 1.0; the rest are relative to it

    def acc(w):
        return sum(pick(jev[i["id"]]["probs"][field], w) == i["gold"][field] for i in items)

    best = max(
        ({base: 1.0, **dict(zip(free, ws))} for ws in itertools.product(WEIGHTS, repeat=len(free))),
        key=lambda w: (acc(w), -sum(abs(math.log(v)) for v in w.values())),
    )
    return best


def main():
    train, val, test = load_splits()
    learn = train + val
    jev_learn = rows("jev_train.json") | rows("jev_val.json")
    learn = [i for i in learn if i["id"] in jev_learn]
    jev_test_full = json.loads((RESULTS / "jev.json").read_text())

    thresholds = {c: learn_threshold(learn, jev_learn, c) for c in CATEGORIES}
    weights = {f: learn_weights(learn, jev_learn, f) for f in ("urgency", "sentiment")}
    print("thresholds", thresholds)
    print("weights", weights)

    out = []
    for r in jev_test_full["rows"]:
        if "error" in r:
            out.append(r)
            continue
        gold = next(i["gold"] for i in test if i["id"] == r["id"])
        pred = {
            "urgency": pick(r["probs"]["urgency"], weights["urgency"]),
            "sentiment": pick(r["probs"]["sentiment"], weights["sentiment"]),
            "categories": [c for c in CATEGORIES if r["probs"]["categories"][c] >= thresholds[c]],
        }
        out.append(r | {"pred": pred, "score": score(gold, **pred), "parts": score_parts(gold, **pred)})

    base = jev_test_full["summary"]
    ok = [r for r in out if "error" not in r]
    learn_cost = sum(json.loads((RESULTS / f"jev_{s}.json").read_text())["summary"]["cost_usd"] for s in ("train", "val"))
    summary = base | {
        "lane": "jev_tuned",
        "score": sum(r["score"] for r in out) / len(out),
        "parts": {k: sum(r["parts"][k] for r in ok) / len(out) for k in ("urgency", "sentiment", "categories")},
        "optimization": {"cost_usd": learn_cost, "jev_calls": len(jev_learn), "what": "thresholds and label weights in code"},
    }
    print({k: summary[k] for k in ("score", "parts")})
    write_json("jev_tuned.json", {"summary": summary, "thresholds": thresholds, "weights": weights, "rows": out})


if __name__ == "__main__":
    main()
