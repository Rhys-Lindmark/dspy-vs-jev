"""Pack results/*.json into the data file for ai.rhyslindmark.com/dspy.

    uv run python build_page.py --site out/   # writes out/intro/data.json and out/side-questions/data.json
    uv run python build_page.py                # default: the website's public/dspy/, next to this repo

Lanes whose results file doesn't exist yet are left out.
"""

import argparse
import json
from datetime import date
from pathlib import Path

from common import CATEGORIES, HERE, RESULTS, load_splits
from questions import QUESTIONS, QUESTIONS_V2

SITE = HERE.parent.parent / "rhyslindmark-website" / "public" / "dspy"

LANES = [
    ("dspy_baseline", "dspy_baseline.json", "DSPy", "kmad's program: 3 ChainOfThought modules, no optimization"),
    ("dspy_gepa", "dspy_gepa.json", "DSPy + GEPA", "The same program after GEPA rewrote its 3 prompts using the 132 train/val emails"),
    ("jev", "jev.json", "Jev", "12 typed questions in 1 request, written once, no optimization"),
    ("jev_tuned", "jev_tuned.json", "Jev + learned thresholds", "The same Jev answers; code learned a threshold per category and a weight per label from the 132 train/val emails"),
    ("jev_v2", "jev_v2.json", "Jev, 7 questions rewritten", "7 of the 12 questions rewritten after reading the 66 train emails; plain cut-offs"),
    ("jev_v2_tuned", "jev_v2_tuned.json", "Jev, rewritten + learned thresholds", "The rewritten questions, plus thresholds and label weights learned from the 132 train/val emails"),
]


def rewrite_cost():
    """What it cost to check the v2 wording on train, and once on val."""
    return sum(json.loads((RESULTS / f"jev_v2_{s}.json").read_text())["summary"]["cost_usd"] for s in ("train", "val"))


def lane_summary(key, name, about, data, test):
    """One lane's row for the results tables: score, parts, per category, speed and cost."""
    s = data["summary"]
    rows = {r["id"]: r for r in data["rows"]}
    per_cat = {
        c: sum((c in (rows[t["id"]].get("pred") or {}).get("categories", [])) == t["gold"]["categories"][c] for t in test) / len(test)
        for c in CATEGORIES
    }
    return {
        "key": key,
        "name": name,
        "about": about,
        "model": s["model"].removeprefix("openrouter/"),
        "n": s["n"],
        "errors": s["errors"],
        "score": s["score"],
        "parts": s["parts"],
        "calls_per_email": s["calls_per_email"],
        "median_latency_s": s["median_latency_s"],
        "tokens_in_per_email": s["tokens_in"] / s["n"],
        "tokens_out_per_email": s["tokens_out"] / s["n"],
        "cost_per_1k_usd": s["cost_usd"] / s["n"] * 1000,
        "optimization": s.get("optimization") or ({"cost_usd": rewrite_cost(), "jev_calls": 132, "what": "rewrite"} if key == "jev_v2" else None),
        "per_category": per_cat,
        "prompts": data.get("prompts"),
    }


def threshold_demo():
    """Every email's Jev probability per category, with its label, for the threshold explorer.

    learn = the 132 train/val emails thresholds are fitted on; test = the 68 held out.
    """
    train, val, test = load_splits()
    out = {}
    for version, stem in (("v1", "jev"), ("v2", "jev_v2")):
        files = {s: RESULTS / f"{stem}_{s}.json" for s in ("train", "val")} | {"test": RESULTS / f"{stem}.json"}
        if not all(f.exists() for f in files.values()):
            continue
        rows = {}
        for f in files.values():
            rows |= {r["id"]: r for r in json.loads(f.read_text())["rows"] if "error" not in r}

        def pack(items):
            return [
                {"p": [round(rows[t["id"]]["probs"]["categories"][c], 3) for c in CATEGORIES],
                 "g": [int(t["gold"]["categories"][c]) for c in CATEGORIES],
                 "s": (t["message"].split("\n", 1)[0].removeprefix("Subject:").strip())[:90]}
                for t in items if t["id"] in rows
            ]

        tuned = RESULTS / f"{stem}_tuned.json"
        out[version] = {
            "learn": pack(train + val),
            "test": pack(test),
            "learned": json.loads(tuned.read_text())["thresholds"] if tuned.exists() else None,
        }
    return out


def main(out_path):
    _, _, test = load_splits()
    lanes, preds = [], {}
    for key, file, name, about in LANES:
        path = RESULTS / file
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        preds[key] = {r["id"]: r for r in data["rows"]}
        lanes.append(lane_summary(key, name, about, data, test))

    emails = []
    for t in test:
        e = {"id": t["id"], "message": t["message"], "gold": {
            "urgency": t["gold"]["urgency"],
            "sentiment": t["gold"]["sentiment"],
            "categories": [c for c in CATEGORIES if t["gold"]["categories"][c]],
        }, "pred": {}}
        for key, rows in preds.items():
            r = rows[t["id"]]
            e["pred"][key] = r.get("pred") or {"error": r.get("error")}
            if key == "jev":
                e["jev_probs"] = r.get("probs")
        emails.append(e)

    tuned = json.loads((RESULTS / "jev_tuned.json").read_text()) if (RESULTS / "jev_tuned.json").exists() else {}
    tuned_v2 = json.loads((RESULTS / "jev_v2_tuned.json").read_text()) if (RESULTS / "jev_v2_tuned.json").exists() else {}
    rewritten = {k: {"v1": QUESTIONS[k], "v2": v} for k, v in QUESTIONS_V2.items() if v != QUESTIONS[k]}
    thresholds = threshold_demo()
    page = {
        "generated": date.today().isoformat(),
        "categories": CATEGORIES,
        "lanes": lanes,
        "jev_questions": QUESTIONS,
        "jev_thresholds": tuned.get("thresholds"),
        "jev_weights": tuned.get("weights"),
        "jev_v2_rewritten": rewritten,
        "jev_v2_thresholds": tuned_v2.get("thresholds"),
        "jev_v2_weights": tuned_v2.get("weights"),
        "threshold_demo": thresholds,
        "emails": emails,
        "signature_demo": json.loads((RESULTS / "signature_demo.json").read_text()) if (RESULTS / "signature_demo.json").exists() else None,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(page, separators=(",", ":")))
    print(f"wrote {out_path} ({out_path.stat().st_size // 1024} KB, lanes: {[l['key'] for l in lanes]})")


SQ_COMPARE = ["dspy_gepa", "jev", "jev_tuned", "jev_v2_tuned"]


def flat(pred):
    """{field: answer} for urgency, sentiment and each category (True/False)."""
    return {"urgency": pred["urgency"], "sentiment": pred["sentiment"], **{c: c in pred["categories"] for c in CATEGORIES}}


def side_questions_page(out_path):
    """The data for /dspy/side-questions: SideQuestions next to the earlier lanes, and what it learned."""
    path = RESULTS / "side_questions.json"
    if not path.exists():
        print("no results/side_questions.json yet: skipped the side-questions page")
        return
    _, _, test = load_splits()
    sq = json.loads(path.read_text())
    lanes = []
    for key, file, name, about in LANES:
        if key in SQ_COMPARE and (RESULTS / file).exists():
            lanes.append(lane_summary(key, name, about, json.loads((RESULTS / file).read_text()), test))
    lanes.append(lane_summary("sq_student", "Jev through DSPy",
                              "The 12 original questions as one dspy.Predict with typed outputs, sent to Jev by DSPy. No optimization",
                              sq["student"], test))
    reanchor = json.loads((RESULTS / "reanchor.json").read_text()) if (RESULTS / "reanchor.json").exists() else None
    if reanchor:
        lanes.append(lane_summary("sq_reanchor", "Jev through DSPy + ReAnchor",
                                  "The same Predict after DSPy's ReAnchor fitted a cut-off per category and a weight per label on the 132 train/val emails. No new questions",
                                  reanchor, test))
    lanes.append(lane_summary("sq_program", "Jev through DSPy + side questions",
                              "The same Predict after SideQuestions, using the 132 train/val emails",
                              sq["program"], test))

    gold = {t["id"]: t for t in test}
    before = {r["id"]: r for r in sq["student"]["rows"]}
    changes = []
    for r in sq["program"]["rows"]:
        b, t = before[r["id"]], gold[r["id"]]
        if "pred" not in r or "pred" not in b:
            continue
        g = flat({"urgency": t["gold"]["urgency"], "sentiment": t["gold"]["sentiment"],
                  "categories": [c for c in CATEGORIES if t["gold"]["categories"][c]]})
        old, new = flat(b["pred"]), flat(r["pred"])
        diffs = [{"field": f, "before": old[f], "after": new[f], "gold": g[f]} for f in g if old[f] != new[f]]
        if diffs:
            changes.append({"id": r["id"], "message": t["message"], "diffs": diffs})

    page = {
        "generated": date.today().isoformat(),
        "categories": CATEGORIES,
        "gold_counts": {c: sum(t["gold"]["categories"][c] for t in test) for c in CATEGORIES},
        "lanes": lanes,
        "questions": QUESTIONS,
        "instructions": sq["instructions"],
        "report": sq["report"],
        "optimization": sq["program"]["summary"]["optimization"],
        "changes": changes,
        "reanchor": reanchor and {"report": reanchor["report"], "optimization": reanchor["summary"]["optimization"]},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(page, separators=(",", ":")))
    print(f"wrote {out_path} ({out_path.stat().st_size // 1024} KB, {len(changes)} emails changed)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", type=Path, default=SITE)
    site = ap.parse_args().site
    main(site / "intro" / "data.json")
    side_questions_page(site / "side-questions" / "data.json")
