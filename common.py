"""Shared setup for the DSPy-vs-Jev comparison.

The dataset split, signatures' labels and metric come from Kevin Madura's
"DSPy is All You Need" workshop (https://github.com/kmad/aie, MIT), which in
turn follows DSPy's GEPA facility-support tutorial. The data is Meta's
facility-support-analyzer set from llama-prompt-ops (MIT): 200 synthetic
support emails, each labeled with urgency, sentiment and 10 yes/no categories.
"""

import json
import os
import random
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

HERE = Path(__file__).parent
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)

load_dotenv(HERE / ".env")  # TYPESAFE_API_KEY, OPENROUTER_API_KEY (see .env.example)
# When checked out inside Rhys's private jev repo, reuse the keys already there.
load_dotenv(HERE.parent / "feedback" / "config" / ".env")
if not os.getenv("OPENROUTER_API_KEY"):
    _site = dotenv_values(HERE.parent.parent / "rhyslindmark-website" / "evals" / ".env")
    if _site.get("OPENROUTER_KEY_JEV_EVAL"):
        os.environ["OPENROUTER_API_KEY"] = _site["OPENROUTER_KEY_JEV_EVAL"]

# DeepSeek V4.1 Flash on OpenRouter: Rhys's default cheap open-weight model,
# picked 2026-11-22; price re-checked on openrouter.ai/api/v1/models 2026-12-03.
# The same model runs the task and GEPA's reflection, so every DSPy number on
# the page is the cheap model on its own (kmad used a stronger reflection LM).
LM_MODEL = "openrouter/deepseek/deepseek-v4.1-flash-1017"
LM_PRICE_PER_M = {"in": 0.02, "out": 0.20}  # USD per 1M tokens, 2026-12-03

# Jev, pinned like labeling/questions.py so results don't drift with the alias.
JEV_MODEL = "jev-1.14.0"
# Measured from this repo's labeling run: 104M input tokens billed $4.37.
JEV_PRICE_PER_M = {"in": 0.042, "out": 0.0}

CATEGORIES = [
    "emergency_repair_services",
    "routine_maintenance_requests",
    "quality_and_safety_concerns",
    "specialized_cleaning_services",
    "general_inquiries",
    "sustainability_and_environmental_practices",
    "training_and_support_requests",
    "cleaning_services_scheduling",
    "customer_feedback_and_complaints",
    "facility_management_issues",
]


def load_splits():
    """kmad's split: shuffle with seed 0, then thirds (66 train / 66 val / 68 test)."""
    raw = json.loads((HERE / "data" / "facility_support.json").read_text())
    items = [
        {"id": i, "message": d["fields"]["input"], "gold": json.loads(d["answer"])}
        for i, d in enumerate(raw)
    ]
    random.Random(0).shuffle(items)
    n = len(items)
    return items[: int(n * 0.33)], items[int(n * 0.33) : int(n * 0.66)], items[int(n * 0.66) :]


# --- kmad's metric: mean of urgency accuracy, sentiment accuracy, and the
# --- share of the 10 categories marked correctly (in or out).

def score_parts(gold, urgency, sentiment, categories):
    categories = set(categories or [])
    cat = sum((k in categories) == bool(v) for k, v in gold["categories"].items()) / len(gold["categories"])
    return {
        "urgency": float(gold["urgency"] == urgency),
        "sentiment": float(gold["sentiment"] == sentiment),
        "categories": cat,
    }


def score(gold, urgency, sentiment, categories):
    p = score_parts(gold, urgency, sentiment, categories)
    return (p["urgency"] + p["sentiment"] + p["categories"]) / 3


def cost(usage_in, usage_out, price):
    return (usage_in * price["in"] + usage_out * price["out"]) / 1e6


def write_json(name, obj):
    path = RESULTS / name
    path.write_text(json.dumps(obj, indent=1))
    print(f"wrote {path.relative_to(HERE)}")
