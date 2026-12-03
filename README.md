# DSPy vs Jev

The experiments behind [ai.rhyslindmark.com/dspy](https://ai.rhyslindmark.com/dspy/): the [intro](https://ai.rhyslindmark.com/dspy/intro/) and [side questions](https://ai.rhyslindmark.com/dspy/side-questions/) pages.

Kevin Madura's AI Engineer workshop
[DSPy is All You Need](https://github.com/kmad/aie)
([talk](https://www.youtube.com/watch?v=-cKUW6n8hBU)) ends by optimizing a
facility-support email classifier with GEPA. This repo runs that program and
TypeSafe's [Jev](https://docs.typesafe.ai) on the same 68 held-out emails with
the same metric.

| Lane | What it is | Script |
|---|---|---|
| DSPy | kmad's 3 `ChainOfThought` modules, zero-shot, on DeepSeek V4.1 Flash | `run_dspy.py baseline` |
| DSPy + GEPA | The same program after GEPA (`auto="light"`) learns from 66 train + 66 val emails | `run_dspy.py gepa` |
| Jev | 12 questions in one request (2 Choices, 10 Nouls), written once, never tuned | `run_jev.py` |
| Jev + learned thresholds | The same Jev answers; code learns a threshold per category and a weight per label from the same 132 emails | `run_jev.py --split train/val`, then `tune_jev.py` |
| Jev, 7 questions rewritten | Questions wrong on 8+ train emails rewritten after reading the 66 train emails (`QUESTIONS_V2`); val checked once, then test | `run_jev.py --v2` (all three splits) |
| Jev, rewritten + learned thresholds | The rewritten questions plus thresholds learned from train/val | `tune_jev.py --v2` |
| Jev through DSPy | The 12 original questions as one `dspy.Predict` with `dspy.experimental` Choice/Noul outputs, on `dspy.LM("typesafe:jev-1.14.0")` | `run_side_questions.py` |
| Jev through DSPy + ReAnchor | The same Predict after DSPy's `ReAnchor` fits a cut-off per category and a weight per label on the same 132 emails; no new questions, no LLM | `run_reanchor.py` |
| Jev through DSPy + side questions | The same Predict after cmpnd's [SideQuestions](https://github.com/cmpnd-ai/dspy-side-questions) optimizer (reflection on DeepSeek V4.1 Flash) learns from the same 132 emails | `run_side_questions.py` |

## Run it

```bash
cp .env.example .env                      # add TYPESAFE_API_KEY and OPENROUTER_API_KEY
uv sync                                   # Python 3.12 + dspy + typesafe-sdk
uv run python run_jev.py                  # ~1 s, ~$0.004
uv run python run_jev.py --split train && uv run python run_jev.py --split val
uv run python tune_jev.py                 # no API calls
uv run python run_dspy.py baseline        # ~1 min, ~$0.02
uv run python run_dspy.py gepa            # ~25 min, ~$0.23 on DeepSeek V4.1 Flash
uv run python run_side_questions.py      # SideQuestions: compile on train/val, then test
uv run python run_reanchor.py            # ReAnchor calibration only, ~1 min
uv run python build_page.py --site out/  # writes out/intro/data.json and out/side-questions/data.json
```

## Files

| File | What it is |
|---|---|
| `common.py` | The workshop's split (seed 0, 66 / 66 / 68) and metric, model names and prices |
| `questions.py` | Every Jev question, in one place |
| `run_dspy.py` | The workshop's DSPy program and GEPA settings, with per-email timing and token counts |
| `run_jev.py`, `tune_jev.py` | Jev's lane, and the thresholds learned from train/val |
| `run_side_questions.py` | The SideQuestions lanes: the typed signature, the optimizer, and test-set evaluation |
| `build_page.py` | Packs `results/` into each page's `data.json` |
| `results/` | Per-email predictions and a summary for each lane |
| `data/facility_support.json` | Meta's [facility-support-analyzer](https://github.com/meta-llama/llama-prompt-ops/tree/main/use-cases/facility-support-analyzer) set from llama-prompt-ops (MIT) |

The DSPy program, metric and GEPA setup come from
[kmad/aie](https://github.com/kmad/aie) (MIT, © 2025 Kevin Madura), which follows
DSPy's [GEPA facility-support tutorial](https://dspy.ai/tutorials/gepa_facilitysupportanalyzer/).
