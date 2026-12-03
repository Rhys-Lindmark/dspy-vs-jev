"""Record what one DSPy signature turns into: the prompt, the raw reply, the typed result.

    uv run python signature_demo.py   # one LLM call, ~$0.0003; writes results/signature_demo.json

Feeds the "Signatures" section at the top of the page.
"""

import inspect

import dspy

from common import load_splits, write_json
from run_dspy import FacilitySupportAnalyzerUrgency, make_lm


def main():
    _, _, test = load_splits()
    item = min(test, key=lambda t: len(t["message"]))  # the shortest test email keeps the page readable

    lm = make_lm(cache=False)
    program = dspy.ChainOfThought(FacilitySupportAnalyzerUrgency)
    with dspy.context(lm=lm):
        pred = program(message=item["message"])
    call = lm.history[-1]

    # What ChainOfThought did to the signature: it adds a `reasoning` output before the others.
    cot_sig = program.predict.signature
    write_json("signature_demo.json", {
        "source": inspect.getsource(FacilitySupportAnalyzerUrgency),
        "fields": {
            "instructions": FacilitySupportAnalyzerUrgency.instructions,
            "inputs": {k: str(v.annotation) for k, v in FacilitySupportAnalyzerUrgency.input_fields.items()},
            "outputs": {k: str(v.annotation) for k, v in FacilitySupportAnalyzerUrgency.output_fields.items()},
            "cot_outputs": list(cot_sig.output_fields),
        },
        "email_id": item["id"],
        "gold_urgency": item["gold"]["urgency"],
        "messages": call["messages"],
        "raw_reply": call["outputs"][0] if isinstance(call["outputs"][0], str) else call["outputs"][0].get("text"),
        "prediction": {"reasoning": str(pred.reasoning), "urgency": pred.urgency},
        "usage": call.get("usage"),
        "model": call.get("model"),
    })
    print(pred)


if __name__ == "__main__":
    main()
