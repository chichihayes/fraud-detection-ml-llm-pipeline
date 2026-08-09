"""
Stage 4: Layer 2 -- LLM adjudication of Layer-1's gray-zone transactions.

Calls OpenRouter's chat-completions API (raw HTTP -- OpenRouter has no
official Python SDK, its wire format is OpenAI-compatible chat completions).
This is deliberately NOT a second classifier competing with the GBM stack:
Layer 1 already carries ~95% of the predictive signal on this dataset (it's
almost entirely anonymized numeric features -- there's nothing "linguistic"
for an LLM to out-perform trees on). The LLM's job here is narrower:

  1. Read the structured SHAP explanation for a transaction sitting between
     the auto-approve and auto-block thresholds.
  2. Apply policy-style judgment a GBM can't express in a loss function
     (e.g. "a missing distance value plus a mismatched email domain is a
     stronger signal together than either alone", or business rules that
     change over time without retraining a model).
  3. Return a structured decision (approve / decline / escalate_to_human)
     with a short human-readable rationale an analyst can read in a queue --
     the artifact a bare GBM probability can't produce.

Requires OPENROUTER_API_KEY. Run:
  python llm_adjudicate.py --limit 25      # smoke test on a few cases first
  python llm_adjudicate.py                 # full gray-zone batch
  python llm_adjudicate.py --model openai/gpt-5   # any OpenRouter model slug
"""
import argparse
import json
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

MODELS = Path(__file__).resolve().parent.parent / "models"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = os.environ.get("OPENROUTER_MODEL", "google/gemini-3.5-flash-lite")

SYSTEM_PROMPT = """You are a fraud-adjudication analyst reviewing transactions that a machine-learning \
ensemble scored as ambiguous (not confidently legitimate, not confidently fraudulent). \
You are given the model's fraud probability and its top SHAP-attributed features \
(each with its raw value and its contribution to the score -- positive pushes toward fraud, \
negative pushes toward legitimate). You do not have access to the raw dataset, only what is given.

Weigh the evidence the way an experienced analyst would: individual weak signals (a missing \
distance field, an uncommon product code) are rarely decisive alone, but several weak signals \
pointing the same direction, especially alongside a moderate-to-high model probability, \
usually are. Escalate to a human when the evidence is genuinely mixed or there isn't enough \
context in the given features to be confident either way -- don't force a decision you can't support.

Note that the feature names are anonymized identifiers from the source dataset (e.g. V-prefixed \
engineered features, C-prefixed counters, D-prefixed time-deltas) with no semantic label attached. \
Reason about their statistical contribution (the SHAP value and its sign/magnitude) rather than \
inventing a meaning for the name itself.

Respond with ONLY a single JSON object, no other text, matching exactly this shape:
{"decision": "approve" | "decline" | "escalate_to_human", "confidence": "low" | "medium" | "high", "rationale": "1-3 sentences citing the specific features that drove the decision"}"""

RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "fraud_adjudication",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "decision": {"type": "string", "enum": ["approve", "decline", "escalate_to_human"]},
                "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
                "rationale": {"type": "string"},
            },
            "required": ["decision", "confidence", "rationale"],
            "additionalProperties": False,
        },
    },
}


def build_user_prompt(case: dict) -> str:
    feature_lines = "\n".join(
        f"  - {f['feature']} = {f['value']!r}  (SHAP contribution: {f['shap_contribution']:+.4f})"
        for f in case["top_features"]
    )
    return f"""Transaction under review:
  - Layer-1 ensemble fraud probability: {case['layer1_probability']:.4f}
  - Transaction amount: {case['amount']}
  - Product code: {case['product_cd']}

Top contributing features (SHAP, ordered by |contribution|):
{feature_lines}

Decide: approve, decline, or escalate_to_human."""


def extract_json(text: str) -> dict:
    """Models that don't honor response_format sometimes wrap JSON in prose
    or a code fence -- pull out the first {...} block rather than assuming
    the whole string is bare JSON."""
    text = text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def adjudicate_case(session: requests.Session, model: str, case: dict) -> dict:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(case)},
        ],
        "response_format": RESPONSE_SCHEMA,  # honored by most OpenRouter providers; ignored (not rejected) by others
        "reasoning": {"enabled": True},
    }
    resp = session.post(OPENROUTER_URL, data=json.dumps(payload), timeout=60)
    resp.raise_for_status()
    body = resp.json()
    if "error" in body:
        return {"decision": "escalate_to_human", "confidence": "low",
                "rationale": f"OpenRouter error, routed to human review: {body['error'].get('message', body['error'])}"}
    content = body["choices"][0]["message"]["content"]
    try:
        return extract_json(content)
    except (json.JSONDecodeError, KeyError):
        return {"decision": "escalate_to_human", "confidence": "low",
                "rationale": f"Could not parse model output as JSON, routed to human review. Raw: {content[:200]}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only adjudicate the first N cases (smoke test)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="any OpenRouter model slug, e.g. openai/gpt-5")
    ap.add_argument("--workers", type=int, default=8, help="concurrent requests (a serial loop would take hours over ~7K gray-zone cases)")
    ap.add_argument("--in-path", default=str(MODELS / "gray_zone_cases.jsonl"))
    ap.add_argument("--out-path", default=str(MODELS / "adjudications.jsonl"))
    args = ap.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("Set OPENROUTER_API_KEY before running this script.")

    cases = []
    with open(args.in_path) as f:
        for line in f:
            cases.append(json.loads(line))
    if args.limit:
        cases = cases[: args.limit]
    print(f"Adjudicating {len(cases)} gray-zone cases with {args.model} (via OpenRouter) ...")

    # A single requests.Session's connection pool is thread-safe for concurrent .post() calls
    session = requests.Session()
    session.headers.update({
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    })

    def run_one(case):
        decision = adjudicate_case(session, args.model, case)
        decision["transaction_id"] = case["transaction_id"]
        decision["layer1_probability"] = case["layer1_probability"]
        decision["true_label"] = case["true_label"]  # offline-eval only, not shown to the model
        return decision

    results = []
    done_count = 0
    print_lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, case): case for case in cases}
        for future in as_completed(futures):
            results.append(future.result())
            with print_lock:
                done_count += 1
                if done_count % 25 == 0 or done_count == len(cases):
                    print(f"  {done_count}/{len(cases)} done")

    with open(args.out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(results)} adjudications to {args.out_path}")

    # Quick offline accuracy check against the (LLM-blind) true label
    decision_to_pred = {"approve": 0, "decline": 1}  # escalations excluded from this check
    correct, scored = 0, 0
    for r in results:
        if r["decision"] not in decision_to_pred:
            continue
        scored += 1
        correct += int(decision_to_pred[r["decision"]] == r["true_label"])
    if scored:
        print(f"Adjudicated-and-decided accuracy (excludes escalations): {correct}/{scored} = {correct/scored:.2%}")
    escalated = sum(1 for r in results if r["decision"] == "escalate_to_human")
    print(f"Escalated to human: {escalated}/{len(results)} ({escalated/len(results):.1%})")


if __name__ == "__main__":
    main()
