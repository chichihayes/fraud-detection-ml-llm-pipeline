"""
Stage 5: End-to-end decision fusion + summary.

Combines Layer 1 (stacked GBM probability) with Layer 2 (LLM adjudication of
the gray zone) into final per-transaction decisions, then reports the
operating picture: how many transactions each layer actually decided, and
how the whole pipeline performs against ground truth.

  score < LOW           -> auto-approve   (Layer 1 only)
  score > HIGH           -> auto-decline   (Layer 1 only)
  LOW <= score <= HIGH   -> Layer 2 decision (approve / decline / escalate_to_human)
                            falls back to "pending_adjudication" if llm_adjudicate.py
                            hasn't been run yet

Run:  python pipeline_summary.py --low 0.02 --high 0.5
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

MODELS = Path(__file__).resolve().parent.parent / "models"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--low", type=float, default=0.02)
    ap.add_argument("--high", type=float, default=0.5)
    args = ap.parse_args()

    val_scored = pd.read_parquet(MODELS / "val_scored.parquet")
    adj_path = MODELS / "adjudications.jsonl"
    adjudications = {}
    if adj_path.exists():
        with open(adj_path) as f:
            for line in f:
                r = json.loads(line)
                adjudications[r["transaction_id"]] = r

    def decide(row):
        if row.pred_stacked < args.low:
            return "auto_approve", "layer1"
        if row.pred_stacked > args.high:
            return "auto_decline", "layer1"
        adj = adjudications.get(int(row.TransactionID))
        if adj is None:
            return "pending_adjudication", "layer2"
        label = {"approve": "llm_approve", "decline": "llm_decline",
                  "escalate_to_human": "escalate_to_human"}[adj["decision"]]
        return label, "layer2"

    decisions = val_scored.apply(decide, axis=1, result_type="expand")
    val_scored["final_decision"], val_scored["decided_by"] = decisions[0], decisions[1]

    n = len(val_scored)
    print("=== Volume by decision path ===")
    counts = val_scored.final_decision.value_counts()
    for label, count in counts.items():
        print(f"  {label:22s} {count:7d}  ({100*count/n:.2f}%)")

    layer1_only = (val_scored.decided_by == "layer1").sum()
    print(f"\nLayer 1 auto-decided {layer1_only}/{n} ({100*layer1_only/n:.1f}%) without touching the LLM.")
    print(f"Gray zone sent to Layer 2: {n - layer1_only} transactions ({100*(n-layer1_only)/n:.1f}%).")

    # Map to a hard pred for confusion-matrix reporting: approve-family = 0, decline-family = 1,
    # anything still pending/escalated is reported separately (not folded into the matrix).
    approve_labels = {"auto_approve", "llm_approve"}
    decline_labels = {"auto_decline", "llm_decline"}
    decided = val_scored[val_scored.final_decision.isin(approve_labels | decline_labels)].copy()
    decided["hard_pred"] = decided.final_decision.isin(decline_labels).astype(int)

    if len(decided):
        cm = confusion_matrix(decided.isFraud, decided.hard_pred)
        tn, fp, fn, tp = cm.ravel()
        precision = tp / (tp + fp) if (tp + fp) else float("nan")
        recall = tp / (tp + fn) if (tp + fn) else float("nan")
        print(f"\n=== Confusion matrix on {len(decided)} finally-decided transactions ===")
        print(f"  TN={tn}  FP={fp}  FN={fn}  TP={tp}")
        print(f"  Precision={precision:.4f}  Recall={recall:.4f}")

    escalated = (val_scored.final_decision == "escalate_to_human").sum()
    pending = (val_scored.final_decision == "pending_adjudication").sum()
    if escalated:
        print(f"\nEscalated to human review: {escalated} ({100*escalated/n:.2f}%) -- excluded from the matrix above.")
    if pending:
        print(f"Pending adjudication (run llm_adjudicate.py): {pending} ({100*pending/n:.2f}%).")

    out_path = MODELS / "final_decisions.parquet"
    val_scored.to_parquet(out_path, index=False)
    print(f"\nSaved full per-transaction decisions to {out_path}")


if __name__ == "__main__":
    main()
