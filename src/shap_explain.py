"""
Stage 3: SHAP explanations for gray-zone transactions.

Only transactions whose stacked Layer-1 probability falls in [LOW, HIGH]
get a SHAP explanation — that's the whole point of the two-layer design:
we don't want to pay for explanation + LLM adjudication on the ~95% of
transactions Layer 1 is already confident about.

Uses the XGBoost model's TreeExplainer (fast, exact for tree ensembles) as
the representative explainer — it's the base model most correlated with the
stacked meta-learner's decision in practice, and a single explainer keeps
the adjudication prompt focused rather than reconciling four SHAP vectors.

Run:  python shap_explain.py --low 0.02 --high 0.5
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

from train_layer1 import build_matrices, DROP_COLS  # reuse identical feature engineering

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
TOP_K = 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--low", type=float, default=0.02, help="lower bound of gray zone")
    ap.add_argument("--high", type=float, default=0.5, help="upper bound of gray zone")
    args = ap.parse_args()

    print("Loading models + validation set ...")
    manifest = joblib.load(MODELS / "feature_manifest.joblib")
    feature_cols, cat_cols = manifest["feature_cols"], manifest["cat_cols"]
    xgb_model = joblib.load(MODELS / "xgb.joblib")

    val_df = pd.read_parquet(DATA / "val.parquet")
    val_scored = pd.read_parquet(MODELS / "val_scored.parquet")

    gray = val_scored[
        (val_scored.pred_stacked >= args.low) & (val_scored.pred_stacked <= args.high)
    ]
    print(f"Gray zone [{args.low}, {args.high}]: {len(gray)} / {len(val_scored)} "
          f"transactions ({100*len(gray)/len(val_scored):.2f}%)")
    if len(gray) == 0:
        print("No transactions in gray zone — widen --low/--high.")
        return

    gray_ids = set(gray.TransactionID)
    gray_df = val_df[val_df.TransactionID.isin(gray_ids)].copy()
    X_tree, _, y, _, _ = build_matrices(gray_df)

    print("Computing SHAP values (TreeExplainer on XGBoost) ...")
    explainer = shap.TreeExplainer(xgb_model)
    # For a categorical-enabled XGBoost model, SHAP needs the same encoded frame the model saw
    sv = explainer.shap_values(X_tree)
    # expected_value can come back as a plain numpy scalar (not wrapped in a
    # list/array) -- np.ravel() handles scalar, list, and array uniformly
    base_value = float(np.ravel(explainer.expected_value)[0])

    records = []
    for i, (_, row) in enumerate(gray_df.iterrows()):
        tid = int(row.TransactionID)
        stacked_prob = float(gray.loc[gray.TransactionID == tid, "pred_stacked"].iloc[0])
        row_shap = sv[i]
        order = np.argsort(-np.abs(row_shap))[:TOP_K]
        top_features = []
        for idx in order:
            fname = X_tree.columns[idx]
            # feature raw values come from X_tree, not gray_df/row -- X_tree carries the
            # engineered columns (hour_of_day, day_of_week, *_freq, *_isna) that build_matrices
            # adds and gray_df never had; they share the same row order/index, so .iloc[i] aligns
            raw_val = X_tree[fname].iloc[i]
            if pd.isna(raw_val):
                raw_val = None
            elif isinstance(raw_val, (np.floating, float)):
                raw_val = round(float(raw_val), 4)
            elif isinstance(raw_val, (np.integer, int)):
                raw_val = int(raw_val)
            else:
                raw_val = str(raw_val)
            top_features.append({
                "feature": fname,
                "value": raw_val,
                "shap_contribution": round(float(row_shap[idx]), 4),
            })
        records.append({
            "transaction_id": tid,
            "true_label": int(row.isFraud),  # kept for offline eval only; NOT shown to the LLM
            "layer1_probability": round(stacked_prob, 4),
            "base_rate_logit": round(base_value, 4),
            "amount": float(row.TransactionAmt) if "TransactionAmt" in row else None,
            "product_cd": str(row.ProductCD) if "ProductCD" in row and pd.notna(row.ProductCD) else None,
            "top_features": top_features,
        })

    out_path = MODELS / "gray_zone_cases.jsonl"
    with open(out_path, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {len(records)} gray-zone case explanations to {out_path}")


if __name__ == "__main__":
    main()
