"""
Stage 2: Layer 1 — stacked gradient-boosting ensemble.

Base models: XGBoost, LightGBM, CatBoost, RandomForest.
Stacking: out-of-fold predictions via TimeSeriesSplit (NOT random KFold —
this dataset is chronological and a random split would leak future rows
into training folds), fed into a Logistic Regression meta-learner.
Base models are then refit on the full training set for deployment.

Evaluation: PR-AUC and recall-at-1%-FPR (accuracy is meaningless on a
3.5%-fraud-rate dataset).

Run:  python train_layer1.py
"""
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import TimeSeriesSplit

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, Pool

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
MODELS.mkdir(parents=True, exist_ok=True)

DROP_COLS = {"TransactionID", "isFraud", "TransactionDT"}
N_FOLDS = 3
RF_TREES = 200
GBM_TREES = 400


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """TransactionDT is seconds-since-reference. Derive cyclical time-of-day
    / day-of-week instead of using the raw counter, which would just let
    the model memorize 'later timestamp = more likely fraud' from the
    chronological split rather than learning real behavioral signal."""
    df = df.copy()
    day = df["TransactionDT"] / (3600 * 24)
    df["hour_of_day"] = ((df["TransactionDT"] / 3600) % 24).astype(np.float32)
    df["day_of_week"] = (day % 7).astype(np.int16)
    return df


def build_matrices(df: pd.DataFrame):
    df = add_time_features(df)
    feature_cols = [c for c in df.columns if c not in DROP_COLS]
    cat_cols = [c for c in feature_cols if str(df[c].dtype) == "category"]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    X_tree = df[feature_cols].copy()  # xgboost / lightgbm / catboost: native category+NaN support

    X_rf = df[feature_cols].copy()
    for c in cat_cols:
        X_rf[c] = X_rf[c].cat.codes.astype(np.int32)  # NaN -> -1
    X_rf[num_cols] = X_rf[num_cols].fillna(-999).astype(np.float32)

    y = df["isFraud"].values.astype(np.int8)
    return X_tree, X_rf, y, feature_cols, cat_cols


def recall_at_fpr(y_true, y_score, target_fpr=0.01):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.searchsorted(fpr, target_fpr, side="right") - 1
    idx = max(idx, 0)
    return float(tpr[idx])


def make_xgb(scale_pos_weight):
    return xgb.XGBClassifier(
        n_estimators=GBM_TREES, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.6, tree_method="hist",
        enable_categorical=True, scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr", n_jobs=-1, random_state=42,
    )


def make_lgb(scale_pos_weight):
    return lgb.LGBMClassifier(
        n_estimators=GBM_TREES, max_depth=-1, num_leaves=64, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.6, scale_pos_weight=scale_pos_weight,
        n_jobs=-1, random_state=42, verbosity=-1,
    )


def make_cat(scale_pos_weight, cat_cols):
    return CatBoostClassifier(
        iterations=GBM_TREES, depth=6, learning_rate=0.05,
        scale_pos_weight=scale_pos_weight, cat_features=cat_cols,
        loss_function="Logloss", eval_metric="PRAUC",
        random_seed=42, verbose=False, thread_count=-1,
    )


def make_rf():
    return RandomForestClassifier(
        n_estimators=RF_TREES, max_depth=14, min_samples_leaf=20,
        class_weight="balanced_subsample", n_jobs=-1, random_state=42,
    )


def to_catboost_frame(df, cat_cols):
    """CatBoost's Pool rejects real NaN in categorical columns ('cat_features
    must be integer or string ... NaN values should be converted to string').
    Cast just the categorical columns to str -- NaN becomes the literal
    string 'nan', which CatBoost treats as its own category consistently
    across train/val since both go through the same cast."""
    out = df.copy()
    for c in cat_cols:
        out[c] = out[c].astype(str)
    return out


def fit_predict_cat(model, X_train, y_train, X_pred, cat_cols):
    train_pool = Pool(to_catboost_frame(X_train, cat_cols), y_train, cat_features=cat_cols)
    model.fit(train_pool)
    pred_pool = Pool(to_catboost_frame(X_pred, cat_cols), cat_features=cat_cols)
    return model.predict_proba(pred_pool)[:, 1]


def main():
    t0 = time.time()
    print("Loading parquet ...")
    train_df = pd.read_parquet(DATA / "train.parquet")
    val_df = pd.read_parquet(DATA / "val.parquet")

    X_tree, X_rf, y, feature_cols, cat_cols = build_matrices(train_df)
    Xv_tree, Xv_rf, yv, _, _ = build_matrices(val_df)
    # align val category codes to train's category dtype (same categories)
    for c in cat_cols:
        Xv_tree[c] = Xv_tree[c].astype(X_tree[c].dtype)

    spw = (y == 0).sum() / max((y == 1).sum(), 1)
    print(f"scale_pos_weight = {spw:.2f}  |  train n={len(y)}  val n={len(yv)}  |  {len(feature_cols)} features")

    tscv = TimeSeriesSplit(n_splits=N_FOLDS)
    oof = {name: np.zeros(len(y)) for name in ["xgb", "lgb", "cat", "rf"]}
    oof_mask = np.zeros(len(y), dtype=bool)  # rows that got an OOF prediction (folds skip the first block)

    for fold, (tr_idx, va_idx) in enumerate(tscv.split(X_tree)):
        print(f"\n--- Fold {fold+1}/{N_FOLDS} (train={len(tr_idx)}, val={len(va_idx)}) ---")
        oof_mask[va_idx] = True

        xt, yt = X_tree.iloc[tr_idx], y[tr_idx]
        xv = X_tree.iloc[va_idx]
        rft, rfv = X_rf.iloc[tr_idx], X_rf.iloc[va_idx]
        fold_spw = (yt == 0).sum() / max((yt == 1).sum(), 1)

        t = time.time()
        m = make_xgb(fold_spw); m.fit(xt, yt)
        oof["xgb"][va_idx] = m.predict_proba(xv)[:, 1]
        print(f"  xgb   done in {time.time()-t:.1f}s")

        t = time.time()
        m = make_lgb(fold_spw); m.fit(xt, yt)
        oof["lgb"][va_idx] = m.predict_proba(xv)[:, 1]
        print(f"  lgb   done in {time.time()-t:.1f}s")

        t = time.time()
        m = make_cat(fold_spw, cat_cols)
        oof["cat"][va_idx] = fit_predict_cat(m, xt, yt, xv, cat_cols)
        print(f"  cat   done in {time.time()-t:.1f}s")

        t = time.time()
        m = make_rf(); m.fit(rft, yt)
        oof["rf"][va_idx] = m.predict_proba(rfv)[:, 1]
        print(f"  rf    done in {time.time()-t:.1f}s")

    # ---- Meta-learner on OOF predictions (rows with no OOF pred excluded) ----
    print("\nFitting meta-learner (logistic regression) on OOF predictions ...")
    meta_X = np.column_stack([oof[k][oof_mask] for k in ["xgb", "lgb", "cat", "rf"]])
    meta_y = y[oof_mask]
    meta = LogisticRegression(max_iter=1000, class_weight="balanced")
    meta.fit(meta_X, meta_y)
    print(f"  meta coefficients (xgb, lgb, cat, rf): {meta.coef_[0]}")

    # ---- Refit base models on FULL train set for deployment ----
    print("\nRefitting base models on full train set for deployment ...")
    final_models = {}
    t = time.time(); final_models["xgb"] = make_xgb(spw).fit(X_tree, y); print(f"  xgb refit {time.time()-t:.1f}s")
    t = time.time(); final_models["lgb"] = make_lgb(spw).fit(X_tree, y); print(f"  lgb refit {time.time()-t:.1f}s")
    t = time.time()
    final_models["cat"] = make_cat(spw, cat_cols)
    fit_predict_cat(final_models["cat"], X_tree, y, X_tree.iloc[:1], cat_cols)  # fit call
    print(f"  cat refit {time.time()-t:.1f}s")
    t = time.time(); final_models["rf"] = make_rf().fit(X_rf, y); print(f"  rf refit {time.time()-t:.1f}s")

    # ---- Score validation set with final models + stacked meta ----
    val_preds = {
        "xgb": final_models["xgb"].predict_proba(Xv_tree)[:, 1],
        "lgb": final_models["lgb"].predict_proba(Xv_tree)[:, 1],
        "cat": final_models["cat"].predict_proba(Pool(to_catboost_frame(Xv_tree, cat_cols), cat_features=cat_cols))[:, 1],
        "rf": final_models["rf"].predict_proba(Xv_rf)[:, 1],
    }
    val_meta_X = np.column_stack([val_preds[k] for k in ["xgb", "lgb", "cat", "rf"]])
    val_stacked = meta.predict_proba(val_meta_X)[:, 1]

    print("\n=== Validation metrics (time-based holdout, chronologically after train) ===")
    metrics = {}
    for name, pred in {**val_preds, "STACKED": val_stacked}.items():
        pr_auc = average_precision_score(yv, pred)
        roc_auc = roc_auc_score(yv, pred)
        rec1 = recall_at_fpr(yv, pred, 0.01)
        metrics[name] = {"pr_auc": pr_auc, "roc_auc": roc_auc, "recall_at_1pct_fpr": rec1}
        print(f"  {name:8s}  PR-AUC={pr_auc:.4f}  ROC-AUC={roc_auc:.4f}  Recall@1%FPR={rec1:.4f}")

    # ---- Save everything ----
    joblib.dump(final_models["xgb"], MODELS / "xgb.joblib")
    joblib.dump(final_models["lgb"], MODELS / "lgb.joblib")
    final_models["cat"].save_model(str(MODELS / "cat.cbm"))
    joblib.dump(final_models["rf"], MODELS / "rf.joblib")
    joblib.dump(meta, MODELS / "meta_lr.joblib")
    joblib.dump({"feature_cols": feature_cols, "cat_cols": cat_cols}, MODELS / "feature_manifest.joblib")

    with open(MODELS / "val_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # Save val-set scored output for the SHAP/adjudication stages
    val_scored = val_df[["TransactionID", "isFraud"]].copy()
    for k, v in val_preds.items():
        val_scored[f"pred_{k}"] = v
    val_scored["pred_stacked"] = val_stacked
    val_scored.to_parquet(MODELS / "val_scored.parquet", index=False)

    print(f"\nAll artifacts saved to {MODELS}")
    print(f"Total time: {(time.time()-t0)/60:.1f} min")


if __name__ == "__main__":
    main()
