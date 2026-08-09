"""
Stage 1: Feature preparation for the IEEE-CIS fraud dataset.

- Merges train_transaction + train_identity (left join, identity is optional)
- Time-based split (chronological, NOT random) on TransactionDT
- Light feature engineering: missing-indicators for the worst columns,
  frequency-encoding for high-cardinality categoricals, keep raw categoricals
  for CatBoost, numeric passthrough for the rest.
- Writes train/val parquet files that all Layer-1 models train from.

Run:  python prep_features.py
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
# Point this at wherever you unzipped the Kaggle IEEE-CIS Fraud Detection files
# (train_transaction.csv, train_identity.csv, ...), or set RAW_DATA_DIR.
RAW = Path(os.environ.get("RAW_DATA_DIR", ROOT / "raw_data"))
OUT = ROOT / "data"
OUT.mkdir(parents=True, exist_ok=True)

CATEGORICAL_COLS = [
    "ProductCD", "card1", "card2", "card3", "card4", "card5", "card6",
    "addr1", "addr2", "P_emaildomain", "R_emaildomain",
    "M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8", "M9",
    "DeviceType", "DeviceInfo",
    "id_12", "id_13", "id_14", "id_15", "id_16", "id_17", "id_18", "id_19",
    "id_20", "id_21", "id_22", "id_23", "id_24", "id_25", "id_26", "id_27",
    "id_28", "id_29", "id_30", "id_31", "id_32", "id_33", "id_34", "id_35",
    "id_36", "id_37", "id_38",
]

# Columns whose *missingness itself* is informative (from EDA: >70% missing,
# concentrated in specific fraud-correlated patterns)
MISSING_FLAG_COLS = [
    "dist1", "dist2", "D6", "D7", "D8", "D9", "D12", "D13", "D14",
    "M7", "M8", "M9", "R_emaildomain",
]


def load_merged(split: str) -> pd.DataFrame:
    tx = pd.read_csv(RAW / f"{split}_transaction.csv")
    idn_path = RAW / f"{split}_identity.csv"
    if idn_path.exists():
        idn = pd.read_csv(idn_path)
        df = tx.merge(idn, on="TransactionID", how="left")
    else:
        df = tx
    return df


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # has_identity: whether this transaction had any identity/device signal at all
    df["has_identity"] = df["id_01"].notna().astype(np.int8) if "id_01" in df.columns else 0

    # Missingness indicators for the informative-missing columns
    for c in MISSING_FLAG_COLS:
        if c in df.columns:
            df[f"{c}_isna"] = df[c].isna().astype(np.int8)

    # Frequency-encode card1 / addr1 (high-cardinality identifiers) — these
    # behave like "how common is this card/address", not the raw ID
    for c in ["card1", "addr1", "P_emaildomain"]:
        if c in df.columns:
            freq = df[c].value_counts(dropna=False)
            df[f"{c}_freq"] = df[c].map(freq).astype(np.float32)

    # Cast categoricals to pandas 'category' dtype (CatBoost/LightGBM native support)
    for c in CATEGORICAL_COLS:
        if c in df.columns:
            df[c] = df[c].astype("category")

    return df


def time_split(df: pd.DataFrame, val_frac: float = 0.2):
    """Chronological split on TransactionDT — never shuffle this dataset."""
    df = df.sort_values("TransactionDT").reset_index(drop=True)
    cutoff = int(len(df) * (1 - val_frac))
    return df.iloc[:cutoff].copy(), df.iloc[cutoff:].copy()


def main():
    print("Loading + merging train_transaction + train_identity ...")
    df = load_merged("train")
    print(f"  merged shape: {df.shape}")

    print("Engineering features ...")
    df = engineer(df)

    print("Time-based split (80/20, chronological on TransactionDT) ...")
    train_df, val_df = time_split(df, val_frac=0.2)
    print(f"  train: {train_df.shape}, fraud rate: {train_df.isFraud.mean():.4f}")
    print(f"  val:   {val_df.shape}, fraud rate: {val_df.isFraud.mean():.4f}")

    train_df.to_parquet(OUT / "train.parquet", index=False)
    val_df.to_parquet(OUT / "val.parquet", index=False)
    print(f"Saved to {OUT}")


if __name__ == "__main__":
    main()
