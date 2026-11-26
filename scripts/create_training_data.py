"""
Training Dataset Creator for DataTrust.

Loads real datasets and their synthetic counterparts, extracts
statistical fingerprints for sub-windows of rows, and assembles
a labelled dataset for ML training.

Labels:
  0 = REAL
  1 = SYNTHETIC

Splitting strategy: source-dataset-aware GroupShuffleSplit to prevent
data leakage between training and test sets.
"""

import os
import sys
import json
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Allow imports from project root
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from src.feature_extraction import extract_features, FEATURE_NAMES

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TrainingDataCreator")

DATA_REAL_DIR = os.path.join(BASE_DIR, "data", "real")
GC_DIR = os.path.join(BASE_DIR, "data", "synthetic", "gaussian_copula")
CTGAN_DIR = os.path.join(BASE_DIR, "data", "synthetic", "ctgan")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

WINDOW_SIZE = 100   # Rows per fingerprint window
STRIDE = 50         # Step between windows (overlapping for more samples)
MIN_WINDOW = 50     # Minimum rows to compute features


def windows_from_df(df: pd.DataFrame, source_id: str, label: int, generator: str) -> list:
    """
    Slide a window over the DataFrame rows and extract features for each window.
    Returns list of dicts: {feature_name: value, ..., 'label': int, 'source': str, 'generator': str}
    """
    rows = []
    n = len(df)
    if n < MIN_WINDOW:
        # Use entire frame as one sample
        try:
            feats = extract_features(df)
            row = dict(feats)
            row["label"] = label
            row["source"] = source_id
            row["generator"] = generator
            rows.append(row)
        except Exception as e:
            logger.warning(f"Feature extraction failed for small df: {e}")
        return rows

    for start in range(0, n - MIN_WINDOW + 1, STRIDE):
        end = min(start + WINDOW_SIZE, n)
        window = df.iloc[start:end].copy()
        try:
            feats = extract_features(window)
            row = dict(feats)
            row["label"] = label
            row["source"] = source_id
            row["generator"] = generator
            rows.append(row)
        except Exception as e:
            logger.warning(f"Feature extraction failed: {e}")

    return rows


def collect_all_samples() -> pd.DataFrame:
    all_rows = []

    real_files = [f for f in os.listdir(DATA_REAL_DIR) if f.endswith(".csv")]
    logger.info(f"Found {len(real_files)} real datasets.")

    for fname in real_files:
        stem = fname.replace(".csv", "")
        source_id = f"real_{stem}"

        # Real samples
        real_path = os.path.join(DATA_REAL_DIR, fname)
        try:
            df_real = pd.read_csv(real_path, low_memory=False)
            df_real = df_real.select_dtypes(include=[np.number, object])
            rows = windows_from_df(df_real, source_id, label=0, generator="real")
            all_rows.extend(rows)
            logger.info(f"  REAL '{stem}': extracted {len(rows)} fingerprints from {len(df_real)} rows")
        except Exception as e:
            logger.error(f"  REAL '{stem}' failed: {e}")

        # Gaussian Copula synthetic samples
        gc_path = os.path.join(GC_DIR, f"{stem}_synthetic_gc.csv")
        if os.path.exists(gc_path):
            try:
                df_gc = pd.read_csv(gc_path, low_memory=False)
                rows = windows_from_df(df_gc, source_id, label=1, generator="gaussian_copula")
                all_rows.extend(rows)
                logger.info(f"  GC   '{stem}': extracted {len(rows)} fingerprints from {len(df_gc)} rows")
            except Exception as e:
                logger.error(f"  GC '{stem}' failed: {e}")

        # CTGAN synthetic samples
        ctgan_path = os.path.join(CTGAN_DIR, f"{stem}_synthetic_ctgan.csv")
        if os.path.exists(ctgan_path):
            try:
                df_ct = pd.read_csv(ctgan_path, low_memory=False)
                rows = windows_from_df(df_ct, source_id, label=1, generator="ctgan")
                all_rows.extend(rows)
                logger.info(f"  CTGAN'{stem}': extracted {len(rows)} fingerprints from {len(df_ct)} rows")
            except Exception as e:
                logger.error(f"  CTGAN '{stem}' failed: {e}")

    return pd.DataFrame(all_rows)


def main():
    logger.info("Starting training dataset creation...")
    df_all = collect_all_samples()
    logger.info(f"Total fingerprint samples: {len(df_all)}  (REAL={int((df_all['label']==0).sum())}, SYNTHETIC={int((df_all['label']==1).sum())})")

    # Save full dataset
    full_path = os.path.join(PROCESSED_DIR, "fingerprints_all.csv")
    df_all.to_csv(full_path, index=False)
    logger.info(f"Full fingerprint dataset saved: {full_path}")

    # Source-aware train/test split
    X = df_all[FEATURE_NAMES].values
    y = df_all["label"].values
    groups = df_all["source"].values

    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))

    df_train = df_all.iloc[train_idx].reset_index(drop=True)
    df_test = df_all.iloc[test_idx].reset_index(drop=True)

    train_path = os.path.join(PROCESSED_DIR, "train.csv")
    test_path = os.path.join(PROCESSED_DIR, "test.csv")
    df_train.to_csv(train_path, index=False)
    df_test.to_csv(test_path, index=False)

    logger.info(f"Train set: {len(df_train)} samples (sources: {df_train['source'].nunique()} unique)")
    logger.info(f"Test  set: {len(df_test)} samples (sources: {df_test['source'].nunique()} unique)")
    logger.info(f"Train sources: {sorted(df_train['source'].unique())}")
    logger.info(f"Test  sources: {sorted(df_test['source'].unique())}")
    logger.info(f"Files saved:\n  {train_path}\n  {test_path}")

    # Save split metadata
    split_meta = {
        "total_samples": int(len(df_all)),
        "train_samples": int(len(df_train)),
        "test_samples": int(len(df_test)),
        "train_real": int((df_train["label"] == 0).sum()),
        "train_synthetic": int((df_train["label"] == 1).sum()),
        "test_real": int((df_test["label"] == 0).sum()),
        "test_synthetic": int((df_test["label"] == 1).sum()),
        "train_sources": sorted(df_train["source"].unique().tolist()),
        "test_sources": sorted(df_test["source"].unique().tolist()),
        "feature_names": FEATURE_NAMES,
        "window_size": WINDOW_SIZE,
        "stride": STRIDE,
    }
    meta_path = os.path.join(PROCESSED_DIR, "split_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(split_meta, f, indent=4)
    logger.info(f"Split metadata saved: {meta_path}")


if __name__ == "__main__":
    main()
