"""
Synthetic Data Generation Module for DataTrust
Uses SDV 2.2 API:
  - Metadata.detect_from_dataframes({'table': df})
  - synthesizer.fit({'table': df})
  - synthesizer.sample(n)['table']

Generators:
  1. Gaussian Copula (primary, low-memory, fast)
  2. CTGAN (reduced epochs=20, batch_size=500, CPU)

Processes datasets sequentially to conserve RAM.
"""

import os
import sys
import gc
import json
import logging
import warnings
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("SyntheticGenerator")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_REAL_DIR = os.path.join(BASE_DIR, "data", "real")
GC_DIR = os.path.join(BASE_DIR, "data", "synthetic", "gaussian_copula")
CTGAN_DIR = os.path.join(BASE_DIR, "data", "synthetic", "ctgan")
METADATA_FILE = os.path.join(BASE_DIR, "data", "dataset_metadata.json")

os.makedirs(GC_DIR, exist_ok=True)
os.makedirs(CTGAN_DIR, exist_ok=True)

DATASET_CONFIGS = [
    {"file_name": "titanic.csv",            "num_rows": 1500, "ctgan_batch": 500},
    {"file_name": "breast_cancer.csv",       "num_rows": 1000, "ctgan_batch": 350},
    {"file_name": "wine_quality.csv",        "num_rows": 1000, "ctgan_batch": 200},
    {"file_name": "student_performance.csv", "num_rows": 1000, "ctgan_batch": 500},
    {"file_name": "heart_disease.csv",       "num_rows": 800,  "ctgan_batch": 200},
]


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Remove problematic columns, fill missing values, ensure workable types."""
    df = df.copy()
    # Drop columns with >70% null values
    null_thresh = 0.7
    df = df.loc[:, df.isnull().mean() < null_thresh]
    # Fill numeric NaN with median
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())
    # Fill categorical NaN with mode
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    for c in cat_cols:
        mode_val = df[c].mode()
        df[c] = df[c].fillna(mode_val.iloc[0] if len(mode_val) > 0 else "Unknown")
        df[c] = df[c].astype(str)
    # Remove constant columns
    df = df.loc[:, df.nunique() > 1]
    return df


def generate_gaussian_copula(df: pd.DataFrame, table_name: str, num_rows: int) -> pd.DataFrame:
    """Generate synthetic data using Gaussian Copula via SDV 2.2."""
    from sdv.metadata import Metadata
    from sdv.single_table import GaussianCopulaSynthesizer

    logger.info(f"  [GC] Fitting Gaussian Copula on {len(df)} rows...")
    meta = Metadata.detect_from_dataframes({table_name: df})
    synth = GaussianCopulaSynthesizer(meta)
    synth.fit({table_name: df})
    result = synth.sample(num_rows=num_rows)[table_name]
    logger.info(f"  [GC] Generated {len(result)} synthetic rows.")
    # Clean up
    del synth, meta
    gc.collect()
    return result


def generate_ctgan(df: pd.DataFrame, table_name: str, num_rows: int, batch_size: int) -> pd.DataFrame:
    """Generate synthetic data using CTGAN via SDV 2.2 (CPU, reduced epochs)."""
    from sdv.metadata import Metadata
    from sdv.single_table import CTGANSynthesizer

    logger.info(f"  [CTGAN] Fitting CTGAN (epochs=20, batch_size={batch_size}) on {len(df)} rows...")
    meta = Metadata.detect_from_dataframes({table_name: df})
    synth = CTGANSynthesizer(meta, epochs=20, batch_size=batch_size)
    synth.fit({table_name: df})
    result = synth.sample(num_rows=num_rows)[table_name]
    logger.info(f"  [CTGAN] Generated {len(result)} synthetic rows.")
    del synth, meta
    gc.collect()
    return result


def process_dataset(config: dict, generation_log: list):
    fname = config["file_name"]
    num_rows = config["num_rows"]
    batch_size = config["ctgan_batch"]
    stem = fname.replace(".csv", "")
    real_path = os.path.join(DATA_REAL_DIR, fname)

    if not os.path.exists(real_path):
        logger.warning(f"Source file not found: {real_path}. Skipping.")
        return

    logger.info(f"\n{'='*60}")
    logger.info(f"Processing: {fname}")
    logger.info(f"{'='*60}")

    df = pd.read_csv(real_path, low_memory=False)
    df = clean_dataframe(df)
    table_name = stem
    logger.info(f"  Cleaned shape: {df.shape}")

    # Gaussian Copula
    gc_out_path = os.path.join(GC_DIR, f"{stem}_synthetic_gc.csv")
    gc_status = "SKIPPED"
    gc_rows = 0
    try:
        gc_df = generate_gaussian_copula(df, table_name, num_rows)
        gc_df.to_csv(gc_out_path, index=False)
        gc_status = "SUCCESS"
        gc_rows = len(gc_df)
        logger.info(f"  [GC] Saved to {gc_out_path}")
    except Exception as e:
        logger.error(f"  [GC] FAILED for {fname}: {e}")
        gc_status = f"FAILED: {str(e)[:100]}"
    finally:
        gc.collect()

    # CTGAN
    ctgan_out_path = os.path.join(CTGAN_DIR, f"{stem}_synthetic_ctgan.csv")
    ctgan_status = "SKIPPED"
    ctgan_rows = 0
    try:
        ctgan_df = generate_ctgan(df, table_name, num_rows, batch_size)
        ctgan_df.to_csv(ctgan_out_path, index=False)
        ctgan_status = "SUCCESS"
        ctgan_rows = len(ctgan_df)
        logger.info(f"  [CTGAN] Saved to {ctgan_out_path}")
    except Exception as e:
        logger.error(f"  [CTGAN] FAILED for {fname}: {e}")
        ctgan_status = f"FAILED: {str(e)[:100]}"
    finally:
        gc.collect()

    generation_log.append({
        "source_file": fname,
        "real_rows": int(len(df)),
        "real_columns": int(len(df.columns)),
        "gaussian_copula": {"status": gc_status, "output": gc_out_path, "rows_generated": gc_rows},
        "ctgan": {"status": ctgan_status, "output": ctgan_out_path, "rows_generated": ctgan_rows},
    })
    del df
    gc.collect()


def main():
    logger.info("Starting synthetic data generation pipeline...")
    generation_log = []

    for config in DATASET_CONFIGS:
        process_dataset(config, generation_log)

    gen_log_path = os.path.join(BASE_DIR, "data", "generation_log.json")
    with open(gen_log_path, "w", encoding="utf-8") as f:
        json.dump(generation_log, f, indent=4)

    logger.info(f"\n{'='*60}")
    logger.info("Generation Summary:")
    for entry in generation_log:
        gc_s = entry["gaussian_copula"]["status"]
        ct_s = entry["ctgan"]["status"]
        logger.info(f"  {entry['source_file']}: GC={gc_s}, CTGAN={ct_s}")
    logger.info(f"\nGeneration log saved to {gen_log_path}")


if __name__ == "__main__":
    main()
