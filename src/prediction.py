"""
Inference Pipeline for DataTrust.

Loads the trained Random Forest model, scaler, and feature column list
and provides a predict() function that takes a pandas DataFrame and
returns REAL/SYNTHETIC prediction with probability.
"""

import os
import sys
import json
import logging
import numpy as np
import pandas as pd
import joblib

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from src.feature_extraction import extract_features, FEATURE_NAMES

logger = logging.getLogger("Prediction")
MODELS_DIR = os.path.join(BASE_DIR, "models")


def load_model_artifacts():
    """Load model, scaler, and feature column list from models/ directory."""
    model_path  = os.path.join(MODELS_DIR, "random_forest_model.joblib")
    scaler_path = os.path.join(MODELS_DIR, "scaler.joblib")
    cols_path   = os.path.join(MODELS_DIR, "feature_columns.json")

    missing = [p for p in [model_path, scaler_path, cols_path] if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            f"Model artifacts not found: {missing}\n"
            "Run the training pipeline first:\n"
            "  python scripts/generate_synthetic.py\n"
            "  python scripts/create_training_data.py\n"
            "  python scripts/train_model.py"
        )

    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    with open(cols_path) as f:
        feature_cols = json.load(f)

    return model, scaler, feature_cols


def predict(df: pd.DataFrame) -> dict:
    """
    Predict whether a DataFrame is REAL or SYNTHETIC.

    Returns:
        dict with keys:
          - label: 0 (REAL) or 1 (SYNTHETIC)
          - label_text: "REAL" or "SYNTHETIC"
          - probability_real: float [0..1]
          - probability_synthetic: float [0..1]
          - features: dict of extracted fingerprints
          - important_features: sorted list of (feature_name, importance) tuples
    """
    model, scaler, feature_cols = load_model_artifacts()

    # Extract features using the same logic as training
    feats = extract_features(df)
    feat_vector = np.array([feats.get(name, 0.0) for name in feature_cols]).reshape(1, -1)

    # Apply scaler if needed (Random Forest doesn't need it, but keep consistent)
    # Note: RF was trained without scaler, so we pass raw features
    prob = model.predict_proba(feat_vector)[0]
    pred_label = int(model.predict(feat_vector)[0])
    label_text = "REAL" if pred_label == 0 else "SYNTHETIC"

    # Feature importances
    fi = {}
    if hasattr(model, "feature_importances_"):
        for i, name in enumerate(feature_cols):
            fi[name] = float(model.feature_importances_[i])
    important_features = sorted(fi.items(), key=lambda x: x[1], reverse=True)[:10]

    return {
        "label": pred_label,
        "label_text": label_text,
        "probability_real": float(prob[0]),
        "probability_synthetic": float(prob[1]),
        "features": feats,
        "important_features": important_features,
    }
