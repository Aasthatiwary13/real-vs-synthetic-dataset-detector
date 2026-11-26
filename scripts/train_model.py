"""
ML Model Training Pipeline for DataTrust.

Trains three classifiers on the fingerprint feature vectors:
  1. Random Forest (primary model)
  2. Decision Tree
  3. Logistic Regression

Saves the best model and all evaluation metrics to models/ directory.
"""

import os
import sys
import json
import logging
import warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.model_selection import cross_val_score

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ModelTrainer")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE_DIR)

from src.feature_extraction import FEATURE_NAMES

PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def load_data():
    train_path = os.path.join(PROCESSED_DIR, "train.csv")
    test_path = os.path.join(PROCESSED_DIR, "test.csv")
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError(
            "Training data not found. Run scripts/create_training_data.py first."
        )
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)

    # Keep only feature columns + label
    available = [f for f in FEATURE_NAMES if f in df_train.columns]
    if len(available) < len(FEATURE_NAMES):
        logger.warning(f"Missing features: {set(FEATURE_NAMES) - set(available)}")

    X_train = df_train[available].fillna(0).values
    y_train = df_train["label"].values
    X_test  = df_test[available].fillna(0).values
    y_test  = df_test["label"].values

    return X_train, y_train, X_test, y_test, available


def evaluate_model(name, model, X_test, y_test, scaler=None):
    X = scaler.transform(X_test) if scaler else X_test
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)
    auc  = roc_auc_score(y_test, y_prob) if y_prob is not None and len(np.unique(y_test)) > 1 else None
    cm   = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(y_test, y_pred, target_names=["REAL", "SYNTHETIC"])

    logger.info(f"\n{'='*50}")
    logger.info(f"  {name}")
    logger.info(f"  Accuracy:  {acc:.4f}")
    logger.info(f"  Precision: {prec:.4f}")
    logger.info(f"  Recall:    {rec:.4f}")
    logger.info(f"  F1-score:  {f1:.4f}")
    if auc:
        logger.info(f"  ROC-AUC:   {auc:.4f}")
    logger.info(f"\n{report}")

    return {
        "model_name": name,
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "roc_auc": float(auc) if auc else None,
        "confusion_matrix": cm,
    }


def save_feature_importance_plot(model, feature_names, model_name):
    if not hasattr(model, "feature_importances_"):
        return
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(range(len(importances)), importances[indices], color="#6C63FF")
    ax.set_xticks(range(len(importances)))
    ax.set_xticklabels([feature_names[i] for i in indices], rotation=45, ha="right", fontsize=9)
    ax.set_title(f"Feature Importances – {model_name}", fontsize=14, fontweight="bold")
    ax.set_ylabel("Mean Decrease in Impurity")
    plt.tight_layout()
    out_path = os.path.join(MODELS_DIR, "feature_importance.png")
    plt.savefig(out_path, dpi=120)
    plt.close()
    logger.info(f"Feature importance plot saved: {out_path}")


def main():
    logger.info("Loading training data...")
    X_train, y_train, X_test, y_test, feature_names = load_data()
    logger.info(f"Train: {X_train.shape}, Test: {X_test.shape}")
    logger.info(f"Train label balance: REAL={int((y_train==0).sum())}, SYNTHETIC={int((y_train==1).sum())}")
    logger.info(f"Test  label balance: REAL={int((y_test==0).sum())}, SYNTHETIC={int((y_test==1).sum())}")

    # Fit scaler on training data only
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    # Save scaler and feature names
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.joblib"))
    with open(os.path.join(MODELS_DIR, "feature_columns.json"), "w") as f:
        json.dump(feature_names, f, indent=2)
    logger.info("Scaler and feature columns saved.")

    all_metrics = []

    # 1. Logistic Regression (baseline)
    logger.info("\nTraining Logistic Regression...")
    lr = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
    lr.fit(X_train_sc, y_train)
    lr_metrics = evaluate_model("Logistic Regression", lr, X_test_sc, y_test)
    all_metrics.append(lr_metrics)
    joblib.dump(lr, os.path.join(MODELS_DIR, "logistic_regression.joblib"))

    # 2. Decision Tree
    logger.info("\nTraining Decision Tree...")
    dt = DecisionTreeClassifier(max_depth=8, min_samples_split=4, random_state=42)
    dt.fit(X_train, y_train)
    dt_metrics = evaluate_model("Decision Tree", dt, X_test, y_test)
    all_metrics.append(dt_metrics)
    joblib.dump(dt, os.path.join(MODELS_DIR, "decision_tree_model.joblib"))

    # 3. Random Forest (primary model)
    logger.info("\nTraining Random Forest (primary model)...")
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=12, min_samples_split=4,
        min_samples_leaf=2, n_jobs=-1, random_state=42
    )
    rf.fit(X_train, y_train)
    rf_metrics = evaluate_model("Random Forest", rf, X_test, y_test)
    all_metrics.append(rf_metrics)
    joblib.dump(rf, os.path.join(MODELS_DIR, "random_forest_model.joblib"))

    # Cross-validation on Random Forest (using all data)
    X_all = np.vstack([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])
    cv_scores = cross_val_score(rf, X_all, y_all, cv=min(5, len(np.unique(y_all))), scoring="f1")
    logger.info(f"\nRandom Forest CV F1: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Feature importance plot
    save_feature_importance_plot(rf, feature_names, "Random Forest")

    # Feature importances as dict
    fi_dict = {feature_names[i]: float(rf.feature_importances_[i]) for i in range(len(feature_names))}
    fi_sorted = dict(sorted(fi_dict.items(), key=lambda x: x[1], reverse=True))

    # Save all metrics
    final_metrics = {
        "models": all_metrics,
        "primary_model": "Random Forest",
        "primary_model_file": "random_forest_model.joblib",
        "scaler_file": "scaler.joblib",
        "feature_columns_file": "feature_columns.json",
        "cv_f1_mean": float(cv_scores.mean()),
        "cv_f1_std": float(cv_scores.std()),
        "feature_importances": fi_sorted,
        "evaluation_notes": (
            "Evaluation is based on a group-aware train/test split "
            "using source-dataset identity as group. With a small number of "
            "independent source datasets, results should be interpreted with caution."
        )
    }

    metrics_path = os.path.join(MODELS_DIR, "evaluation_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(final_metrics, f, indent=4)
    logger.info(f"\nAll metrics saved: {metrics_path}")

    # Print comparison table
    logger.info("\n" + "="*60)
    logger.info("MODEL COMPARISON SUMMARY")
    logger.info("="*60)
    logger.info(f"{'Model':<25} {'Accuracy':>10} {'F1-Score':>10} {'ROC-AUC':>10}")
    logger.info("-"*60)
    for m in all_metrics:
        auc_str = f"{m['roc_auc']:.4f}" if m["roc_auc"] else "  N/A  "
        logger.info(f"{m['model_name']:<25} {m['accuracy']:>10.4f} {m['f1_score']:>10.4f} {auc_str:>10}")
    logger.info("="*60)
    logger.info(f"\nPrimary model (Random Forest) saved to: {os.path.join(MODELS_DIR, 'random_forest_model.joblib')}")


if __name__ == "__main__":
    main()
