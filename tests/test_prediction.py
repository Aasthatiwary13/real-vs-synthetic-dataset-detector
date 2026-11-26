"""
Unit tests for prediction pipeline and data validation.
"""
import sys
import os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

BASE_DIR = os.path.join(os.path.dirname(__file__), "..")
MODELS_DIR = os.path.join(BASE_DIR, "models")


class TestDataValidation:
    """Test CSV validation and edge-case input handling."""

    def test_reads_valid_csv(self, tmp_path):
        csv_content = "a,b,c\n1,2,3\n4,5,6\n"
        p = tmp_path / "test.csv"
        p.write_text(csv_content)
        df = pd.read_csv(p)
        assert len(df) == 2
        assert list(df.columns) == ["a", "b", "c"]

    def test_handles_all_null_column(self):
        df = pd.DataFrame({"a": [np.nan, np.nan, np.nan], "b": [1.0, 2.0, 3.0]})
        from src.feature_extraction import extract_features
        feats = extract_features(df)
        assert "missing_value_ratio" in feats
        assert feats["missing_value_ratio"] > 0.0

    def test_handles_single_column(self):
        df = pd.DataFrame({"x": np.random.randn(50)})
        from src.feature_extraction import extract_features
        feats = extract_features(df)
        # mean_abs_correlation requires 2+ cols – should return 0 without crash
        assert feats["mean_abs_correlation"] == 0.0

    def test_handles_high_null_ratio(self):
        df = pd.DataFrame({"a": [np.nan] * 95 + [1.0, 2.0, 3.0, 4.0, 5.0],
                           "b": np.random.randn(100)})
        from src.feature_extraction import extract_features
        feats = extract_features(df)
        assert np.isfinite(feats["missing_value_ratio"])

    def test_handles_all_duplicates(self):
        df = pd.DataFrame({"a": [1.0] * 50, "b": ["x"] * 50})
        from src.feature_extraction import extract_features
        feats = extract_features(df)
        assert feats["duplicate_row_fraction"] > 0.5

    def test_large_dataframe(self):
        """Ensure feature extraction completes on a 10,000-row dataset."""
        import time
        df = pd.DataFrame(np.random.randn(10000, 10),
                          columns=[f"col_{i}" for i in range(10)])
        from src.feature_extraction import extract_features
        t0 = time.time()
        feats = extract_features(df)
        elapsed = time.time() - t0
        assert elapsed < 10.0, f"Feature extraction too slow: {elapsed:.2f}s"
        assert isinstance(feats, dict)


class TestPredictionPipeline:
    """Test inference pipeline if the model artifacts exist."""

    def model_artifacts_present(self):
        return all(os.path.exists(os.path.join(MODELS_DIR, f))
                   for f in ["random_forest_model.joblib", "scaler.joblib", "feature_columns.json"])

    def test_model_artifacts_exist_or_skip(self):
        if not self.model_artifacts_present():
            pytest.skip("Model artifacts not yet trained. Run the training pipeline first.")
        assert True

    def test_prediction_returns_correct_keys(self):
        if not self.model_artifacts_present():
            pytest.skip("Model not trained yet.")
        from src.prediction import predict
        df = pd.DataFrame(np.random.randn(100, 5), columns=[f"c{i}" for i in range(5)])
        result = predict(df)
        assert "label" in result
        assert "label_text" in result
        assert "probability_real" in result
        assert "probability_synthetic" in result
        assert result["label"] in [0, 1]
        assert result["label_text"] in ["REAL", "SYNTHETIC"]
        assert 0.0 <= result["probability_real"] <= 1.0
        assert 0.0 <= result["probability_synthetic"] <= 1.0

    def test_probabilities_sum_to_one(self):
        if not self.model_artifacts_present():
            pytest.skip("Model not trained yet.")
        from src.prediction import predict
        df = pd.DataFrame(np.random.randn(100, 5), columns=[f"c{i}" for i in range(5)])
        result = predict(df)
        total = result["probability_real"] + result["probability_synthetic"]
        assert abs(total - 1.0) < 1e-6

    def test_prediction_on_categorical_dataset(self):
        if not self.model_artifacts_present():
            pytest.skip("Model not trained yet.")
        from src.prediction import predict
        df = pd.DataFrame({
            "gender": np.random.choice(["M", "F"], 50),
            "category": np.random.choice(["A", "B", "C"], 50),
        })
        result = predict(df)
        assert result["label"] in [0, 1]
