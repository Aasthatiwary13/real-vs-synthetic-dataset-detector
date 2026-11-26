"""
Unit tests for feature extraction module.
"""
import sys
import os
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.feature_extraction import extract_features, extract_feature_vector, FEATURE_NAMES


def make_numeric_df(n=200):
    np.random.seed(42)
    return pd.DataFrame({
        "a": np.random.normal(5, 2, n),
        "b": np.random.exponential(2, n),
        "c": np.random.randint(1, 10, n).astype(float),
    })


def make_mixed_df(n=200):
    np.random.seed(0)
    df = make_numeric_df(n)
    df["category"] = np.random.choice(["cat", "dog", "bird"], n)
    df["rare_cat"] = np.random.choice(["common"] * 95 + ["rare"], n, replace=True)
    # Insert some missing values
    idx = np.random.choice(n, 30, replace=False)
    df.loc[idx, "a"] = np.nan
    return df


def make_categorical_only_df(n=100):
    return pd.DataFrame({
        "col1": np.random.choice(["x", "y", "z"], n),
        "col2": np.random.choice(["alpha", "beta"], n),
    })


def make_constant_df(n=50):
    return pd.DataFrame({
        "const": [5.0] * n,
        "vary": np.random.randn(n),
    })


def make_empty_df():
    return pd.DataFrame()


def make_single_row_df():
    return pd.DataFrame({"a": [1.5], "b": [2.3]})


class TestFeatureExtraction:
    def test_returns_all_feature_names(self):
        df = make_numeric_df()
        feats = extract_features(df)
        assert set(feats.keys()) == set(FEATURE_NAMES), "Feature keys mismatch"

    def test_all_values_finite(self):
        df = make_mixed_df()
        feats = extract_features(df)
        for name, val in feats.items():
            assert np.isfinite(val), f"Non-finite value for feature '{name}': {val}"

    def test_missing_value_ratio_correct(self):
        n = 100
        df = pd.DataFrame({"a": [np.nan] * 20 + [1.0] * 80})
        feats = extract_features(df)
        assert abs(feats["missing_value_ratio"] - 0.20) < 0.01

    def test_duplicate_row_fraction(self):
        df = pd.DataFrame({"a": [1, 1, 1, 2, 3], "b": [1, 1, 1, 2, 3]})
        feats = extract_features(df)
        assert feats["duplicate_row_fraction"] > 0.0

    def test_numeric_col_fraction_pure_numeric(self):
        df = make_numeric_df()
        feats = extract_features(df)
        assert feats["numeric_col_fraction"] == 1.0

    def test_numeric_col_fraction_categorical_only(self):
        df = make_categorical_only_df()
        feats = extract_features(df)
        assert feats["numeric_col_fraction"] == 0.0

    def test_works_with_mixed_dataset(self):
        df = make_mixed_df()
        feats = extract_features(df)
        assert isinstance(feats, dict)
        assert len(feats) == len(FEATURE_NAMES)

    def test_handles_constant_column(self):
        df = make_constant_df()
        feats = extract_features(df)
        # Should not raise, should return finite values
        for v in feats.values():
            assert np.isfinite(v)

    def test_handles_categorical_only(self):
        df = make_categorical_only_df()
        feats = extract_features(df)
        for v in feats.values():
            assert np.isfinite(v)

    def test_handles_single_row(self):
        df = make_single_row_df()
        feats = extract_features(df)
        assert isinstance(feats, dict)

    def test_handles_empty_dataframe(self):
        df = make_empty_df()
        feats = extract_features(df)
        # All should be 0.0 fallback
        for v in feats.values():
            assert np.isfinite(v)

    def test_feature_vector_shape(self):
        df = make_mixed_df()
        vec = extract_feature_vector(df)
        assert vec.shape == (len(FEATURE_NAMES),)
        assert vec.dtype == np.float64

    def test_rare_category_ratio(self):
        n = 200
        df = pd.DataFrame({
            "cat": ["common"] * 190 + ["rare1"] * 5 + ["rare2"] * 5
        })
        feats = extract_features(df)
        assert feats["rare_category_ratio"] > 0.0

    def test_benford_chi2_finite(self):
        np.random.seed(7)
        df = pd.DataFrame({"vals": np.random.exponential(100, 300)})
        feats = extract_features(df)
        assert np.isfinite(feats["benford_chi2"])

    def test_outlier_fraction_expected(self):
        # Create DataFrame with known outliers embedded in a spread column
        # so IQR > 1e-10 threshold is met
        np.random.seed(42)
        base = list(np.random.normal(5, 1, 100))  # spread: IQR > 0
        outliers = [1000.0] * 10                   # extreme outliers
        df = pd.DataFrame({"x": base + outliers})
        feats = extract_features(df)
        assert feats["outlier_fraction"] > 0.0
