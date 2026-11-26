"""
Schema-Agnostic Statistical Fingerprint Extractor for DataTrust.

Extracts 15 mathematical fingerprint indicators from any tabular CSV
without depending on column names. The same logic is used at training
time and at inference time to prevent preprocessing drift.

Features extracted:
 1.  mean_of_means           - Normalised average of column means
 2.  std_of_stds             - Average standard deviation across numeric cols
 3.  mean_skewness           - Average skewness (3rd moment)
 4.  mean_kurtosis           - Average kurtosis (4th moment)
 5.  missing_value_ratio     - Global fraction of missing cells
 6.  duplicate_row_fraction  - Fraction of exact duplicate rows
 7.  outlier_fraction        - Fraction of cells beyond 1.5*IQR fences
 8.  mean_abs_correlation    - Mean absolute Pearson correlation
 9.  rare_category_ratio     - Fraction of categories appearing <5% of rows
10.  decimal_precision_mean  - Mean trailing decimal places (synthetic flag)
11.  decimal_precision_std   - Std of decimal places
12.  unique_value_ratio      - Mean ratio of unique values per numeric col
13.  value_range_cv          - Coefficient of variation of value ranges
14.  numeric_col_fraction    - Fraction of numeric columns
15.  benford_chi2            - Chi-squared distance from Benford first-digit law
"""

import numpy as np
import pandas as pd
from scipy import stats


FEATURE_NAMES = [
    "mean_of_means",
    "std_of_stds",
    "mean_skewness",
    "mean_kurtosis",
    "missing_value_ratio",
    "duplicate_row_fraction",
    "outlier_fraction",
    "mean_abs_correlation",
    "rare_category_ratio",
    "decimal_precision_mean",
    "decimal_precision_std",
    "unique_value_ratio",
    "value_range_cv",
    "numeric_col_fraction",
    "benford_chi2",
]


def _safe_float(val, fallback=0.0) -> float:
    """Return float or fallback if None/NaN/Inf."""
    try:
        v = float(val)
        return v if np.isfinite(v) else fallback
    except Exception:
        return fallback


def _get_numeric_cols(df: pd.DataFrame) -> list:
    return df.select_dtypes(include=[np.number]).columns.tolist()


def _get_cat_cols(df: pd.DataFrame) -> list:
    return df.select_dtypes(include=["object", "category", "bool"]).columns.tolist()


def _mean_of_means(df: pd.DataFrame, num_cols: list) -> float:
    if not num_cols:
        return 0.0
    means = [df[c].mean() for c in num_cols if df[c].notna().sum() > 0]
    if not means:
        return 0.0
    grand = np.mean(np.abs(means))
    return _safe_float(grand)


def _std_of_stds(df: pd.DataFrame, num_cols: list) -> float:
    if not num_cols:
        return 0.0
    stds = [df[c].std() for c in num_cols if df[c].notna().sum() > 1]
    if not stds:
        return 0.0
    return _safe_float(np.mean(stds))


def _mean_skewness(df: pd.DataFrame, num_cols: list) -> float:
    if not num_cols:
        return 0.0
    skews = []
    for c in num_cols:
        col = df[c].dropna()
        if len(col) >= 3 and col.std() > 1e-10:
            try:
                skews.append(float(stats.skew(col)))
            except Exception:
                pass
    return _safe_float(np.mean(skews)) if skews else 0.0


def _mean_kurtosis(df: pd.DataFrame, num_cols: list) -> float:
    if not num_cols:
        return 0.0
    kurts = []
    for c in num_cols:
        col = df[c].dropna()
        if len(col) >= 4 and col.std() > 1e-10:
            try:
                kurts.append(float(stats.kurtosis(col)))
            except Exception:
                pass
    return _safe_float(np.mean(kurts)) if kurts else 0.0


def _missing_value_ratio(df: pd.DataFrame) -> float:
    total = df.size
    if total == 0:
        return 0.0
    return _safe_float(df.isnull().sum().sum() / total)


def _duplicate_row_fraction(df: pd.DataFrame) -> float:
    if len(df) == 0:
        return 0.0
    return _safe_float(df.duplicated().sum() / len(df))


def _outlier_fraction(df: pd.DataFrame, num_cols: list) -> float:
    if not num_cols:
        return 0.0
    outlier_flags = []
    for c in num_cols:
        col = df[c].dropna()
        if len(col) < 4:
            continue
        q1, q3 = col.quantile(0.25), col.quantile(0.75)
        iqr = q3 - q1
        if iqr < 1e-10:
            continue
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        frac = ((col < low) | (col > high)).sum() / len(col)
        outlier_flags.append(float(frac))
    return _safe_float(np.mean(outlier_flags)) if outlier_flags else 0.0


def _mean_abs_correlation(df: pd.DataFrame, num_cols: list) -> float:
    if len(num_cols) < 2:
        return 0.0
    try:
        sub = df[num_cols].dropna()
        if len(sub) < 3:
            return 0.0
        corr = sub.corr().abs()
        # Upper triangle excluding diagonal
        mask = np.triu(np.ones(corr.shape), k=1).astype(bool)
        vals = corr.values[mask]
        finite_vals = vals[np.isfinite(vals)]
        return _safe_float(np.mean(finite_vals)) if len(finite_vals) > 0 else 0.0
    except Exception:
        return 0.0


def _rare_category_ratio(df: pd.DataFrame, cat_cols: list) -> float:
    if not cat_cols:
        return 0.0
    rare_fracs = []
    for c in cat_cols:
        col = df[c].dropna()
        if len(col) == 0:
            continue
        freq = col.value_counts(normalize=True)
        rare = (freq < 0.05).sum() / max(len(freq), 1)
        rare_fracs.append(float(rare))
    return _safe_float(np.mean(rare_fracs)) if rare_fracs else 0.0


def _decimal_precision(df: pd.DataFrame, num_cols: list):
    """Return (mean, std) of decimal places across numeric columns."""
    if not num_cols:
        return 0.0, 0.0
    precisions = []
    for c in num_cols:
        col = df[c].dropna().astype(str).head(200)
        for val in col:
            if "." in val:
                decimal_part = val.split(".")[1].rstrip("0")
                precisions.append(len(decimal_part))
            else:
                precisions.append(0)
    if not precisions:
        return 0.0, 0.0
    return _safe_float(np.mean(precisions)), _safe_float(np.std(precisions))


def _unique_value_ratio(df: pd.DataFrame, num_cols: list) -> float:
    if not num_cols:
        return 0.0
    ratios = []
    for c in num_cols:
        col = df[c].dropna()
        if len(col) > 0:
            ratios.append(col.nunique() / len(col))
    return _safe_float(np.mean(ratios)) if ratios else 0.0


def _value_range_cv(df: pd.DataFrame, num_cols: list) -> float:
    if not num_cols:
        return 0.0
    ranges = []
    for c in num_cols:
        col = df[c].dropna()
        if len(col) > 1:
            rng = col.max() - col.min()
            if np.isfinite(rng):
                ranges.append(float(rng))
    if len(ranges) < 2:
        return 0.0
    mu = np.mean(ranges)
    if abs(mu) < 1e-10:
        return 0.0
    return _safe_float(np.std(ranges) / mu)


def _numeric_col_fraction(df: pd.DataFrame) -> float:
    if df.shape[1] == 0:
        return 0.0
    num_cols = df.select_dtypes(include=[np.number]).columns
    return _safe_float(len(num_cols) / df.shape[1])


def _benford_chi2(df: pd.DataFrame, num_cols: list) -> float:
    """
    Compute chi-squared distance from Benford's law first-digit distribution.
    Real-world data tends to follow Benford's law; synthetic data often deviates.
    """
    expected = np.array([np.log10(1 + 1 / d) for d in range(1, 10)])
    all_digits = []
    for c in num_cols:
        col = df[c].dropna().abs()
        col = col[col > 0]
        if len(col) == 0:
            continue
        first_digits = col.astype(str).str.replace(r"[^0-9]", "", regex=True).str[0]
        first_digits = first_digits[first_digits.str.match(r"[1-9]")]
        all_digits.extend(first_digits.astype(int).tolist())

    if len(all_digits) < 30:
        return 0.0

    observed_counts = np.zeros(9)
    for d in all_digits:
        if 1 <= d <= 9:
            observed_counts[d - 1] += 1
    total = observed_counts.sum()
    if total == 0:
        return 0.0
    observed_freq = observed_counts / total
    chi2 = float(np.sum((observed_freq - expected) ** 2 / (expected + 1e-12)))
    return _safe_float(chi2)


def extract_features(df: pd.DataFrame) -> dict:
    """
    Extract all 15 statistical fingerprint features from a DataFrame.
    Returns a dict of feature_name -> float value.
    """
    num_cols = _get_numeric_cols(df)
    cat_cols = _get_cat_cols(df)
    dec_mean, dec_std = _decimal_precision(df, num_cols)

    features = {
        "mean_of_means":          _mean_of_means(df, num_cols),
        "std_of_stds":            _std_of_stds(df, num_cols),
        "mean_skewness":          _mean_skewness(df, num_cols),
        "mean_kurtosis":          _mean_kurtosis(df, num_cols),
        "missing_value_ratio":    _missing_value_ratio(df),
        "duplicate_row_fraction": _duplicate_row_fraction(df),
        "outlier_fraction":       _outlier_fraction(df, num_cols),
        "mean_abs_correlation":   _mean_abs_correlation(df, num_cols),
        "rare_category_ratio":    _rare_category_ratio(df, cat_cols),
        "decimal_precision_mean": dec_mean,
        "decimal_precision_std":  dec_std,
        "unique_value_ratio":     _unique_value_ratio(df, num_cols),
        "value_range_cv":         _value_range_cv(df, num_cols),
        "numeric_col_fraction":   _numeric_col_fraction(df),
        "benford_chi2":           _benford_chi2(df, num_cols),
    }
    return features


def extract_feature_vector(df: pd.DataFrame) -> np.ndarray:
    """Return features as a numpy array in canonical FEATURE_NAMES order."""
    feats = extract_features(df)
    return np.array([feats[name] for name in FEATURE_NAMES], dtype=np.float64)
