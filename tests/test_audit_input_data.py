"""
Unit tests for src/audit_input_data.py.

Covers every public function:
    - audit_features          : structural inspection of dataset features
    - audit_target            : statistical analysis of target variable
    - plot_target_distribution: visualization of target class distribution

Design:
    - Fixtures build isolated, minimal DataFrames — no real data dependency
    - Each test exercises a single assertion axis (shape, counts, flags, files)
    - try/except with logger.info / logger.error mirrors the project convention

Author: Fabio Carvalho Lima
Date: 2026-02-24
"""

from pathlib import Path

import pandas as pd
import pytest
from loguru import logger

from src import constants
from src.audit_input_data import audit_features, audit_target, plot_target_distribution

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def clean_df():
    """DataFrame with no missing values and no duplicates."""
    return pd.DataFrame(
        {
            "Customer_Age": [40, 35, 50, 28, 45],
            "Credit_Limit": [5000.0, 12000.0, 8500.0, 3000.0, 15000.0],
            "Gender": ["M", "F", "M", "F", "M"],
            "Marital_Status": ["Married", "Single", "Single", "Married", "Divorced"],
        }
    )


@pytest.fixture
def df_with_missing(clean_df):
    """DataFrame with two known missing values."""
    df = clean_df.copy()
    df.loc[0, "Credit_Limit"] = None
    df.loc[2, "Gender"] = None
    return df


@pytest.fixture
def df_with_duplicates(clean_df):
    """DataFrame with one duplicate row (first row repeated at the end)."""
    return pd.concat([clean_df, clean_df.iloc[[0]]], ignore_index=True)


@pytest.fixture
def balanced_target_df():
    """
    DataFrame whose Attrition_Flag column has exactly 20% attrited.
    2 attrited out of 10 total — sits exactly on the is_imbalanced boundary.
    """
    return pd.DataFrame(
        {
            constants.TARGET_COLUMN: (
                [constants.ATTRITED_LABEL] * 2 + ["Existing Customer"] * 8
            )
        }
    )


@pytest.fixture
def imbalanced_target_df():
    """10% attrited — triggers is_imbalanced but NOT critical_imbalance."""
    return pd.DataFrame(
        {
            constants.TARGET_COLUMN: (
                [constants.ATTRITED_LABEL] * 1 + ["Existing Customer"] * 9
            )
        }
    )


@pytest.fixture
def critical_target_df():
    """5% attrited — triggers both is_imbalanced AND critical_imbalance."""
    return pd.DataFrame(
        {
            constants.TARGET_COLUMN: (
                [constants.ATTRITED_LABEL] * 1 + ["Existing Customer"] * 19
            )
        }
    )


@pytest.fixture
def balanced_report(balanced_target_df):
    """Pre-computed target report for reuse in plot tests."""
    return audit_target(balanced_target_df)


# ============================================================================
# audit_features — return structure
# ============================================================================


@pytest.mark.unit
def test_audit_features_returns_expected_keys(clean_df):
    """audit_features must return a dict with exactly the seven documented keys."""
    try:
        report = audit_features(clean_df)
        logger.info("Testing audit_features_returns_expected_keys: SUCCESS")
    except Exception as err:
        logger.error(f"Testing audit_features_returns_expected_keys: FALHOU — {err}")
        raise err

    expected = {
        "n_rows",
        "n_cols",
        "numeric_cols",
        "categorical_cols",
        "missing_per_col",
        "missing_total",
        "duplicates",
    }
    try:
        assert set(report.keys()) == expected
        logger.info("Testing audit_features — keys: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing audit_features — keys: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_audit_features_shape(clean_df):
    """audit_features must report the correct row and column counts."""
    try:
        report = audit_features(clean_df)
        assert report["n_rows"] == len(clean_df)
        assert report["n_cols"] == len(clean_df.columns)
        logger.info("Testing audit_features_shape: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing audit_features_shape: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_audit_features_column_type_classification(clean_df):
    """audit_features must correctly separate numeric from categorical columns."""
    try:
        report = audit_features(clean_df)
        assert "Customer_Age" in report["numeric_cols"]
        assert "Credit_Limit" in report["numeric_cols"]
        assert "Gender" in report["categorical_cols"]
        assert "Marital_Status" in report["categorical_cols"]
        logger.info("Testing audit_features_column_type_classification: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing audit_features_column_type_classification: FALHOU — {err}")
        raise err


# ============================================================================
# audit_features — missing values
# ============================================================================


@pytest.mark.unit
def test_audit_features_no_missing_on_clean_data(clean_df):
    """audit_features reports zero missing values for a complete DataFrame."""
    try:
        report = audit_features(clean_df)
        assert report["missing_total"] == 0
        assert report["missing_per_col"] == {}
        logger.info("Testing audit_features_no_missing_on_clean_data: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing audit_features_no_missing_on_clean_data: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_audit_features_detects_missing_values(df_with_missing):
    """audit_features reports per-column and total missing counts accurately."""
    try:
        report = audit_features(df_with_missing)
        assert report["missing_total"] == 2
        assert report["missing_per_col"].get("Credit_Limit") == 1
        assert report["missing_per_col"].get("Gender") == 1
        logger.info("Testing audit_features_detects_missing_values: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing audit_features_detects_missing_values: FALHOU — {err}")
        raise err


# ============================================================================
# audit_features — duplicates
# ============================================================================


@pytest.mark.unit
def test_audit_features_no_duplicates_on_clean_data(clean_df):
    """audit_features reports zero duplicates for a unique DataFrame."""
    try:
        report = audit_features(clean_df)
        assert report["duplicates"] == 0
        logger.info("Testing audit_features_no_duplicates_on_clean_data: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing audit_features_no_duplicates_on_clean_data: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_audit_features_detects_duplicates(df_with_duplicates):
    """audit_features detects the exact number of duplicate rows."""
    try:
        report = audit_features(df_with_duplicates)
        assert report["duplicates"] == 1
        logger.info("Testing audit_features_detects_duplicates: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing audit_features_detects_duplicates: FALHOU — {err}")
        raise err


# ============================================================================
# audit_target — return structure
# ============================================================================


@pytest.mark.unit
def test_audit_target_returns_expected_keys(balanced_target_df):
    """audit_target must return a dict with all six documented keys."""
    try:
        report = audit_target(balanced_target_df)
        logger.info("Testing audit_target_returns_expected_keys: SUCCESS")
    except Exception as err:
        logger.error(f"Testing audit_target_returns_expected_keys: FALHOU — {err}")
        raise err

    expected = {
        "target_column",
        "counts",
        "proportions",
        "churn_rate",
        "is_imbalanced",
        "critical_imbalance",
    }
    try:
        assert set(report.keys()) == expected
        logger.info("Testing audit_target — keys: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing audit_target — keys: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_audit_target_reports_correct_column_name(balanced_target_df):
    """audit_target must record the target column name from constants."""
    try:
        report = audit_target(balanced_target_df)
        assert report["target_column"] == constants.TARGET_COLUMN
        logger.info("Testing audit_target_reports_correct_column_name: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing audit_target_reports_correct_column_name: FALHOU — {err}")
        raise err


# ============================================================================
# audit_target — counts, proportions, churn_rate
# ============================================================================


@pytest.mark.unit
def test_audit_target_counts_and_proportions(balanced_target_df):
    """audit_target reports correct absolute counts and percentage proportions."""
    try:
        report = audit_target(balanced_target_df)
        assert report["counts"][constants.ATTRITED_LABEL] == 2
        assert report["counts"]["Existing Customer"] == 8
        assert abs(report["proportions"][constants.ATTRITED_LABEL] - 20.0) < 0.1
        assert abs(report["proportions"]["Existing Customer"] - 80.0) < 0.1
        logger.info("Testing audit_target_counts_and_proportions: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing audit_target_counts_and_proportions: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_audit_target_churn_rate(balanced_target_df):
    """audit_target computes churn_rate as the percentage of attrited customers."""
    try:
        report = audit_target(balanced_target_df)
        # 2 attrited out of 10 → 20.0%
        assert abs(report["churn_rate"] - 20.0) < 0.1
        logger.info("Testing audit_target_churn_rate: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing audit_target_churn_rate: FALHOU — {err}")
        raise err


# ============================================================================
# audit_target — imbalance flags
# ============================================================================


@pytest.mark.unit
def test_audit_target_balanced_clears_both_flags(balanced_target_df):
    """20% churn rate must set is_imbalanced=False and critical_imbalance=False."""
    try:
        report = audit_target(balanced_target_df)
        assert report["is_imbalanced"] is False
        assert report["critical_imbalance"] is False
        logger.info("Testing audit_target_balanced_clears_both_flags: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing audit_target_balanced_clears_both_flags: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_audit_target_moderate_imbalance_flag(imbalanced_target_df):
    """10% churn rate sets is_imbalanced=True but critical_imbalance=False."""
    try:
        report = audit_target(imbalanced_target_df)
        assert report["is_imbalanced"] is True
        assert report["critical_imbalance"] is False
        logger.info("Testing audit_target_moderate_imbalance_flag: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing audit_target_moderate_imbalance_flag: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_audit_target_critical_imbalance_flag(critical_target_df):
    """5% churn rate sets both is_imbalanced=True and critical_imbalance=True."""
    try:
        report = audit_target(critical_target_df)
        assert report["is_imbalanced"] is True
        assert report["critical_imbalance"] is True
        logger.info("Testing audit_target_critical_imbalance_flag: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing audit_target_critical_imbalance_flag: FALHOU — {err}")
        raise err


# ============================================================================
# plot_target_distribution
# ============================================================================


@pytest.mark.unit
def test_plot_target_distribution_returns_path(balanced_report, tmp_path):
    """plot_target_distribution must return a Path object."""
    out = tmp_path / "target_dist.png"
    try:
        result = plot_target_distribution(balanced_report, output_path=out)
        assert isinstance(result, Path)
        logger.info("Testing plot_target_distribution_returns_path: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing plot_target_distribution_returns_path: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_plot_target_distribution_saves_nonempty_file(balanced_report, tmp_path):
    """plot_target_distribution must write a non-empty PNG to the given path."""
    out = tmp_path / "target_dist.png"
    try:
        plot_target_distribution(balanced_report, output_path=out)
        assert out.exists(), "PNG file was not created"
        assert out.stat().st_size > 0, "PNG file is empty"
        logger.info("Testing plot_target_distribution_saves_nonempty_file: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing plot_target_distribution_saves_nonempty_file: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_plot_target_distribution_uses_custom_path(balanced_report, tmp_path):
    """The returned Path must match the output_path argument."""
    custom = tmp_path / "custom_plot.png"
    try:
        result = plot_target_distribution(balanced_report, output_path=custom)
        assert result == custom
        assert custom.exists()
        logger.info("Testing plot_target_distribution_uses_custom_path: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing plot_target_distribution_uses_custom_path: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_plot_target_distribution_with_critical_imbalance(critical_target_df, tmp_path):
    """plot_target_distribution must not raise with a critically imbalanced report."""
    report = audit_target(critical_target_df)
    out = tmp_path / "critical.png"
    try:
        result = plot_target_distribution(report, output_path=out)
        assert out.exists()
        assert isinstance(result, Path)
        logger.info("Testing plot_target_distribution_with_critical_imbalance: SUCCESS")
    except Exception as err:
        logger.error(
            f"Testing plot_target_distribution_with_critical_imbalance: FALHOU — {err}"
        )
        raise err
