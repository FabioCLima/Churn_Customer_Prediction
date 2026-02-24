"""
Unit tests for src/pre_eda.py.

Covers:
    - prepare_eda_inputs: adds binary Churn column, splits by churn group,
                          returns isolation-safe dict without mutating the input

Design:
    - Minimal synthetic DataFrame — no real data dependency
    - Each test exercises exactly one contract of prepare_eda_inputs
    - try/except with logger mirrors the project logging convention

Author: Fabio Carvalho Lima
Date: 2026-02-24
"""

import pandas as pd
import pytest
from loguru import logger

from src import constants
from src.pre_eda import prepare_eda_inputs

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def raw_df():
    """
    Minimal DataFrame mirroring real dataset structure.
    4 rows: 1 attrited (Churn=1), 3 existing (Churn=0).
    Includes a numeric and a categorical feature alongside the target.
    """
    return pd.DataFrame(
        {
            constants.TARGET_COLUMN: [
                constants.ATTRITED_LABEL,
                "Existing Customer",
                "Existing Customer",
                "Existing Customer",
            ],
            "Customer_Age": [40, 35, 50, 28],
            "Gender": ["M", "F", "M", "F"],
        }
    )


# ============================================================================
# Return structure
# ============================================================================


@pytest.mark.unit
def test_prepare_eda_inputs_returns_expected_keys(raw_df):
    """prepare_eda_inputs must return a dict with exactly the five documented keys."""
    try:
        result = prepare_eda_inputs(raw_df)
        logger.info("Testing prepare_eda_inputs_returns_expected_keys: SUCCESS")
    except Exception as err:
        logger.error(f"Testing prepare_eda_inputs_returns_expected_keys: FALHOU — {err}")
        raise err

    expected = {"df", "features", "target", "churners", "existing"}
    try:
        assert set(result.keys()) == expected
        logger.info("Testing prepare_eda_inputs — key set: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing prepare_eda_inputs — key set: FALHOU — {err}")
        raise err


# ============================================================================
# Binary Churn column
# ============================================================================


@pytest.mark.unit
def test_prepare_eda_inputs_adds_churn_column(raw_df):
    """The returned df must contain the binary CHURN_COLUMN (0/1)."""
    try:
        result = prepare_eda_inputs(raw_df)
        assert constants.CHURN_COLUMN in result["df"].columns
        assert set(result["df"][constants.CHURN_COLUMN].unique()).issubset({0, 1})
        logger.info("Testing prepare_eda_inputs_adds_churn_column: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing prepare_eda_inputs_adds_churn_column: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_prepare_eda_inputs_churn_encoding_is_correct(raw_df):
    """
    Attrited Customer rows must map to Churn=1;
    Existing Customer rows must map to Churn=0.
    """
    try:
        result = prepare_eda_inputs(raw_df)
        df_out = result["df"]
        attrited_mask = raw_df[constants.TARGET_COLUMN] == constants.ATTRITED_LABEL
        assert df_out.loc[attrited_mask, constants.CHURN_COLUMN].eq(1).all()
        assert df_out.loc[~attrited_mask, constants.CHURN_COLUMN].eq(0).all()
        logger.info("Testing prepare_eda_inputs_churn_encoding_is_correct: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing prepare_eda_inputs_churn_encoding_is_correct: FALHOU — {err}")
        raise err


# ============================================================================
# Immutability
# ============================================================================


@pytest.mark.unit
def test_prepare_eda_inputs_does_not_mutate_original(raw_df):
    """prepare_eda_inputs must not add any column to the caller's DataFrame."""
    original_cols = set(raw_df.columns)
    try:
        prepare_eda_inputs(raw_df)
        assert set(raw_df.columns) == original_cols
        assert constants.CHURN_COLUMN not in raw_df.columns
        logger.info("Testing prepare_eda_inputs_does_not_mutate_original: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing prepare_eda_inputs_does_not_mutate_original: FALHOU — {err}")
        raise err


# ============================================================================
# Churn splits
# ============================================================================


@pytest.mark.unit
def test_prepare_eda_inputs_splits_sum_to_total(raw_df):
    """churners + existing must account for every row in the original DataFrame."""
    try:
        result = prepare_eda_inputs(raw_df)
        total = len(result["churners"]) + len(result["existing"])
        assert total == len(raw_df)
        logger.info("Testing prepare_eda_inputs_splits_sum_to_total: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing prepare_eda_inputs_splits_sum_to_total: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_prepare_eda_inputs_churners_are_all_attrited(raw_df):
    """Every row in churners must have Churn=1."""
    try:
        result = prepare_eda_inputs(raw_df)
        assert result["churners"][constants.CHURN_COLUMN].eq(1).all()
        logger.info("Testing prepare_eda_inputs_churners_are_all_attrited: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing prepare_eda_inputs_churners_are_all_attrited: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_prepare_eda_inputs_existing_are_all_non_attrited(raw_df):
    """Every row in existing must have Churn=0."""
    try:
        result = prepare_eda_inputs(raw_df)
        assert result["existing"][constants.CHURN_COLUMN].eq(0).all()
        logger.info("Testing prepare_eda_inputs_existing_are_all_non_attrited: SUCCESS")
    except AssertionError as err:
        logger.error(
            f"Testing prepare_eda_inputs_existing_are_all_non_attrited: FALHOU — {err}"
        )
        raise err


@pytest.mark.unit
def test_prepare_eda_inputs_churner_count_matches_data(raw_df):
    """len(churners) must equal the number of attrited rows in raw_df."""
    expected = int((raw_df[constants.TARGET_COLUMN] == constants.ATTRITED_LABEL).sum())
    try:
        result = prepare_eda_inputs(raw_df)
        assert len(result["churners"]) == expected
        logger.info("Testing prepare_eda_inputs_churner_count_matches_data: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing prepare_eda_inputs_churner_count_matches_data: FALHOU — {err}")
        raise err


# ============================================================================
# features and target Series
# ============================================================================


@pytest.mark.unit
def test_prepare_eda_inputs_features_excludes_target_columns(raw_df):
    """features must not contain TARGET_COLUMN or CHURN_COLUMN."""
    try:
        result = prepare_eda_inputs(raw_df)
        assert constants.TARGET_COLUMN not in result["features"].columns
        assert constants.CHURN_COLUMN not in result["features"].columns
        logger.info("Testing prepare_eda_inputs_features_excludes_target_columns: SUCCESS")
    except AssertionError as err:
        logger.error(
            f"Testing prepare_eda_inputs_features_excludes_target_columns: FALHOU — {err}"
        )
        raise err


@pytest.mark.unit
def test_prepare_eda_inputs_target_is_binary_series(raw_df):
    """target must be a pandas Series with only values in {0, 1}."""
    try:
        result = prepare_eda_inputs(raw_df)
        assert isinstance(result["target"], pd.Series)
        assert set(result["target"].unique()).issubset({0, 1})
        logger.info("Testing prepare_eda_inputs_target_is_binary_series: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing prepare_eda_inputs_target_is_binary_series: FALHOU — {err}")
        raise err
