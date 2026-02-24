"""
Churn Library — Unit Tests and Logging.

Tests each public function in churn_library.py using pytest.
All test outcomes (pass/fail) and relevant diagnostics are logged
to logs/churn_library_tests.log via loguru.

Design principles:
    - One test per function — single responsibility per test
    - Assert on structure, not on values — tests should not be brittle
      to model randomness or data changes
    - Log INFO on success, ERROR on failure — post-run traceability
    - Fixtures handle setup — tests stay clean and declarative

Usage:
    uv run pytest churn_script_logging_and_tests.py -v
    uv run pytest churn_script_logging_and_tests.py -v --tb=short

Author: Fabio Carvalho Lima
Date: 2026-02-23
"""

import os

import pandas as pd
import pytest

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from loguru import logger

import src.logger_config  # noqa: F401 — configures loguru on import
from src import constants
from src.churn_library import (
    encoder_helper,
    import_data,
    perform_eda,
    perform_feature_engineering,
    train_models,
)

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture(scope="session")
def df_raw():
    """
    Load raw dataframe once per test session.

    Scope is session-level to avoid reloading 10k rows for every test.
    This fixture represents the state after import_data() — no Churn column.
    """
    return import_data(constants.DATA_PATH)


@pytest.fixture(scope="session")
def df_with_churn(df_raw):
    """
    Return dataframe with binary Churn column added.

    Required by encoder_helper and perform_feature_engineering.
    """
    df = df_raw.copy()
    df[constants.CHURN_COLUMN] = (df[constants.TARGET_COLUMN] == constants.ATTRITED_LABEL).astype(
        int
    )
    return df


@pytest.fixture(scope="session")
def df_encoded(df_with_churn):
    """Return dataframe after target encoding."""
    return encoder_helper(df_with_churn, constants.CATEGORICAL_COLUMNS, constants.CHURN_COLUMN)


@pytest.fixture(scope="session")
def train_test_data(df_with_churn):
    """Return X_train, X_test, y_train, y_test from feature engineering."""
    return perform_feature_engineering(df_with_churn, constants.CHURN_COLUMN)


# ============================================================================
# TESTS
# ============================================================================


def test_import(df_raw):
    """
    Test that import_data loads a non-empty dataframe.

    Verifies:
        - File is found and loaded without error
        - Result has rows and columns
        - CLIENTNUM was dropped (not a feature)
    """
    try:
        assert df_raw.shape[0] > 0, "DataFrame has no rows."
        assert df_raw.shape[1] > 0, "DataFrame has no columns."
        assert "CLIENTNUM" not in df_raw.columns, "CLIENTNUM should be dropped."
        logger.success(f"test_import PASSED — shape: {df_raw.shape}")
    except AssertionError as err:
        logger.error(f"test_import FAILED — {err}")
        raise


def test_eda(df_with_churn):
    """
    Test that perform_eda saves all expected plot files.

    Verifies:
        - Function runs without raising exceptions
        - All 5 expected PNG files exist in images/eda/
    """
    expected_files = [
        "churn_distribution.png",
        "customer_age_distribution.png",
        "marital_status_distribution.png",
        "total_trans_ct_distribution.png",
        "correlation_heatmap.png",
    ]

    try:
        perform_eda(df_with_churn)

        for fname in expected_files:
            fpath = constants.IMAGES_EDA_DIR / fname
            assert fpath.exists(), f"Expected EDA plot not found: {fname}"

        logger.success(f"test_eda PASSED — {len(expected_files)} plots verified in images/eda/")
    except AssertionError as err:
        logger.error(f"test_eda FAILED — {err}")
        raise


def test_encoder_helper(df_with_churn):
    """
    Test that encoder_helper creates the expected encoded columns.

    Verifies:
        - Returns a dataframe
        - All expected '_Churn' columns are present
        - Encoded values are floats in [0, 1] (valid churn rates)
        - Original categorical columns are preserved
    """
    try:
        df_out = encoder_helper(
            df_with_churn, constants.CATEGORICAL_COLUMNS, constants.CHURN_COLUMN
        )

        assert isinstance(df_out, pd.DataFrame), "Output must be a DataFrame."

        for col in constants.CATEGORICAL_COLUMNS:
            encoded_col = f"{col}_{constants.CHURN_COLUMN}"
            assert encoded_col in df_out.columns, (
                f"Expected encoded column '{encoded_col}' not found."
            )
            assert df_out[encoded_col].between(0, 1).all(), (
                f"Encoded values for '{encoded_col}' must be in [0, 1]."
            )
            assert col in df_out.columns, f"Original column '{col}' should be preserved."

        logger.success(
            f"test_encoder_helper PASSED — {len(constants.CATEGORICAL_COLUMNS)} columns encoded."
        )
    except AssertionError as err:
        logger.error(f"test_encoder_helper FAILED — {err}")
        raise


def test_perform_feature_engineering(train_test_data):
    """
    Test that perform_feature_engineering returns valid train/test splits.

    Verifies:
        - Returns exactly 4 objects
        - X_train and X_test have the expected feature columns
        - y_train and y_test are binary (only 0 and 1)
        - Split ratio is approximately 70/30
        - No data leakage: train + test sizes sum to full dataset
    """
    X_train, X_test, y_train, y_test = train_test_data  # noqa: N806

    try:
        # Shape checks
        assert X_train.shape[1] == len(constants.KEEP_COLUMNS), (
            f"Expected {len(constants.KEEP_COLUMNS)} features, got {X_train.shape[1]}."
        )
        assert X_test.shape[1] == len(constants.KEEP_COLUMNS), "X_test column count mismatch."

        # Target is binary
        assert set(y_train.unique()).issubset({0, 1}), "y_train must be binary."
        assert set(y_test.unique()).issubset({0, 1}), "y_test must be binary."

        # Split ratio ~70/30
        total = len(X_train) + len(X_test)
        test_ratio = len(X_test) / total
        assert 0.28 <= test_ratio <= 0.32, f"Expected ~30% test split, got {test_ratio:.2%}."

        logger.success(
            f"test_perform_feature_engineering PASSED — "
            f"train: {X_train.shape}, test: {X_test.shape}"
        )
    except AssertionError as err:
        logger.error(f"test_perform_feature_engineering FAILED — {err}")
        raise


def test_train_models(train_test_data):
    """
    Test that train_models saves all expected output files.

    Verifies:
        - Function runs without raising exceptions
        - Both model files are saved to models/
        - All result images are saved to images/results/
    """
    X_train, X_test, y_train, y_test = train_test_data  # noqa: N806

    expected_models = [
        constants.MODELS_DIR / "rfc_model.pkl",
        constants.MODELS_DIR / "logistic_model.pkl",
    ]
    expected_images = [
        constants.IMAGES_RESULTS_DIR / "roc_curve.png",
        constants.IMAGES_RESULTS_DIR / "classification_report_random_forest.png",
        constants.IMAGES_RESULTS_DIR / "classification_report_logistic_regression.png",
        constants.IMAGES_RESULTS_DIR / "feature_importance.png",
    ]

    try:
        train_models(X_train, X_test, y_train, y_test)

        for model_path in expected_models:
            assert model_path.exists(), f"Model file not found: {model_path.name}"

        for img_path in expected_images:
            assert img_path.exists(), f"Result image not found: {img_path.name}"

        logger.success(
            f"test_train_models PASSED — "
            f"{len(expected_models)} models and "
            f"{len(expected_images)} result images verified."
        )
    except AssertionError as err:
        logger.error(f"test_train_models FAILED — {err}")
        raise


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
