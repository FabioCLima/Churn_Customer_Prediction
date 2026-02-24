"""
Tests for load_data module.

This module contains comprehensive tests for the import_data function,
including success cases, error cases, and edge cases.

Author: Churn Prediction Team
Date: 2026-02-15
"""

from pathlib import Path

import pandas as pd
import pytest
from loguru import logger

from src.constants import DATA_PATH
from src.loader import import_data

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def sample_csv_data():
    """Sample CSV data for testing."""
    return """Name,Age,City
Alice,30,NYC
Bob,25,LA
Charlie,35,Chicago"""


@pytest.fixture
def temp_csv_file(tmp_path, sample_csv_data):
    """Create a temporary CSV file for testing."""
    csv_file = tmp_path / "test_data.csv"
    csv_file.write_text(sample_csv_data)
    return csv_file


@pytest.fixture
def empty_csv_file(tmp_path):
    """Create an empty CSV file for testing."""
    csv_file = tmp_path / "empty.csv"
    csv_file.write_text("")
    return csv_file


@pytest.fixture
def invalid_csv_file(tmp_path):
    """Create an invalid CSV file for testing."""
    csv_file = tmp_path / "invalid.csv"
    csv_file.write_text("This is not a valid CSV\nJust random text\n!!!")
    return csv_file


# ============================================================================
# SUCCESS TESTS
# ============================================================================


def test_import_data_success_with_real_data():
    """
    Test import_data with the real bank_data.csv file.

    This test validates that:
    - The function successfully loads the actual dataset
    - The dataframe has the expected structure
    - No errors are raised
    """
    logger.info("Testing import_data with real bank data...")

    # Load data
    df = import_data(DATA_PATH)

    # Assertions
    assert isinstance(df, pd.DataFrame), "Result should be a pandas DataFrame"
    assert df.shape[0] > 0, "DataFrame should have rows"
    assert df.shape[1] > 0, "DataFrame should have columns"
    assert not df.empty, "DataFrame should not be empty"

    logger.success("✓ Real data import test passed")


def test_import_data_success_with_temp_file(temp_csv_file):
    """
    Test import_data with a temporary CSV file.

    This test validates that:
    - The function works with any valid CSV file
    - The returned dataframe has correct shape
    - The data is loaded correctly
    """
    logger.info("Testing import_data with temporary CSV...")

    # Load data
    df = import_data(temp_csv_file)

    # Assertions
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (3, 2)  # 3 rows, 2 columns (Name is index)
    assert list(df.columns) == ["Age", "City"]
    assert df.loc["Alice", "Age"] == 30

    logger.success("✓ Temporary file import test passed")


def test_import_data_accepts_string_path():
    """Test that import_data accepts string paths."""
    logger.info("Testing import_data with string path...")

    # Convert Path to string
    path_as_string = str(DATA_PATH)

    # Load data
    df = import_data(path_as_string)

    assert isinstance(df, pd.DataFrame)
    assert not df.empty

    logger.success("✓ String path test passed")


def test_import_data_accepts_path_object():
    """Test that import_data accepts Path objects."""
    logger.info("Testing import_data with Path object...")

    # Use Path object directly
    df = import_data(DATA_PATH)

    assert isinstance(df, pd.DataFrame)
    assert not df.empty

    logger.success("✓ Path object test passed")


# ============================================================================
# ERROR TESTS
# ============================================================================


def test_import_data_file_not_found():
    """
    Test import_data with non-existent file.

    This test validates that:
    - FileNotFoundError is raised (from pandas)
    - Function lets exception bubble up naturally
    """
    logger.info("Testing import_data with non-existent file...")

    non_existent_path = Path("/fake/path/to/nonexistent.csv")

    with pytest.raises(FileNotFoundError):
        import_data(non_existent_path)

    logger.success("✓ File not found test passed")


def test_import_data_empty_csv(empty_csv_file):
    """
    Test import_data with empty CSV file.

    This test validates that:
    - EmptyDataError is raised (from pandas)
    - Function lets exception bubble up naturally
    """
    logger.info("Testing import_data with empty CSV...")

    with pytest.raises(pd.errors.EmptyDataError):
        import_data(empty_csv_file)

    logger.success("✓ Empty CSV test passed")


def test_import_data_invalid_csv_format(invalid_csv_file):
    """
    Test import_data with invalid CSV format.

    This test validates that:
    - An appropriate error is raised
    - The function handles parsing errors gracefully
    """
    logger.info("Testing import_data with invalid CSV format...")

    # Invalid CSV results in zero-column DataFrame → ValueError from import_data
    with pytest.raises(ValueError):
        import_data(invalid_csv_file)

    logger.success("✓ Invalid CSV format test passed")


# ============================================================================
# EDGE CASE TESTS
# ============================================================================


def test_import_data_csv_with_only_headers(tmp_path):
    """
    Test import_data with CSV that has only headers (no data rows).

    This test validates edge case handling for header-only CSVs.
    """
    logger.info("Testing import_data with header-only CSV...")

    # Create CSV with only headers
    csv_file = tmp_path / "headers_only.csv"
    csv_file.write_text("Name,Age,City\n")

    with pytest.raises(ValueError) as exc_info:
        import_data(csv_file)

    assert "empty" in str(exc_info.value).lower()

    logger.success("✓ Header-only CSV test passed")


def test_import_data_csv_with_special_characters(tmp_path):
    """
    Test import_data with CSV containing special characters.

    This test ensures the function handles special characters correctly.
    """
    logger.info("Testing import_data with special characters...")

    # Create CSV with special characters
    csv_data = """Name,Age,City
"O'Brien, John",30,"São Paulo"
"Smith, Jane",25,"Berlin"
"""
    csv_file = tmp_path / "special_chars.csv"
    csv_file.write_text(csv_data)

    df = import_data(csv_file)

    assert isinstance(df, pd.DataFrame)
    assert df.shape[0] == 2
    assert "São Paulo" in df["City"].values

    logger.success("✓ Special characters test passed")


# ============================================================================
# INTEGRATION TESTS
# ============================================================================


@pytest.mark.integration
def test_import_data_with_real_data_structure():
    """
    Integration test: Validate the structure of the real bank_data.csv.

    This test ensures that:
    - The real data has expected columns
    - The data types are appropriate
    - No critical columns are missing
    """
    logger.info("Running integration test on real data structure...")

    df = import_data(DATA_PATH)

    # Check expected columns exist
    expected_columns = [
        "Attrition_Flag",
        "Customer_Age",
        "Gender",
        "Dependent_count",
        "Education_Level",
        "Marital_Status",
    ]

    for col in expected_columns:
        assert col in df.columns, f"Expected column '{col}' not found"

    # Check data types
    assert df["Customer_Age"].dtype in [int, "int64", "Int64"]
    # Gender should be string/object type (pandas 2.0+ uses StringDtype)
    assert df["Gender"].dtype in ["object", "string", pd.StringDtype()]

    # Check for no completely null columns
    for col in df.columns:
        assert not df[col].isna().all(), f"Column '{col}' is completely null"

    logger.success("✓ Integration test passed")


# ============================================================================
# TEST RUNNER
# ============================================================================

if __name__ == "__main__":
    # Run tests with pytest
    pytest.main([__file__, "-v", "--tb=short"])
