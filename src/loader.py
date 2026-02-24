"""
Data Loading Module for Churn Prediction Project.

This module provides pure data loading functions following the
Single Responsibility Principle (SRP).

"""

from pathlib import Path

import pandas as pd


def import_data(pth: str | Path, drop_cols: list[str] | None = None) -> pd.DataFrame:
    """
    Import data from CSV file.

    This is a pure function that only loads CSV data. Error handling
    and logging should be done by the caller.

    Args:
        pth: Path to the CSV file (str or Path object)
        drop_cols: List of column names to drop after loading (e.g., ['CLIENTNUM'])

    Returns:
        pd.DataFrame: Loaded dataframe with first column as index

    Raises:
        FileNotFoundError: If CSV file doesn't exist (from Path or pd.read_csv)
        pd.errors.EmptyDataError: If CSV file is empty
        pd.errors.ParserError: If CSV has invalid format
        ValueError: If dataframe has no rows or columns after loading

    Example:
        >>> from constants import DATA_PATH
        >>> from load_data import import_data
        >>> from loguru import logger
        >>>
        >>> # Caller handles errors and logging
        >>> try:
        ...     df = import_data(DATA_PATH, drop_cols=['CLIENTNUM'])
        ...     logger.success(f"Loaded {df.shape[0]} rows")
        ... except FileNotFoundError as e:
        ...     logger.error(f"File not found: {e}")
        ... except ValueError as e:
        ...     logger.error(f"Invalid data: {e}")
    """
    # Convert to Path object
    path = Path(pth)

    # Load CSV with first column as index (original row numbers)
    df = pd.read_csv(path, index_col=0)

    # Drop specified columns if they exist
    if drop_cols is not None:
        existing_cols = [col for col in drop_cols if col in df.columns]
        if existing_cols:
            df = df.drop(columns=existing_cols)

    # Basic validation: ensure dataframe is not empty
    if df.empty:
        raise ValueError(f"Loaded dataframe is empty: {pth}")

    return df


if __name__ == "__main__":
    # Example: Caller handles errors and logging
    from loguru import logger

    from src import logger_config  # noqa: F401
    from src.constants import DATA_PATH

    logger.info("=" * 60)
    logger.info("DATA LOADING MODULE - EXAMPLE USAGE")
    logger.info("Single Responsibility: Function only loads, caller handles errors")
    logger.info("=" * 60)

    try:
        # Caller logs the operation
        logger.info(f"Attempting to load data from: {DATA_PATH}")

        # Function only loads data (pure function)
        df = import_data(DATA_PATH)

        # Caller handles success logging and validation
        logger.success(f"Data loaded successfully: {df.shape[0]} rows, {df.shape[1]} columns")
        logger.debug(f"Columns: {list(df.columns)}")

        # Display basic info
        print(f"\nDataframe shape: {df.shape}")
        print("\nFirst few rows:")
        print(df.head())

    except FileNotFoundError as e:
        # Caller handles specific errors
        logger.error(f"File not found: {e}")
        raise

    except pd.errors.EmptyDataError as e:
        logger.error(f"Empty CSV file: {e}")
        raise

    except pd.errors.ParserError as e:
        logger.error(f"Invalid CSV format: {e}")
        raise

    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise

    except Exception:
        # Caller handles unexpected errors
        logger.exception("Unexpected error during data loading")
        raise
