"""
Pre-EDA Preparation Module for Churn Prediction Project.

Prepares inputs for exploratory data analysis by separating
target from features, encoding the binary target, and splitting
data into churn groups for comparative analysis.

Author: Fabio Carvalho Lima
Date: 2026-02-23
"""

from typing import Any

import pandas as pd
from loguru import logger

from src import constants


def prepare_eda_inputs(df: pd.DataFrame) -> dict[str, Any]:
    """
    Prepare inputs for EDA analysis.

    Adds binary Churn column (1 = Attrited, 0 = Existing),
    separates target from features, and splits by churn group.
    Does not modify the original dataframe.

    Args:
        df: Raw dataframe from import_data().

    Returns:
        dict with keys:
            - df (pd.DataFrame): copy with Churn column added
            - features (pd.DataFrame): all columns except target columns
            - target (pd.Series): binary target Series (0/1)
            - churners (pd.DataFrame): rows where Churn == 1
            - existing (pd.DataFrame): rows where Churn == 0

    Example:
        >>> inputs = prepare_eda_inputs(df)
        >>> assert inputs["target"].nunique() == 2
        >>> assert len(inputs["churners"]) + len(inputs["existing"]) == len(df)
    """
    df_eda = df.copy()

    # Add binary target column
    df_eda[constants.CHURN_COLUMN] = (
        df_eda[constants.TARGET_COLUMN] == constants.ATTRITED_LABEL
    ).astype(int)

    # Separate components — all column names are centralised in constants.py
    target = df_eda[constants.CHURN_COLUMN]
    features = df_eda.drop(columns=[constants.TARGET_COLUMN, constants.CHURN_COLUMN])
    churners = df_eda[df_eda[constants.CHURN_COLUMN] == 1]
    existing = df_eda[df_eda[constants.CHURN_COLUMN] == 0]

    report = {
        "df": df_eda,
        "features": features,
        "target": target,
        "churners": churners,
        "existing": existing,
    }

    # Log summary
    sep = "=" * 60
    logger.info(sep)
    logger.info("PRE-EDA — INPUTS PREPARATION")
    logger.info(sep)
    logger.info(f"Total records     : {len(df_eda):,}")
    logger.info(f"Churners  (1)     : {len(churners):,} ({len(churners) / len(df_eda) * 100:.1f}%)")
    logger.info(f"Existing  (0)     : {len(existing):,} ({len(existing) / len(df_eda) * 100:.1f}%)")
    logger.info(f"Features          : {features.shape[1]} columns")
    logger.info(f"Target column     : {constants.CHURN_COLUMN} (1=Attrited, 0=Existing)")
    logger.success("EDA inputs ready.")
    logger.info(sep)

    return report


if __name__ == "__main__":
    # Quick inspection — print group summaries to stdout

    from src.loader import import_data as _load_data

    df_raw = _load_data(constants.DATA_PATH, drop_cols=["CLIENTNUM"])
    inputs = prepare_eda_inputs(df_raw)

    print("\n--- TARGET SERIES ---")
    print(inputs["target"].value_counts())

    print("\n--- FEATURES SHAPE ---")
    print(inputs["features"].shape)

    print("\n--- CHURNERS SAMPLE ---")
    print(inputs["churners"][constants.NUMERIC_CONTINUOUS].describe().round(2))

    print("\n--- EXISTING SAMPLE ---")
    print(inputs["existing"][constants.NUMERIC_CONTINUOUS].describe().round(2))
