"""
Data Audit Module for Churn Prediction Project.

Provides structural inspection of features and target variable.
Following CRISP-DM phases 2.2 (Describe Data), 2.3 (Explore Data),
and 2.4 (Verify Data Quality).

Each function has a single responsibility:
    - audit_features: structural inspection of features
    - audit_target: statistical analysis of target variable
    - plot_target_distribution: visualization of target distribution

Author: Fabio Carvalho Lima
Date: 2026-02-23
"""

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from loguru import logger

from src import constants


def audit_features(df: pd.DataFrame) -> dict[str, Any]:
    """
    Perform structural audit of dataset features (CRISP-DM 2.2 / 2.4).

    Inspects shape, data types, missing values, and duplicate records.
    Pure inspection — no transformation performed.

    Args:
        df: Input dataframe to audit.

    Returns:
        dict with keys:
            - n_rows (int): number of rows
            - n_cols (int): number of columns
            - numeric_cols (list[str]): numeric column names
            - categorical_cols (list[str]): categorical column names
            - missing_per_col (dict[str, int]): columns with missing values
            - missing_total (int): total missing values across dataset
            - duplicates (int): number of duplicate rows

    Example:
        >>> report = audit_features(df)
        >>> assert report["missing_total"] == 0
        >>> assert report["duplicates"] == 0
    """
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    categorical_cols = df.select_dtypes(include="str").columns.tolist()
    missing_series = df.isnull().sum()
    missing_per_col = missing_series[missing_series > 0].to_dict()
    missing_total = int(missing_series.sum())
    duplicates = int(df.duplicated().sum())

    report = {
        "n_rows": df.shape[0],
        "n_cols": df.shape[1],
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "missing_per_col": missing_per_col,
        "missing_total": missing_total,
        "duplicates": duplicates,
    }

    sep = "=" * 60
    logger.info(sep)
    logger.info("CRISP-DM 2.2 / 2.4 — FEATURE AUDIT & DATA QUALITY")
    logger.info(sep)
    logger.info(f"Shape             : {report['n_rows']} rows x {report['n_cols']} columns")
    logger.info(f"Numeric cols  ({len(numeric_cols):>2}): {numeric_cols}")
    logger.info(f"Categorical   ({len(categorical_cols):>2}): {categorical_cols}")

    logger.info(sep)
    logger.info("MISSING VALUES")
    logger.info(sep)
    if missing_total == 0:
        logger.success("No missing values found across all features.")
    else:
        logger.warning(f"Total missing values: {missing_total}")
        for col, count in missing_per_col.items():
            pct = count / report["n_rows"] * 100
            logger.warning(f"  {col}: {count} missing ({pct:.1f}%)")

    logger.info(sep)
    logger.info("DUPLICATE RECORDS")
    logger.info(sep)
    if duplicates == 0:
        logger.success("No duplicate rows found.")
    else:
        logger.warning(f"{duplicates} duplicate rows detected — review before modeling.")

    logger.info(sep)
    logger.success("Feature audit complete.")
    logger.info(sep)

    return report


def audit_target(df: pd.DataFrame) -> dict[str, Any]:
    """
    Analyse target variable distribution and class balance (CRISP-DM 2.3).

    Computes absolute counts, relative proportions, churn rate,
    and class balance assessment. Does not generate plots.

    Args:
        df: Input dataframe containing the target column.

    Returns:
        dict with keys:
            - target_column (str): target column name
            - counts (dict[str, int]): absolute count per label
            - proportions (dict[str, float]): relative proportion per label (0-100)
            - churn_rate (float): churn percentage (0-100)
            - is_imbalanced (bool): True if churn_rate < 20%
            - critical_imbalance (bool): True if churn_rate < 10%

    Example:
        >>> report = audit_target(df)
        >>> assert 0 < report["churn_rate"] < 100
        >>> assert isinstance(report["is_imbalanced"], bool)
    """
    target_col = constants.TARGET_COLUMN
    attrited_label = constants.ATTRITED_LABEL

    counts = df[target_col].value_counts().to_dict()
    proportions = (df[target_col].value_counts(normalize=True) * 100).round(2).to_dict()
    churn_rate = proportions.get(attrited_label, 0.0)
    is_imbalanced = churn_rate < 20.0
    critical_imbalance = churn_rate < 10.0

    report = {
        "target_column": target_col,
        "counts": counts,
        "proportions": proportions,
        "churn_rate": churn_rate,
        "is_imbalanced": is_imbalanced,
        "critical_imbalance": critical_imbalance,
    }

    sep = "=" * 60
    logger.info(sep)
    logger.info("CRISP-DM 2.3 — TARGET VARIABLE ANALYSIS")
    logger.info(sep)
    logger.info(f"Target column : {target_col}")
    for label, count in counts.items():
        pct = proportions[label]
        logger.info(f"  {label:<30}: {count:>5} ({pct:.1f}%)")

    logger.info(sep)
    logger.info("CLASS BALANCE ASSESSMENT")
    logger.info(sep)
    logger.info(f"Churn rate    : {churn_rate:.1f}%")

    if critical_imbalance:
        logger.warning(
            f"CRITICAL IMBALANCE: churn rate {churn_rate:.1f}% < 10%. "
            "Accuracy is not an informative metric. "
            "Prioritize Recall, Precision, PR-AUC, or cost-based metrics."
        )
    elif is_imbalanced:
        logger.warning(
            f"Imbalanced dataset: churn rate {churn_rate:.1f}% < 20%. "
            "Consider class_weight='balanced' or resampling strategies."
        )
    else:
        logger.success(f"Class balance acceptable: churn rate {churn_rate:.1f}%.")

    logger.info(sep)
    logger.success("Target audit complete.")
    logger.info(sep)

    return report


def plot_target_distribution(
    target_report: dict[str, Any],
    output_path: Path = constants.IMAGES_EDA_DIR / "target_distribution.png",
) -> Path:
    """
    Generate and save side-by-side target distribution plot.

    Produces two subplots:
        - Left: absolute count per class (annotated bar chart)
        - Right: relative proportion per class (pie chart with explode on churn slice)

    Saved as high-resolution PNG suitable for reports (300 dpi).

    Args:
        target_report: dict returned by audit_target().
        output_path: destination path for the PNG file.

    Returns:
        Path to the saved figure.

    Example:
        >>> report = audit_target(df)
        >>> path = plot_target_distribution(report)
        >>> assert path.exists()
    """
    counts = target_report["counts"]
    proportions = target_report["proportions"]
    churn_rate = target_report["churn_rate"]
    attrited_label = constants.ATTRITED_LABEL

    labels = list(counts.keys())
    abs_values = [counts[label] for label in labels]
    pct_values = [proportions[label] for label in labels]

    # Color: red for churned, green for existing
    palette = {
        attrited_label: "#c0392b",
        "Existing Customer": "#27ae60",
    }
    colors = [palette.get(label, "#95a5a6") for label in labels]

    sns.set_theme(style="whitegrid", font_scale=1.1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle(
        f"Target Variable Distribution — Attrition Flag\nChurn rate: {churn_rate:.1f}%",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    # --- Left: Absolute count ---
    bars_abs = axes[0].bar(labels, abs_values, color=colors, edgecolor="white", linewidth=0.8)
    axes[0].set_title("Absolute Count", fontweight="bold")
    axes[0].set_xlabel("Attrition Status")
    axes[0].set_ylabel("Number of Customers")
    axes[0].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    for bar, val in zip(bars_abs, abs_values, strict=False):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 50,
            f"{val:,}",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )
    axes[0].set_ylim(0, max(abs_values) * 1.15)
    axes[0].tick_params(axis="x", labelsize=10)

    # --- Right: Pie chart ---
    explode = [0.03] * len(labels)
    explode[labels.index(attrited_label)] = 0.08  # highlight churn slice
    wedge_props = {"edgecolor": "white", "linewidth": 2}
    axes[1].pie(
        pct_values,
        labels=labels,
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        explode=explode,
        wedgeprops=wedge_props,
        textprops={"fontsize": 11},
    )
    axes[1].set_title("Relative Proportion (%)", fontweight="bold")

    # --- Imbalance annotation ---
    if target_report["critical_imbalance"]:
        fig.text(
            0.5,
            -0.04,
            "Critical imbalance: accuracy is not informative. Use Recall, Precision or PR-AUC.",
            ha="center",
            fontsize=10,
            color="#c0392b",
            fontstyle="italic",
        )
    elif target_report["is_imbalanced"]:
        fig.text(
            0.5,
            -0.04,
            "Imbalanced dataset: consider class_weight='balanced' or resampling.",
            ha="center",
            fontsize=10,
            color="#e67e22",
            fontstyle="italic",
        )

    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()

    logger.success(f"Target distribution plot saved: {output_path}")

    return Path(output_path)
