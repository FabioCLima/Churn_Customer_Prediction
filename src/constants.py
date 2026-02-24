"""
Path Configuration for Churn Customer Prediction Project.

This module centralizes all directory paths to ensure portability
across different machines and operating systems.

Author: Fabio Carvalho Lima
Date: 2026-02-23
"""

from pathlib import Path

# ============================================================================
# PROJECT PATHS (Relative to project root for portability)
# ============================================================================

# Get project root directory (parent of src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
DATA_PATH = DATA_DIR / "bank_data.csv"

# Output directories
IMAGES_DIR = PROJECT_ROOT / "images"
IMAGES_EDA_DIR = IMAGES_DIR / "eda"
IMAGES_RESULTS_DIR = IMAGES_DIR / "results"

# Model directories
MODELS_DIR = PROJECT_ROOT / "models"

# Logging directories
LOGS_DIR = PROJECT_ROOT / "logs"
LOG_FILE_PATH = LOGS_DIR / "churn_library.log"

# ============================================================================
# COLUMN CONFIGURATION
# ============================================================================

# Target
TARGET_COLUMN = "Attrition_Flag"
CHURN_COLUMN = "Churn"
ATTRITED_LABEL = "Attrited Customer"

# Semantic feature classification
NUMERIC_CONTINUOUS = [
    "Credit_Limit",
    "Total_Trans_Amt",
    "Avg_Open_To_Buy",
    "Total_Revolving_Bal",
    "Avg_Utilization_Ratio",
]

NUMERIC_DISCRETE = [
    "Total_Trans_Ct",
    "Contacts_Count_12_mon",
    "Months_Inactive_12_mon",
    "Total_Relationship_Count",
    "Dependent_count",
    "Customer_Age",
    "Months_on_book",
]

CATEGORICAL_NOMINAL = [
    "Gender",
    "Card_Category",
    "Marital_Status",
]

CATEGORICAL_ORDINAL = {
    "Income_Category": [
        "Less than $40K",
        "$40K - $60K",
        "$60K - $80K",
        "$80K - $120K",
        "$120K +",
        "Unknown",
    ],
    "Education_Level": [
        "Uneducated",
        "High School",
        "College",
        "Graduate",
        "Post-Graduate",
        "Doctorate",
        "Unknown",
    ],
}

# All categorical columns — used by encoder_helper
CATEGORICAL_COLUMNS = CATEGORICAL_NOMINAL + list(CATEGORICAL_ORDINAL.keys())
KEEP_COLUMNS = [
    "Customer_Age",
    "Dependent_count",
    "Months_on_book",
    "Total_Relationship_Count",
    "Months_Inactive_12_mon",
    "Contacts_Count_12_mon",
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Avg_Open_To_Buy",
    "Total_Amt_Chng_Q4_Q1",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Total_Ct_Chng_Q4_Q1",
    "Avg_Utilization_Ratio",
    "Gender_Churn",
    "Education_Level_Churn",
    "Marital_Status_Churn",
    "Income_Category_Churn",
    "Card_Category_Churn",
]

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================


def ensure_directories_exist() -> None:
    """
    Create all necessary directories if they don't exist.

    This function should be called at the start of the pipeline
    to ensure all output directories are available.
    """
    directories = [DATA_DIR, IMAGES_DIR, IMAGES_EDA_DIR, IMAGES_RESULTS_DIR, MODELS_DIR, LOGS_DIR]

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    # When running this file directly, validate paths
    print("=" * 60)
    print("CHURN PREDICTION PROJECT - PATH CONFIGURATION")
    print("=" * 60)

    print(f"\n Project Root: {PROJECT_ROOT}")
    print(f"   Exists: {PROJECT_ROOT.exists()}")

    print(f"\n Data Path: {DATA_PATH}")
    print(f"   Exists: {DATA_PATH.exists()}")

    print(f"\n Models Directory: {MODELS_DIR}")
    print(f"   Exists: {MODELS_DIR.exists()}")

    print(f"\n Images Directory: {IMAGES_DIR}")
    print(f"   Exists: {IMAGES_DIR.exists()}")

    print(f"\n Logs Directory: {LOGS_DIR}")
    print(f"   Exists: {LOGS_DIR.exists()}")

    print("\n" + "=" * 60)
    print("Creating/verifying directories...")
    ensure_directories_exist()
    print(" All directories created/verified!")
    print("=" * 60)
