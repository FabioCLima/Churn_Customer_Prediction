"""
Churn Prediction Library.

This module is the central pipeline for identifying credit card customers
likely to churn. It orchestrates all steps of the data science process:
EDA, feature engineering, model training, and evaluation.

Author: Fabio Carvalho Lima
Date: 2026-02-23
"""

# =========================
# Standard library
# =========================
import os
from pathlib import Path
from typing import Protocol, cast

# =========================
# Third-party
# =========================
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from loguru import logger
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import RocCurveDisplay, classification_report
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# =========================
# Local application
# =========================
from src import constants
from src.audit_input_data import (
    audit_features,
    audit_target,
    plot_target_distribution,
)
from src.loader import import_data as _load_data
from src.logger_config import setup_logger
from src.pre_eda import prepare_eda_inputs


# ---------------------------------------------------------------------------
# Structural type: any model that exposes feature_importances_
# ---------------------------------------------------------------------------
class _SupportsFeatureImportances(Protocol):
    """Structural type for estimators that expose feature_importances_."""

    feature_importances_: np.ndarray


def import_data(pth: str | Path) -> pd.DataFrame:
    """
    Return dataframe for the CSV found at pth.

    Delegates to src.loader.import_data, dropping non-feature columns.
    Error handling and logging are the caller's responsibility.

    input:
            pth: a path to the csv (str or Path)
    output:
            df: pandas dataframe
    """
    return _load_data(pth, drop_cols=["CLIENTNUM"])


def _log_initial_data_collection_report(df: pd.DataFrame) -> None:
    """
    Log the Initial Data Collection Report (CRISP-DM 2.1.1).

    Scope: data acquisition and loading only.
    Data description and quality checks belong to CRISP-DM 2.2 and 2.4.

    input:
            df: pandas dataframe
    output:
            None
    """
    separator = "=" * 60

    logger.info(separator)
    logger.info("CRISP-DM 2.1.1 — INITIAL DATA COLLECTION REPORT")
    logger.info(separator)
    logger.info(f"Dataset     : {constants.DATA_PATH.name}")
    logger.info(
        "Source      : Udacity ML DevOps Engineer course (public study dataset)"
    )
    logger.info(f"Location    : {constants.DATA_PATH}")
    logger.info("Format      : CSV — flat file, static snapshot")
    logger.info("Method      : pandas.read_csv() via src.loader.import_data()")
    logger.info("Dropped col : CLIENTNUM — unique identifier, no predictive value")
    logger.info(f"Loaded      : {df.shape[0]} rows x {df.shape[1]} columns")
    logger.success(
        "Data loaded successfully into analysis environment. "
        "No acquisition issues found."
    )
    logger.info(separator)


def perform_eda(df: pd.DataFrame) -> None:
    """
    Perform EDA on df and save figures to images folder.

    Generates five plots following the original notebook analysis:
        1. Churn distribution histogram
        2. Customer Age distribution histogram
        3. Marital Status normalized bar chart
        4. Total Transaction Count distribution (histplot + KDE)
        5. Feature correlation heatmap (Spearman)

    Note: Spearman correlation is used instead of Pearson — more robust
    for non-normal distributions confirmed during feature analysis.

    input:
            df: pandas dataframe — must contain columns:
                Churn, Customer_Age, Marital_Status, Total_Trans_Ct
    output:
            None
    """
    required_cols = {"Churn", "Customer_Age", "Marital_Status", "Total_Trans_Ct"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"perform_eda: missing required columns: {missing}")

    logger.info("Performing EDA — generating 5 plots...")

    # 1 — Churn distribution
    plt.figure(figsize=(20, 10))
    df["Churn"].hist()
    plt.title("Churn Distribution")
    plt.xlabel("Churn (0 = Existing, 1 = Attrited)")
    plt.ylabel("Count")
    plt.savefig(
        constants.IMAGES_EDA_DIR / "churn_distribution.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()

    # 2 — Customer Age distribution
    plt.figure(figsize=(20, 10))
    df["Customer_Age"].hist()
    plt.title("Customer Age Distribution")
    plt.xlabel("Age")
    plt.ylabel("Count")
    plt.savefig(
        constants.IMAGES_EDA_DIR / "customer_age_distribution.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()

    # 3 — Marital Status normalized bar chart
    plt.figure(figsize=(20, 10))
    df["Marital_Status"].value_counts(normalize=True).plot(kind="bar")
    plt.title("Marital Status (Normalized)")
    plt.xlabel("Marital Status")
    plt.ylabel("Proportion")
    plt.savefig(
        constants.IMAGES_EDA_DIR / "marital_status_distribution.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()

    # 4 — Total Transaction Count distribution + KDE
    plt.figure(figsize=(20, 10))
    sns.histplot(data=df, x="Total_Trans_Ct", stat="density", kde=True)
    plt.title("Total Transaction Count Distribution")
    plt.xlabel("Total_Trans_Ct")
    plt.savefig(
        constants.IMAGES_EDA_DIR / "total_trans_ct_distribution.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()

    # 5 — Spearman correlation heatmap
    plt.figure(figsize=(20, 10))
    sns.heatmap(
        df.corr(method="spearman", numeric_only=True),
        annot=False,
        cmap="Dark2_r",
        linewidths=2,
    )
    plt.title("Spearman Correlation Heatmap")
    plt.savefig(
        constants.IMAGES_EDA_DIR / "correlation_heatmap.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()

    logger.success("EDA complete — 5 plots saved to images/eda/")


def encoder_helper(
    df: pd.DataFrame,
    category_lst: list[str],
    response: str,
) -> pd.DataFrame:
    """
    Encode categorical columns using target encoding.

    For each column in category_lst, creates a new column
    '{col}_{response}' containing the mean churn rate of that category.
    Original categorical columns are preserved — column selection
    is the responsibility of perform_feature_engineering().

    This approach (target encoding) replaces each category with the
    proportion of churn observed in that group, preserving ordinal
    relationships naturally without requiring explicit ordering.

    Note: Unknown categories in production data should be handled
    with a fallback to the global mean — not implemented here as
    this dataset has no unseen categories at inference time.

    input:
            df: pandas dataframe containing the Churn column
            category_lst: list of categorical column names to encode
            response: name of the target column (e.g. 'Churn')
    output:
            df: pandas dataframe with new encoded columns added
    """
    df = df.copy()

    for col in category_lst:
        if col not in df.columns:
            logger.warning(f"Column '{col}' not found — skipping encoding.")
            continue

        group_means = df.groupby(col)[response].mean()
        new_col = f"{col}_{response}"
        df[new_col] = df[col].map(group_means)

        logger.info(f"Encoded '{col}' → '{new_col}'")
        for category, mean in group_means.items():
            logger.debug(f"  {category:<30}: {mean:.4f}")

    return df


def perform_feature_engineering(
    df: pd.DataFrame,
    response: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Encode categorical features and prepare train/test splits.

    Orchestrates the full feature preparation pipeline:
        1. Split into train/test sets (70/30, random_state=42) on raw data
        2. Encode categorical columns via target encoding (train-only fit)
        3. Apply train encodings to test set (no recomputation — prevents leakage)
        4. Select final feature set (keep_cols from constants)

    Split is performed before encoding to prevent target leakage:
    group means are computed exclusively from training rows, then
    mapped onto the test set without refitting.

    The test size of 0.3 follows the original notebook. random_state=42
    ensures reproducibility across runs.

    input:
            df: pandas dataframe containing the Churn column (0/1)
            response: name of the target column (e.g. 'Churn')
    output:
            X_train: X training data
            X_test: X testing data
            y_train: y training data
            y_test: y testing data
    """
    logger.info("Starting feature engineering — split → encode → select features...")

    # Step 1 — Split raw data first to prevent target encoding leakage
    df_train, df_test = train_test_split(df, test_size=0.3, random_state=42)

    # Step 2 — Target encode on train only (no leakage from test labels)
    df_train_encoded = encoder_helper(df_train, constants.CATEGORICAL_COLUMNS, response)

    # Step 3 — Apply train-derived encodings to test (map only, no refit)
    df_test_encoded = df_test.copy()
    for col in constants.CATEGORICAL_COLUMNS:
        if col not in df_train.columns:
            continue
        new_col = f"{col}_{response}"
        group_means = df_train.groupby(col)[response].mean()
        df_test_encoded[new_col] = df_test[col].map(group_means)

    # Step 4 — Select final feature set
    X_train = df_train_encoded[constants.KEEP_COLUMNS]  # noqa: N806
    X_test = df_test_encoded[constants.KEEP_COLUMNS]  # noqa: N806
    y_train = df_train_encoded[response]
    y_test = df_test_encoded[response]

    logger.info(f"Feature matrix shape : {X_train.shape}")
    logger.info(f"Target shape         : {y_train.shape}")
    logger.info(f"Churn rate           : {y_train.mean():.3f}")
    logger.info(f"Train size : {X_train.shape[0]} rows")
    logger.info(f"Test size  : {X_test.shape[0]} rows")

    return X_train, X_test, y_train, y_test


def classification_report_image(
    y_train: np.ndarray | pd.Series,
    y_test: np.ndarray | pd.Series,
    y_train_preds_lr: np.ndarray | pd.Series,
    y_train_preds_rf: np.ndarray | pd.Series,
    y_test_preds_lr: np.ndarray | pd.Series,
    y_test_preds_rf: np.ndarray | pd.Series,
) -> None:
    """
    Produce classification report for training and testing results and store
    report as image in images folder.

    Generates two images:
        - images/results/classification_report_random_forest.png
        - images/results/classification_report_logistic_regression.png

    input:
            y_train: training response values
            y_test:  test response values
            y_train_preds_lr: training predictions from logistic regression
            y_train_preds_rf: training predictions from random forest
            y_test_preds_lr: test predictions from logistic regression
            y_test_preds_rf: test predictions from random forest
    output:
             None
    """
    logger.info("Generating classification report images (Random Forest + Logistic Regression)...")
    for model_name, train_preds, test_preds in [
        ("Random Forest", y_train_preds_rf, y_test_preds_rf),
        ("Logistic Regression", y_train_preds_lr, y_test_preds_lr),
    ]:
        plt.rc("figure", figsize=(7, 5))
        plt.figure()
        plt.text(
            0.01,
            1.25,
            f"{model_name} Train",
            {"fontsize": 10},
            fontproperties="monospace",
        )
        plt.text(
            0.01,
            0.7,
            str(classification_report(y_train, train_preds)),
            {"fontsize": 9},
            fontproperties="monospace",
        )
        plt.text(
            0.01,
            0.6,
            f"{model_name} Test",
            {"fontsize": 10},
            fontproperties="monospace",
        )
        plt.text(
            0.01,
            0.05,
            str(classification_report(y_test, test_preds)),
            {"fontsize": 9},
            fontproperties="monospace",
        )
        plt.axis("off")

        fname = model_name.lower().replace(" ", "_")
        output_path = (
            constants.IMAGES_RESULTS_DIR / f"classification_report_{fname}.png"
        )
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.success(f"Classification report saved: {output_path}")


def feature_importance_plot(
    model: _SupportsFeatureImportances,
    X_data: pd.DataFrame,
    output_pth: os.PathLike[str] | str,
) -> None:
    """
    Create and store the feature importances plot.

    Generates a bar chart of feature importances sorted in descending order.

    input:
            model: estimator exposing feature_importances_ (e.g. RandomForestClassifier)
            X_data: pandas dataframe of X values
            output_pth: path to store the figure
    output:
             None
    """
    logger.info(f"Plotting feature importances for {type(model).__name__}...")
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    names = [X_data.columns[i] for i in indices]

    plt.figure(figsize=(20, 5))
    plt.title("Feature Importance")
    plt.ylabel("Importance")
    plt.bar(range(X_data.shape[1]), importances[indices])
    plt.xticks(range(X_data.shape[1]), names, rotation=90)
    plt.tight_layout()
    plt.savefig(output_pth, dpi=150, bbox_inches="tight")
    plt.close()
    logger.success(f"Feature importance plot saved: {output_pth}")


# ---------------------------------------------------------------------------
# Training helpers (decomposed from train_models for single responsibility)
# ---------------------------------------------------------------------------


def _train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> RandomForestClassifier:
    """
    Train Random Forest with GridSearchCV and return best estimator.

    input:
            X_train: training features
            y_train: training labels
    output:
            best_rfc: best RandomForestClassifier from GridSearchCV
    """
    param_grid = {
        "n_estimators": [200, 500],
        "max_features": ["sqrt"],
        "max_depth": [4, 5, 100],
        "criterion": ["gini", "entropy"],
    }
    rfc = RandomForestClassifier(random_state=42)
    cv_rfc = GridSearchCV(estimator=rfc, param_grid=param_grid, cv=5)
    cv_rfc.fit(X_train, y_train)
    best_rfc = cv_rfc.best_estimator_
    logger.success("Random Forest training complete.")
    logger.info(f"Best params: {cv_rfc.best_params_}")
    return best_rfc


def _train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> Pipeline:
    """
    Train Logistic Regression inside a StandardScaler Pipeline.

    Wrapping scaler and estimator in a Pipeline ensures the scaler is saved
    together with the model (Fix-1). The Pipeline's fit() scales X_train and
    trains the estimator in one call; predict/predict_proba apply the fitted
    scaler automatically, so callers never need to scale manually.

    [FIX-1] Addresses ConvergenceWarning: features span incompatible magnitudes
    (e.g. Credit_Limit in thousands vs Avg_Utilization_Ratio in [0, 1]).
    StandardScaler normalises to zero mean and unit variance. Wrapping in
    Pipeline prevents data leakage — scaler is fitted on X_train only.

    input:
            X_train: training features
            y_train: training labels
    output:
            lr_pipeline: fitted Pipeline([scaler, lrc])
    """
    lr_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("lrc", LogisticRegression(solver="lbfgs", max_iter=3000)),
    ])
    lr_pipeline.fit(X_train, y_train)
    logger.success("Logistic Regression training complete.")
    return lr_pipeline


def _save_roc_curve(
    rfc: RandomForestClassifier,
    lr_pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """
    Generate and save ROC curve comparison for both models.

    [FIX-2] curve_kwargs dict required by sklearn >= 1.4 API.

    input:
            rfc: fitted RandomForestClassifier
            lr_pipeline: fitted Pipeline([scaler, lrc])
            X_test: test features (unscaled — pipeline handles scaling)
            y_test: test labels
    output:
            None
    """
    plt.figure(figsize=(15, 8))
    ax = plt.gca()
    RocCurveDisplay.from_estimator(
        rfc,
        X_test,
        y_test,
        ax=ax,
        name="Random Forest",
        curve_kwargs={"alpha": 0.8},
    )
    RocCurveDisplay.from_estimator(
        lr_pipeline,
        X_test,
        y_test,
        ax=ax,
        name="Logistic Regression",
        curve_kwargs={"alpha": 0.8},
    )
    plt.title("ROC Curve Comparison")
    roc_path = constants.IMAGES_RESULTS_DIR / "roc_curve.png"
    plt.savefig(roc_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.success(f"ROC curve saved: {roc_path}")


def train_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> None:
    """
    Train, store model results: images + scores, and store models.

    Trains two models:
        - Random Forest with GridSearchCV (best estimator saved)
        - Logistic Regression inside a StandardScaler Pipeline

    Implementation notes:

        [FIX-1] LogisticRegression convergence failure (ConvergenceWarning).
        Solution: StandardScaler is wrapped in a Pipeline with LogisticRegression.
        The entire pipeline is saved to disk so inference requires no manual
        scaling — the scaler is inseparable from the model at load time.

        [FIX-2] RocCurveDisplay FutureWarning (sklearn >= 1.4).
        Solution: wrap alpha inside the curve_kwargs dict parameter.

    Saves to disk:
        - models/rfc_model.pkl
        - models/logistic_model.pkl  (Pipeline: scaler + lrc)
        - images/results/roc_curve.png
        - images/results/classification_report_random_forest.png
        - images/results/classification_report_logistic_regression.png
        - images/results/feature_importance.png

    input:
              X_train: X training data
              X_test: X testing data
              y_train: y training data
              y_test: y testing data
    output:
              None
    """
    # --- Train ---
    logger.info("Training Random Forest with GridSearchCV...")
    best_rfc = _train_random_forest(X_train, y_train)

    logger.info("Training Logistic Regression (StandardScaler pipeline)...")
    lr_pipeline = _train_logistic_regression(X_train, y_train)

    # --- Predictions ---
    y_train_preds_rf = best_rfc.predict(X_train)
    y_test_preds_rf = best_rfc.predict(X_test)
    y_train_preds_lr = cast(np.ndarray, lr_pipeline.predict(X_train))
    y_test_preds_lr = cast(np.ndarray, lr_pipeline.predict(X_test))

    # --- ROC Curve ---
    _save_roc_curve(best_rfc, lr_pipeline, X_test, y_test)

    # --- Classification Reports ---
    classification_report_image(
        y_train,
        y_test,
        y_train_preds_lr,
        y_train_preds_rf,
        y_test_preds_lr,
        y_test_preds_rf,
    )

    # --- Feature Importance ---
    feature_importance_plot(
        best_rfc,
        X_train,
        constants.IMAGES_RESULTS_DIR / "feature_importance.png",
    )

    # --- Save models ---
    joblib.dump(best_rfc, constants.MODELS_DIR / "rfc_model.pkl")
    joblib.dump(lr_pipeline, constants.MODELS_DIR / "logistic_model.pkl")
    logger.success("Models saved to models/")


# ---------------------------------------------------------------------------
# Inference — load a saved model and score new customers
# ---------------------------------------------------------------------------


def predict_churn(
    model_path: str | Path,
    X_new: pd.DataFrame,
) -> pd.DataFrame:
    """
    Load a saved model and return churn predictions for new customers.

    Supports any estimator persisted by train_models() — either a bare
    RandomForestClassifier or a Pipeline([StandardScaler, LogisticRegression]).
    The Pipeline applies its fitted scaler internally, so X_new must be
    passed unscaled in both cases.

    If the loaded estimator exposes feature_names_in_ (sklearn >= 1.0 default
    when fitted with a DataFrame), the input columns are validated against the
    training feature set and silently reordered to match the training order,
    so callers do not need to manage column alignment manually.

    Returns a DataFrame aligned to X_new's index containing:
        - predicted_churn  : binary class label (0 = Existing, 1 = Attrited)
        - churn_probability: estimated probability of churn (class 1),
                             useful for ranking customers by risk level

    input:
            model_path: path to a .pkl file saved by train_models()
                        (e.g. models/rfc_model.pkl or models/logistic_model.pkl)
            X_new     : unscaled feature matrix with the same columns the model
                        was trained on (constants.KEEP_COLUMNS); any extra
                        columns are ignored after reordering
    output:
            pd.DataFrame with columns ['predicted_churn', 'churn_probability'],
            index preserved from X_new
    """
    model_path = Path(model_path)

    # --- Validate model file ---
    if not model_path.exists():
        raise FileNotFoundError(
            f"predict_churn: model file not found: {model_path}"
        )

    # --- Load model ---
    logger.info(f"Loading model      : {model_path.name}")
    model = joblib.load(model_path)
    logger.info(f"Model type         : {type(model).__name__}")

    # --- Validate input ---
    if X_new.empty:
        raise ValueError("predict_churn: X_new is empty — nothing to predict.")

    # --- Validate and align feature columns ---
    # sklearn sets feature_names_in_ on any estimator fitted with a DataFrame.
    # Checking here catches mismatched pipelines before inference silently fails.
    if hasattr(model, "feature_names_in_"):
        expected_cols = list(model.feature_names_in_)
        missing_cols = set(expected_cols) - set(X_new.columns)
        if missing_cols:
            raise ValueError(
                f"predict_churn: X_new is missing features required by the model: "
                f"{sorted(missing_cols)}"
            )
        X_new = X_new[expected_cols]  # enforce training column order

    logger.info(f"Input shape        : {X_new.shape[0]:,} rows x {X_new.shape[1]} features")

    # --- Score ---
    labels = cast(np.ndarray, model.predict(X_new))
    probabilities = cast(np.ndarray, model.predict_proba(X_new)[:, 1])

    results = pd.DataFrame(
        {
            "predicted_churn": labels,
            "churn_probability": probabilities,
        },
        index=X_new.index,
    )

    # --- Log prediction summary ---
    n_churned = int(results["predicted_churn"].sum())
    churn_rate = results["predicted_churn"].mean() * 100
    logger.info(f"Customers scored   : {len(results):,}")
    logger.info(f"Predicted churners : {n_churned:,} ({churn_rate:.1f}%)")
    logger.success(
        f"predict_churn complete — model: {model_path.name}, "
        f"output shape: {results.shape}"
    )

    return results


def main() -> None:
    """
    Orchestrate the full churn prediction pipeline.

    This is the caller — responsible for error handling, logging,
    and sequencing all pipeline steps in order.
    """
    # Suppress Qt platform warnings in headless environments
    os.environ["QT_QPA_PLATFORM"] = "offscreen"

    # Configure file + console logging for the full pipeline run.
    # Must be called before any logger statement so every message
    # is captured both on stdout and in logs/churn_library.log.
    setup_logger()

    logger.info("=" * 60)
    logger.info("CHURN PREDICTION PIPELINE — START")
    logger.info("=" * 60)

    # Ensure all output directories exist
    constants.ensure_directories_exist()
    logger.info("Output directories verified.")

    # Step 1 — Load data
    try:
        df = import_data(constants.DATA_PATH)
        logger.success(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    except FileNotFoundError as e:
        logger.error(f"Data file not found: {e}")
        raise
    except ValueError as e:
        logger.error(f"Invalid data: {e}")
        raise

    # Step 1.1 — Initial Data Collection Report (CRISP-DM 2.1.1)
    _log_initial_data_collection_report(df)

    # Step 2 — Feature Audit (CRISP-DM 2.2 / 2.4)
    audit_features(df)

    # Step 2.1 — Target Audit (CRISP-DM 2.3)
    target_report = audit_target(df)
    plot_target_distribution(target_report)

    # Step 3 — Prepare EDA inputs
    eda_inputs = prepare_eda_inputs(df)

    # Step 3.1 — EDA plots
    sns.set_theme(style="whitegrid")
    logger.info("Step 3.1 — EDA: saving exploratory plots...")
    perform_eda(eda_inputs["df"])

    # Step 4 — Feature Engineering
    logger.info("Step 4 — Feature Engineering: encoding + train/test split...")
    X_train, X_test, y_train, y_test = perform_feature_engineering(  # noqa: N806
        eda_inputs["df"], constants.CHURN_COLUMN
    )

    # Step 5 — Train models
    logger.info("Step 5 — Model Training: Random Forest + Logistic Regression...")
    train_models(X_train, X_test, y_train, y_test)

    logger.info("=" * 60)
    logger.info("CHURN PREDICTION PIPELINE — DONE")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
