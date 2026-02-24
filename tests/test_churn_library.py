"""
Testes para src/churn_library.py.

Segue o molde fornecido pelo curso (churn_script_logging_and_tests.py):
  - Funções de teste independentes (não classes)
  - Padrão try/except com logger.info para SUCCESS e logger.error para falhas
  - Resultados registrados em logs/churn_library.log via loguru

Funções testadas:
  - import_data                        (implementada)
  - _log_initial_data_collection_report (implementada — coberta via test_main)
  - perform_eda                         (testa contrato de retorno + side-effects)
  - encoder_helper                      (testa contrato de retorno + colunas)
  - perform_feature_engineering         (testa contrato de retorno + splits)
  - train_models                        (testa contrato de retorno + artefatos)
  - predict_churn                       (implementada — dependências mockadas)
  - classification_report_image         (implementada — caminho mockado)
  - feature_importance_plot             (implementada — modelo mockado)
  - main                                (implementada — dependências mockadas)

Author: Fabio Carvalho Lima
Date: 2026-02-23
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from loguru import logger  # noqa: E402

import src.churn_library as churn_library  # noqa: E402
from src import constants  # noqa: E402

# ============================================================================
# FIXTURES
# ============================================================================


@pytest.fixture
def df_sample():
    """
    DataFrame mínimo compatível com as implementações reais do pipeline.

    Inclui todas as colunas necessárias para perform_eda, encoder_helper
    e perform_feature_engineering. Usa o dataset real via constants.DATA_PATH
    para garantir compatibilidade com KEEP_COLUMNS e CATEGORICAL_COLUMNS.
    """
    from src.loader import import_data as _load_data

    return _load_data(constants.DATA_PATH, drop_cols=["CLIENTNUM"])


@pytest.fixture
def csv_with_clientnum(tmp_path):
    """CSV onde CLIENTNUM aparece como coluna regular (a ser removida pelo import_data)."""
    df = pd.DataFrame(
        {
            "CLIENTNUM": [768805383, 818770008, 713982108],
            "Feature_A": [1.0, 2.0, 3.0],
            "Feature_B": [10, 20, 30],
        }
    )
    # to_csv() adiciona índice inteiro como primeira coluna;
    # loader lê com index_col=0, deixando CLIENTNUM como coluna regular.
    csv_file = tmp_path / "bank_data.csv"
    df.to_csv(csv_file)
    return csv_file


@pytest.fixture
def target_report():
    """Relatório mínimo retornado por audit_target para uso nos mocks de main()."""
    return {
        "target_column": "Attrition_Flag",
        "counts": {"Attrited Customer": 1, "Existing Customer": 3},
        "proportions": {"Attrited Customer": 25.0, "Existing Customer": 75.0},
        "churn_rate": 25.0,
        "is_imbalanced": False,
        "critical_imbalance": False,
    }


# ============================================================================
# test_import_data
# Mapeia para test_import do molde do curso.
# ============================================================================


@pytest.mark.unit
def test_import_data(csv_with_clientnum):
    """
    Testa import_data: carregamento de CSV, remoção de CLIENTNUM e validação de shape.
    """
    try:
        df = churn_library.import_data(csv_with_clientnum)
        logger.info("Testing import_data: SUCCESS")
    except FileNotFoundError as err:
        logger.error("Testing import_data: arquivo CSV não encontrado")
        raise err
    except Exception as err:
        logger.error(f"Testing import_data: erro inesperado — {err}")
        raise err

    try:
        assert isinstance(df, pd.DataFrame), "Retorno deve ser um DataFrame"
        assert df.shape[0] > 0, "DataFrame não pode ter zero linhas"
        assert df.shape[1] > 0, "DataFrame não pode ter zero colunas"
        assert "CLIENTNUM" not in df.columns, "CLIENTNUM deve ser removido"
        logger.info("Testing import_data — shape e ausência de CLIENTNUM: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing import_data: asserção falhou — {err}")
        raise err


@pytest.mark.unit
def test_import_data_file_not_found():
    """Testa que FileNotFoundError é propagado para arquivo inexistente."""
    try:
        with pytest.raises(FileNotFoundError):
            churn_library.import_data("/caminho/inexistente/arquivo.csv")
        logger.info("Testing import_data_file_not_found: SUCCESS")
    except Exception as err:
        logger.error(f"Testing import_data_file_not_found: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_import_data_empty_csv(tmp_path):
    """Testa que arquivo CSV vazio lança EmptyDataError."""
    empty = tmp_path / "empty.csv"
    empty.write_text("")
    try:
        with pytest.raises(pd.errors.EmptyDataError):
            churn_library.import_data(empty)
        logger.info("Testing import_data_empty_csv: SUCCESS")
    except Exception as err:
        logger.error(f"Testing import_data_empty_csv: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_import_data_delegates_to_loader(csv_with_clientnum):
    """Testa que import_data delega para _load_data com drop_cols=['CLIENTNUM']."""
    try:
        with patch("src.churn_library._load_data") as mock_loader:
            mock_loader.return_value = pd.DataFrame({"A": [1, 2]})
            churn_library.import_data(csv_with_clientnum)
            mock_loader.assert_called_once_with(csv_with_clientnum, drop_cols=["CLIENTNUM"])
        logger.info("Testing import_data_delegates_to_loader: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing import_data_delegates_to_loader: asserção falhou — {err}")
        raise err


# ============================================================================
# test_perform_eda
# Mapeia para test_eda do molde do curso.
# Função ainda é stub (pass) — testa apenas que não lança exceção.
# ============================================================================


@pytest.mark.unit
def test_perform_eda(df_sample):
    """
    Testa perform_eda: deve salvar os 5 plots esperados em images/eda/.

    perform_eda requer coluna Churn (0/1) — adicionada aqui antes de chamar.
    """
    df = df_sample.copy()
    df[constants.CHURN_COLUMN] = (df[constants.TARGET_COLUMN] == constants.ATTRITED_LABEL).astype(
        int
    )

    expected_files = [
        "churn_distribution.png",
        "customer_age_distribution.png",
        "marital_status_distribution.png",
        "total_trans_ct_distribution.png",
        "correlation_heatmap.png",
    ]

    try:
        result = churn_library.perform_eda(df)
        logger.info("Testing perform_eda: SUCCESS")
    except Exception as err:
        logger.error(f"Testing perform_eda: FALHOU — {err}")
        raise err

    try:
        assert result is None, "perform_eda deve retornar None"
        for fname in expected_files:
            fpath = constants.IMAGES_EDA_DIR / fname
            assert fpath.exists(), f"Plot não encontrado: {fname}"
        logger.info("Testing perform_eda — 5 plots verificados: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing perform_eda: asserção falhou — {err}")
        raise err


# ============================================================================
# test_encoder_helper
# Mapeia para test_encoder_helper do molde do curso.
# ============================================================================


@pytest.mark.unit
def test_encoder_helper(df_sample):
    """
    Testa encoder_helper: deve criar colunas encoded e preservar originais.

    encoder_helper requer coluna Churn (0/1) como target de encoding.
    """
    df = df_sample.copy()
    df[constants.CHURN_COLUMN] = (df[constants.TARGET_COLUMN] == constants.ATTRITED_LABEL).astype(
        int
    )

    try:
        result = churn_library.encoder_helper(
            df, constants.CATEGORICAL_COLUMNS, constants.CHURN_COLUMN
        )
        logger.info("Testing encoder_helper: SUCCESS")
    except Exception as err:
        logger.error(f"Testing encoder_helper: FALHOU — {err}")
        raise err

    try:
        assert isinstance(result, pd.DataFrame), "Deve retornar um DataFrame"
        for col in constants.CATEGORICAL_COLUMNS:
            encoded_col = f"{col}_{constants.CHURN_COLUMN}"
            assert encoded_col in result.columns, f"Coluna encoded '{encoded_col}' não encontrada"
            assert result[encoded_col].between(0, 1).all(), (
                f"Valores de '{encoded_col}' devem estar em [0, 1]"
            )
            assert col in result.columns, f"Coluna original '{col}' deve ser preservada"
        logger.info(
            f"Testing encoder_helper — "
            f"{len(constants.CATEGORICAL_COLUMNS)} colunas encoded: SUCCESS"
        )
    except AssertionError as err:
        logger.error(f"Testing encoder_helper: asserção falhou — {err}")
        raise err


# ============================================================================
# test_perform_feature_engineering
# Mapeia para test_perform_feature_engineering do molde do curso.
# ============================================================================


@pytest.mark.unit
def test_perform_feature_engineering(df_sample):
    """
    Testa perform_feature_engineering: deve retornar splits válidos.
    """
    df = df_sample.copy()
    df[constants.CHURN_COLUMN] = (df[constants.TARGET_COLUMN] == constants.ATTRITED_LABEL).astype(
        int
    )

    try:
        result = churn_library.perform_feature_engineering(df, constants.CHURN_COLUMN)
        logger.info("Testing perform_feature_engineering: SUCCESS")
    except Exception as err:
        logger.error(f"Testing perform_feature_engineering: FALHOU — {err}")
        raise err

    try:
        assert len(result) == 4, "Deve retornar exatamente 4 objetos"
        X_train, X_test, y_train, y_test = result  # noqa: N806
        assert X_train.shape[1] == len(constants.KEEP_COLUMNS), "Número de features incorreto"
        assert set(y_train.unique()).issubset({0, 1}), "y_train deve ser binário"
        assert set(y_test.unique()).issubset({0, 1}), "y_test deve ser binário"
        total = len(X_train) + len(X_test)
        test_ratio = len(X_test) / total
        assert 0.28 <= test_ratio <= 0.32, f"Split esperado ~30%, obtido {test_ratio:.2%}"
        logger.info(
            f"Testing perform_feature_engineering — "
            f"train: {X_train.shape}, test: {X_test.shape}: SUCCESS"
        )
    except AssertionError as err:
        logger.error(f"Testing perform_feature_engineering: asserção falhou — {err}")
        raise err


# ============================================================================
# test_train_models
# Mapeia para test_train_models do molde do curso.
# ============================================================================


@pytest.mark.unit
def test_train_models(df_sample):
    """
    Testa train_models: deve salvar modelos e imagens de resultados.

    Usa dados reais — GridSearchCV com cv=5 requer mínimo de 5 amostras
    por fold, incompatível com dados sintéticos pequenos.
    """
    df = df_sample.copy()
    df[constants.CHURN_COLUMN] = (df[constants.TARGET_COLUMN] == constants.ATTRITED_LABEL).astype(
        int
    )
    X_train, X_test, y_train, y_test = churn_library.perform_feature_engineering(  # noqa: N806
        df, constants.CHURN_COLUMN
    )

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
        result = churn_library.train_models(X_train, X_test, y_train, y_test)
        logger.info("Testing train_models: SUCCESS")
    except Exception as err:
        logger.error(f"Testing train_models: FALHOU — {err}")
        raise err

    try:
        assert result is None, "train_models deve retornar None"
        for path in expected_models:
            assert path.exists(), f"Modelo não encontrado: {path.name}"
        for path in expected_images:
            assert path.exists(), f"Imagem não encontrada: {path.name}"
        logger.info(
            f"Testing train_models — "
            f"{len(expected_models)} modelos e "
            f"{len(expected_images)} imagens verificados: SUCCESS"
        )
    except AssertionError as err:
        logger.error(f"Testing train_models: asserção falhou — {err}")
        raise err


# ============================================================================
# Testes adicionais: main
# _log_initial_data_collection_report is a private function covered
# indirectly by test_main (it is not mocked there, so it executes).
# ============================================================================


@pytest.mark.unit
def test_main(df_sample, target_report):
    """
    Testa main(): pipeline completo com todas as dependências externas mockadas.
    Verifica que cada passo é chamado na ordem correta.
    """
    call_order = []
    eda_inputs = {
        "df": df_sample,
        "features": df_sample,
        "target": pd.Series([0, 0, 0, 1]),
        "churners": df_sample.iloc[:1],
        "existing": df_sample.iloc[1:],
    }
    dummy_splits = (
        pd.DataFrame({"A": [1]}),
        pd.DataFrame({"A": [2]}),
        pd.Series([0]),
        pd.Series([1]),
    )

    try:
        with (
            patch(
                "src.churn_library.import_data",
                side_effect=lambda _: call_order.append("import") or df_sample,
            ),
            patch(
                "src.churn_library.constants.ensure_directories_exist",
                side_effect=lambda: call_order.append("ensure"),
            ),
            patch(
                "src.churn_library.audit_features",
                side_effect=lambda _: call_order.append("audit_features"),
            ),
            patch(
                "src.churn_library.audit_target",
                side_effect=lambda _: call_order.append("audit_target") or target_report,
            ),
            patch(
                "src.churn_library.plot_target_distribution",
                side_effect=lambda _: call_order.append("plot"),
            ),
            patch(
                "src.churn_library.prepare_eda_inputs",
                side_effect=lambda _: call_order.append("prepare_eda") or eda_inputs,
            ),
            patch(
                "src.churn_library.perform_eda",
                side_effect=lambda _: call_order.append("perform_eda"),
            ),
            patch(
                "src.churn_library.perform_feature_engineering",
                side_effect=lambda *_: call_order.append("feature_eng") or dummy_splits,
            ),
            patch(
                "src.churn_library.train_models",
                side_effect=lambda *_: call_order.append("train_models"),
            ),
        ):
            churn_library.main()
        logger.info("Testing main: SUCCESS")
    except Exception as err:
        logger.error(f"Testing main: FALHOU — {err}")
        raise err

    try:
        expected_steps = [
            "ensure",
            "import",
            "audit_features",
            "audit_target",
            "plot",
            "prepare_eda",
            "perform_eda",
            "feature_eng",
            "train_models",
        ]
        for step in expected_steps:
            assert step in call_order, f"Passo '{step}' não foi chamado"
        assert call_order.index("ensure") < call_order.index("import"), (
            "ensure_directories_exist deve preceder import_data"
        )
        assert call_order.index("perform_eda") < call_order.index("feature_eng"), (
            "perform_eda deve preceder perform_feature_engineering"
        )
        logger.info("Testing main — ordem de execução verificada: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing main: asserção falhou — {err}")
        raise err


@pytest.mark.unit
def test_main_propagates_file_not_found():
    """Testa que FileNotFoundError de import_data é propagado por main()."""
    try:
        with (
            patch(
                "src.churn_library.import_data",
                side_effect=FileNotFoundError("arquivo não encontrado"),
            ),
            patch("src.churn_library.constants.ensure_directories_exist"),
        ):
            with pytest.raises(FileNotFoundError):
                churn_library.main()
        logger.info("Testing main_propagates_file_not_found: SUCCESS")
    except Exception as err:
        logger.error(f"Testing main_propagates_file_not_found: FALHOU — {err}")
        raise err


# ============================================================================
# predict_churn
# Tests use MagicMock(spec=[...]) to suppress auto-created feature_names_in_
# when the column-alignment branch must NOT be exercised.
# ============================================================================


@pytest.mark.unit
def test_predict_churn_raises_file_not_found():
    """predict_churn raises FileNotFoundError when the model file is absent."""
    try:
        with pytest.raises(FileNotFoundError):
            churn_library.predict_churn(
                "/nonexistent/path/model.pkl",
                pd.DataFrame({"A": [1, 2]}),
            )
        logger.info("Testing predict_churn_raises_file_not_found: SUCCESS")
    except Exception as err:
        logger.error(f"Testing predict_churn_raises_file_not_found: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_predict_churn_raises_on_empty_dataframe(tmp_path):
    """predict_churn raises ValueError when X_new is an empty DataFrame."""
    model_path = tmp_path / "model.pkl"
    model_path.write_bytes(b"")

    mock_model = MagicMock(spec=["predict", "predict_proba"])
    try:
        with patch("src.churn_library.joblib.load", return_value=mock_model):
            with pytest.raises(ValueError, match="empty"):
                churn_library.predict_churn(model_path, pd.DataFrame())
        logger.info("Testing predict_churn_raises_on_empty_dataframe: SUCCESS")
    except Exception as err:
        logger.error(f"Testing predict_churn_raises_on_empty_dataframe: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_predict_churn_raises_on_missing_features(tmp_path):
    """predict_churn raises ValueError when X_new lacks features the model expects."""
    model_path = tmp_path / "model.pkl"
    model_path.write_bytes(b"")

    mock_model = MagicMock()
    mock_model.feature_names_in_ = np.array(["feat_A", "feat_B", "feat_C"])

    X_incomplete = pd.DataFrame({"feat_A": [1.0]})  # feat_B and feat_C missing
    try:
        with patch("src.churn_library.joblib.load", return_value=mock_model):
            with pytest.raises(ValueError, match="missing features"):
                churn_library.predict_churn(model_path, X_incomplete)
        logger.info("Testing predict_churn_raises_on_missing_features: SUCCESS")
    except Exception as err:
        logger.error(f"Testing predict_churn_raises_on_missing_features: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_predict_churn_output_shape_and_columns(tmp_path):
    """predict_churn returns a DataFrame with predicted_churn and churn_probability."""
    model_path = tmp_path / "model.pkl"
    model_path.write_bytes(b"")

    X_new = pd.DataFrame({"A": [1.0, 2.0, 3.0]})

    mock_model = MagicMock(spec=["predict", "predict_proba"])
    mock_model.predict.return_value = np.array([0, 1, 0])
    mock_model.predict_proba.return_value = np.array(
        [[0.8, 0.2], [0.3, 0.7], [0.9, 0.1]]
    )

    try:
        with patch("src.churn_library.joblib.load", return_value=mock_model):
            result = churn_library.predict_churn(model_path, X_new)

        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["predicted_churn", "churn_probability"]
        assert len(result) == 3
        logger.info("Testing predict_churn_output_shape_and_columns: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing predict_churn_output_shape_and_columns: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_predict_churn_preserves_input_index(tmp_path):
    """predict_churn preserves the index of the input DataFrame."""
    model_path = tmp_path / "model.pkl"
    model_path.write_bytes(b"")

    X_new = pd.DataFrame({"A": [1.0, 2.0]}, index=[42, 99])

    mock_model = MagicMock(spec=["predict", "predict_proba"])
    mock_model.predict.return_value = np.array([0, 1])
    mock_model.predict_proba.return_value = np.array([[0.8, 0.2], [0.3, 0.7]])

    try:
        with patch("src.churn_library.joblib.load", return_value=mock_model):
            result = churn_library.predict_churn(model_path, X_new)

        assert list(result.index) == [42, 99]
        logger.info("Testing predict_churn_preserves_input_index: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing predict_churn_preserves_input_index: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_predict_churn_aligns_column_order(tmp_path):
    """predict_churn reorders X_new to match the model's training column order."""
    model_path = tmp_path / "model.pkl"
    model_path.write_bytes(b"")

    # Columns in wrong order relative to model expectation
    X_new = pd.DataFrame({"B": [2.0], "A": [1.0]})

    mock_model = MagicMock()
    mock_model.feature_names_in_ = np.array(["A", "B"])
    mock_model.predict.return_value = np.array([0])
    mock_model.predict_proba.return_value = np.array([[0.8, 0.2]])

    try:
        with patch("src.churn_library.joblib.load", return_value=mock_model):
            churn_library.predict_churn(model_path, X_new)

        passed_X = mock_model.predict.call_args[0][0]
        assert list(passed_X.columns) == ["A", "B"]
        logger.info("Testing predict_churn_aligns_column_order: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing predict_churn_aligns_column_order: FALHOU — {err}")
        raise err


# ============================================================================
# classification_report_image
# ============================================================================


@pytest.mark.unit
def test_classification_report_image_saves_both_pngs(tmp_path):
    """classification_report_image must write one PNG per model to IMAGES_RESULTS_DIR."""
    y_train = pd.Series([0, 1, 0, 1, 0])
    y_test = pd.Series([0, 1, 0])
    preds_rf_train = np.array([0, 1, 0, 1, 0])
    preds_lr_train = np.array([0, 1, 0, 0, 0])
    preds_rf_test = np.array([0, 1, 0])
    preds_lr_test = np.array([0, 1, 1])

    try:
        with patch("src.churn_library.constants.IMAGES_RESULTS_DIR", tmp_path):
            churn_library.classification_report_image(
                y_train,
                y_test,
                preds_lr_train,
                preds_rf_train,
                preds_lr_test,
                preds_rf_test,
            )

        assert (tmp_path / "classification_report_random_forest.png").exists()
        assert (tmp_path / "classification_report_logistic_regression.png").exists()
        logger.info("Testing classification_report_image_saves_both_pngs: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing classification_report_image_saves_both_pngs: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_classification_report_image_returns_none(tmp_path):
    """classification_report_image must return None (side-effect only function)."""
    y = pd.Series([0, 1, 0, 1])
    preds = np.array([0, 1, 0, 1])

    try:
        with patch("src.churn_library.constants.IMAGES_RESULTS_DIR", tmp_path):
            result = churn_library.classification_report_image(
                y, y, preds, preds, preds, preds
            )

        assert result is None
        logger.info("Testing classification_report_image_returns_none: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing classification_report_image_returns_none: FALHOU — {err}")
        raise err


# ============================================================================
# feature_importance_plot
# ============================================================================


@pytest.mark.unit
def test_feature_importance_plot_saves_file(tmp_path):
    """feature_importance_plot must write a non-empty PNG at output_pth."""
    output = tmp_path / "feat_importance.png"
    X_data = pd.DataFrame({"feat_A": [1, 2, 3], "feat_B": [4, 5, 6]})

    mock_model = MagicMock()
    mock_model.feature_importances_ = np.array([0.6, 0.4])

    try:
        churn_library.feature_importance_plot(mock_model, X_data, output)
        assert output.exists(), "PNG file was not created"
        assert output.stat().st_size > 0, "PNG file is empty"
        logger.info("Testing feature_importance_plot_saves_file: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing feature_importance_plot_saves_file: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_feature_importance_plot_returns_none(tmp_path):
    """feature_importance_plot must return None (side-effect only function)."""
    output = tmp_path / "feat_importance.png"
    X_data = pd.DataFrame({"feat_A": [1, 2]})

    mock_model = MagicMock()
    mock_model.feature_importances_ = np.array([1.0])

    try:
        result = churn_library.feature_importance_plot(mock_model, X_data, output)
        assert result is None
        logger.info("Testing feature_importance_plot_returns_none: SUCCESS")
    except AssertionError as err:
        logger.error(f"Testing feature_importance_plot_returns_none: FALHOU — {err}")
        raise err
