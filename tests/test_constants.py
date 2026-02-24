"""
Unit tests for src/constants.py.

Covers:
    - ensure_directories_exist: creates all required output directories

Design:
    - monkeypatch redirects every directory constant to tmp_path to avoid
      touching the real filesystem outside the test sandbox
    - Tests verify idempotency (calling twice must not raise)

Author: Fabio Carvalho Lima
Date: 2026-02-24
"""

import pytest
from loguru import logger

from src import constants


# ============================================================================
# ensure_directories_exist
# ============================================================================


@pytest.fixture
def patched_dirs(tmp_path, monkeypatch):
    """
    Redirect all directory constants to sub-paths of tmp_path.

    ensure_directories_exist() reads these names from the module globals at
    call time, so monkeypatch.setattr is sufficient — no import-time binding.
    """
    dirs = {
        "DATA_DIR": tmp_path / "data",
        "IMAGES_DIR": tmp_path / "images",
        "IMAGES_EDA_DIR": tmp_path / "images" / "eda",
        "IMAGES_RESULTS_DIR": tmp_path / "images" / "results",
        "MODELS_DIR": tmp_path / "models",
        "LOGS_DIR": tmp_path / "logs",
    }
    for attr, path in dirs.items():
        monkeypatch.setattr(constants, attr, path)
    return dirs


@pytest.mark.unit
def test_ensure_directories_exist_creates_all_dirs(patched_dirs):
    """All six output directories must be created by ensure_directories_exist."""
    try:
        constants.ensure_directories_exist()
        logger.info("Testing ensure_directories_exist_creates_all_dirs: SUCCESS")
    except Exception as err:
        logger.error(f"Testing ensure_directories_exist_creates_all_dirs: FALHOU — {err}")
        raise err

    try:
        for name, path in patched_dirs.items():
            assert path.exists(), f"Directory not created: {name} → {path}"
            assert path.is_dir(), f"Expected directory, got file: {name}"
        logger.info("Testing ensure_directories_exist — all dirs present: SUCCESS")
    except AssertionError as err:
        logger.error(
            f"Testing ensure_directories_exist — all dirs present: FALHOU — {err}"
        )
        raise err


@pytest.mark.unit
def test_ensure_directories_exist_is_idempotent(patched_dirs):
    """Calling ensure_directories_exist twice must not raise an error."""
    try:
        constants.ensure_directories_exist()
        constants.ensure_directories_exist()
        logger.info("Testing ensure_directories_exist_is_idempotent: SUCCESS")
    except Exception as err:
        logger.error(f"Testing ensure_directories_exist_is_idempotent: FALHOU — {err}")
        raise err


@pytest.mark.unit
def test_ensure_directories_exist_creates_nested_dirs(patched_dirs):
    """Nested directories (images/eda, images/results) must be created even if parent is missing."""
    try:
        constants.ensure_directories_exist()
        assert patched_dirs["IMAGES_EDA_DIR"].exists()
        assert patched_dirs["IMAGES_RESULTS_DIR"].exists()
        logger.info("Testing ensure_directories_exist_creates_nested_dirs: SUCCESS")
    except AssertionError as err:
        logger.error(
            f"Testing ensure_directories_exist_creates_nested_dirs: FALHOU — {err}"
        )
        raise err
