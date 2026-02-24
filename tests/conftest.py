"""
Pytest Configuration — Test Session Setup.

Configures loguru to write test logs to logs/churn_library_tests.log.
This runs automatically before any test — no import needed in test files.

Sets the matplotlib backend to 'Agg' (non-interactive) before any test
module imports pyplot, so that plot tests run safely in headless environments.

The log file captures:
    - Test pass/fail messages (INFO/ERROR via logger.success/logger.error)
    - Pipeline logs triggered by functions under test
    - Full tracebacks on failures

Author: Fabio Carvalho Lima
Date: 2026-02-23
"""

import matplotlib
from loguru import logger

from src import constants

matplotlib.use("Agg")


def pytest_configure(config):
    """
    Hook called by pytest before test collection.

    Adds a loguru file sink that persists for the entire test session.
    The file is overwritten on each run (mode='w') to keep logs clean.
    """
    constants.ensure_directories_exist()

    log_path = constants.LOGS_DIR / "churn_library_tests.log"

    logger.add(
        log_path,
        mode="w",
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {module}:{function}:{line} - {message}",
        encoding="utf-8",
    )

    logger.info("=" * 60)
    logger.info("TEST SESSION START")
    logger.info(f"Log file: {log_path}")
    logger.info("=" * 60)
