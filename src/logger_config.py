"""
Logging Configuration for Churn Prediction Project.

This module configures loguru for consistent logging across all modules.
It sets up file rotation, formatting, and log levels.

Author: Fabio Carvalho Lima
Date: 2026-02-23
"""

import sys

from loguru import logger

from src.constants import LOG_FILE_PATH, LOGS_DIR


def setup_logger(
    log_level: str = "INFO",
    rotation: str = "10 MB",
    retention: str = "1 week",
    console_output: bool = True,
) -> None:
    """
    Configure loguru logger with file and console outputs.

    This function sets up loguru with:
    - File output with automatic rotation
    - Optional console output with colors
    - Consistent formatting across all logs
    - Automatic cleanup of old logs

    Args:
        log_level: Minimum log level (DEBUG, INFO, SUCCESS, WARNING, ERROR, CRITICAL)
        rotation: When to rotate log files (size or time-based)
        retention: How long to keep old log files
        console_output: Whether to output logs to console (stdout)

    Example:
        >>> from logger_config import setup_logger
        >>> setup_logger(log_level="DEBUG", console_output=True)
        >>> from loguru import logger
        >>> logger.info("Logger is configured!")
    """
    # Remove default logger
    logger.remove()

    # Ensure logs directory exists
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    # Add console output (colorized and formatted)
    if console_output:
        logger.add(
            sys.stdout,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
            "<level>{message}</level>",
            level=log_level,
            colorize=True,
        )

    # Add file output (with rotation and retention)
    logger.add(
        LOG_FILE_PATH,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level=log_level,
        rotation=rotation,  # Rotate when file reaches 10 MB
        retention=retention,  # Keep logs for 1 week
        compression="zip",  # Compress rotated logs
        backtrace=True,  # Enable detailed tracebacks
        diagnose=True,  # Enable variable values in tracebacks
    )

    logger.info("Logger configured successfully")
    logger.debug(f"Log file: {LOG_FILE_PATH}")
    logger.debug(f"Log level: {log_level}")
    logger.debug(f"Console output: {console_output}")


# Configure logger when this module is imported
setup_logger(log_level="INFO", console_output=True)


if __name__ == "__main__":
    # Test different log levels
    logger.debug("This is a DEBUG message")
    logger.info("This is an INFO message")
    logger.success("This is a SUCCESS message")
    logger.warning("This is a WARNING message")
    logger.error("This is an ERROR message")

    # Test exception logging
    try:
        result = 1 / 0
    except ZeroDivisionError:
        logger.exception("Exception caught and logged with full traceback")

    logger.info(f"Logs are being written to: {LOG_FILE_PATH}")
