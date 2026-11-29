"""Logging utility writing to both terminal and the logs/ directory."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from singleview3d.utils.config import LoggingConfig, get_project_root

PACKAGE_LOGGER_NAME = "singleview3d"
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _default_logging_config() -> LoggingConfig:
    return LoggingConfig(
        level="INFO",
        log_dir="logs",
        log_filename="singleview3d.log",
        console_output=True,
        file_output=True,
        max_bytes=5_242_880,
        backup_count=3,
    )


def setup_logging(
    config: LoggingConfig | None = None,
    project_root: Path | None = None,
) -> logging.Logger:
    """Configure the SingleView3D package logger for console and file output.

    Args:
        config: Optional LoggingConfig instance. Uses defaults if omitted.
        project_root: Base directory for resolving relative log_dir paths.

    Returns:
        Configured root package logger ('singleview3d').
    """
    cfg = config or _default_logging_config()
    base_dir = project_root or get_project_root()

    logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    logger.setLevel(getattr(logging, cfg.level.upper(), logging.INFO))
    logger.propagate = False

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)

    if cfg.console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    if cfg.file_output:
        log_dir = Path(cfg.log_dir)
        if not log_dir.is_absolute():
            log_dir = base_dir / log_dir
        log_dir.mkdir(parents=True, exist_ok=True)

        log_path = log_dir / cfg.log_filename
        file_handler = RotatingFileHandler(
            filename=log_path,
            maxBytes=cfg.max_bytes,
            backupCount=cfg.backup_count,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the 'singleview3d' namespace."""
    if name == PACKAGE_LOGGER_NAME or name.startswith(f"{PACKAGE_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{PACKAGE_LOGGER_NAME}.{name}")
