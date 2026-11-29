"""Unit tests for the logging utility."""

from __future__ import annotations

import logging
from pathlib import Path

from singleview3d.utils.config import LoggingConfig
from singleview3d.utils.logger import PACKAGE_LOGGER_NAME, get_logger, setup_logging


def _close_package_handlers() -> None:
    pkg_logger = logging.getLogger(PACKAGE_LOGGER_NAME)
    for handler in list(pkg_logger.handlers):
        pkg_logger.removeHandler(handler)
        handler.close()


def test_logger_writes_to_file_and_console(tmp_path: Path, capsys) -> None:
    """Logger writes formatted messages to both stdout and the log file."""
    cfg = LoggingConfig(
        level="INFO",
        log_dir="logs",
        log_filename="test_run.log",
        console_output=True,
        file_output=True,
        max_bytes=10240,
        backup_count=1,
    )
    try:
        setup_logging(cfg, project_root=tmp_path)
        logger = get_logger("test_module")
        logger.info("Phase 1 logging check")
        logger.debug("Filtered debug message")

        captured = capsys.readouterr().out
        assert "Phase 1 logging check" in captured
        assert "Filtered debug message" not in captured

        log_file = tmp_path / "logs" / "test_run.log"
        assert log_file.is_file()
        file_content = log_file.read_text(encoding="utf-8")
        assert "Phase 1 logging check" in file_content
        assert "Filtered debug message" not in file_content
    finally:
        _close_package_handlers()


def test_setup_logging_avoids_duplicate_handlers(tmp_path: Path) -> None:
    """Calling setup_logging repeatedly replaces handlers instead of duplicating."""
    cfg = LoggingConfig(
        level="DEBUG",
        log_dir="logs",
        log_filename="dup_test.log",
        console_output=True,
        file_output=True,
        max_bytes=10240,
        backup_count=1,
    )
    try:
        pkg_logger = setup_logging(cfg, project_root=tmp_path)
        assert len(pkg_logger.handlers) == 2

        pkg_logger = setup_logging(cfg, project_root=tmp_path)
        assert len(pkg_logger.handlers) == 2
    finally:
        _close_package_handlers()
