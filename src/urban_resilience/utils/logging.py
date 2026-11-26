"""Standard logging configuration utilities."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


def configure_logging(level: str = "INFO", log_file: Path | None = None) -> logging.Logger:
    """Configure root logging for pipeline scripts and package modules.

    Parameters
    ----------
    level:
        Standard Python logging level name (case-insensitive).
    log_file:
        Optional path to a log file. Parent directories are created if needed.

    Returns
    -------
    logging.Logger
        The configured package logger ``urban_resilience``.

    Raises
    ------
    ValueError
        If ``level`` is not a recognized logging level name.
    """
    normalized_level = level.strip().upper()
    if normalized_level not in VALID_LOG_LEVELS:
        valid_options = ", ".join(sorted(VALID_LOG_LEVELS))
        raise ValueError(f"Invalid logging level '{level}'. Expected one of: {valid_options}.")

    numeric_level = getattr(logging, normalized_level)
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)
    root_logger.handlers.clear()
    for handler in handlers:
        handler.setLevel(numeric_level)
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)

    return logging.getLogger("urban_resilience")
