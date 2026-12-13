"""
Centralized Structured Logging for ATFlower (Colab & Local PC friendly).

Default level is `INFO` (clean progress logs, zero debug spam).
Switch to `DEBUG` via:
  - Colab Form dropdown: `LOG_LEVEL = "DEBUG"`
  - CLI flag:            `atflower --log-level DEBUG ...`
  - Environment var:     `ATFLOWER_LOG_LEVEL=DEBUG`
  - Config YAML:         `logging.level: "DEBUG"` in `configs/pipeline.yaml`
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
DATE_FORMAT = "%H:%M:%S"

_VALID_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


def resolve_log_level(level: str | None = None) -> int:
    raw = (level or os.environ.get("ATFLOWER_LOG_LEVEL") or "INFO").strip().upper()
    if raw not in _VALID_LEVELS:
        raw = "INFO"
    return getattr(logging, raw)


def setup_logging(
    level: str | None = None,
    log_file: str | Path | None = None,
    quiet_third_party: bool = True,
) -> logging.Logger:
    """Configure the `atflower` root logger cleanly without duplicating handlers in Colab."""
    numeric_level = resolve_log_level(level)
    root_logger = logging.getLogger("atflower")
    # Allow DEBUG records through to file_handler when log_file is enabled,
    # while stream_handler strictly enforces the user's chosen console verbosity.
    root_logger.setLevel(logging.DEBUG if log_file is not None else numeric_level)
    root_logger.propagate = False

    # Clear prior handlers (important when re-running cells in Google Colab!)
    for h in list(root_logger.handlers):
        root_logger.removeHandler(h)

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(numeric_level)
    stream_handler.setFormatter(formatter)
    root_logger.addHandler(stream_handler)

    if log_file is not None:
        lp = Path(log_file)
        lp.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(lp, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)  # Always capture full DEBUG detail in file
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    if quiet_third_party:
        for noisy in ("PIL", "matplotlib", "urllib3", "httpx", "httpcore", "googleapiclient.discovery_cache"):
            logging.getLogger(noisy).setLevel(logging.WARNING)

    root_logger.debug(
        "ATFlower logging initialized (level=%s, log_file=%s)",
        logging.getLevelName(numeric_level),
        str(log_file) if log_file else "None",
    )
    return root_logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the `atflower` namespace."""
    if not name.startswith("atflower"):
        name = f"atflower.{name}"
    return logging.getLogger(name)
