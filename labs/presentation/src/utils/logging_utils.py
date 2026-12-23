"""Centralized ASCII-clean text and structured JSON logging utilities."""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
from typing import Optional, Union


class StructuredJsonFormatter(logging.Formatter):
    """Format log records as single-line JSON with optional correlation metadata."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for attr in ("requestId", "entryPoint", "event"):
            val = getattr(record, attr, None)
            if val is not None:
                payload[attr] = val
        return json.dumps(payload, ensure_ascii=False)


def get_logger(
    name: str = "project",
    log_file: Optional[Union[str, Path]] = None,
    level: int = logging.INFO,
    json_format: bool = False,
) -> logging.Logger:
    """Configure and return a clean ASCII/UTF-8 logger without duplicate handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(level)

    if logger.handlers:
        return logger

    formatter: logging.Formatter
    if json_format:
        formatter = StructuredJsonFormatter()
    else:
        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(level)
    logger.addHandler(console_handler)

    if log_file is not None:
        file_path = Path(log_file)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(file_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.setLevel(level)
        logger.addHandler(file_handler)

    return logger
