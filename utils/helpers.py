"""
utils/helpers.py
=================
Cross-cutting helper functions used by every layer of the pipeline:
logging setup, deterministic ID generation, JSON I/O, timing decorator.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Callable, TypeVar

T = TypeVar("T")


def setup_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Create (or fetch) a module-level logger with a consistent format.

    Args:
        name: Usually ``__name__`` of the calling module.
        level: One of DEBUG/INFO/WARNING/ERROR.

    Returns:
        A configured ``logging.Logger`` instance.
    """
    logger = logging.getLogger(name)
    if not logger.handlers:  # avoid duplicate handlers on re-import
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(getattr(logging, level.upper(), logging.INFO))
        logger.propagate = False
    return logger


def timed(func: Callable[..., T]) -> Callable[..., T]:
    """Decorator that logs the execution time of the wrapped function."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> T:
        logger = setup_logger(func.__module__)
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info("%s finished in %.2fs", func.__qualname__, elapsed)
        return result

    return wrapper


def new_id(prefix: str = "") -> str:
    """Generate a short, collision-resistant unique identifier."""
    raw = uuid.uuid4().hex[:12]
    return f"{prefix}{raw}" if prefix else raw


def content_hash(text: str) -> str:
    """Stable SHA-256 hash of a string, used for de-duplication."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save_json(data: Any, path: str | Path, indent: int = 2) -> None:
    """Persist a JSON-serializable object to disk, creating parents as needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False, default=str)


def load_json(path: str | Path) -> Any:
    """Load a JSON file from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_filename(name: str) -> str:
    """Strip characters that are unsafe for filesystem paths."""
    keep = "-_.() " + "".join(chr(c) for c in range(48, 58)) + \
        "".join(chr(c) for c in range(65, 91)) + "".join(chr(c) for c in range(97, 123))
    cleaned = "".join(c if c in keep else "_" for c in name)
    return cleaned.strip() or "file"
