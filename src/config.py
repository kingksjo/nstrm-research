"""YAML configuration loading, validation, and deterministic hashing."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

REQUIRED_SECTIONS = ("experiment", "dates", "universe", "costs", "windows")


class ConfigError(ValueError):
    """Raised when a configuration file is missing, malformed, or violates policy."""


def _parse_iso_date(value: Any, field_name: str) -> dt.date:
    if isinstance(value, dt.date) and not isinstance(value, dt.datetime):
        return value
    if isinstance(value, str):
        try:
            return dt.date.fromisoformat(value)
        except ValueError as exc:
            raise ConfigError(f"Invalid ISO date for '{field_name}': {value!r}") from exc
    raise ConfigError(f"Expected ISO date string for '{field_name}', got {type(value).__name__}")


def _validate_config(cfg: dict[str, Any], allow_locked_test: bool) -> None:
    missing = [section for section in REQUIRED_SECTIONS if section not in cfg]
    if missing:
        raise ConfigError(f"Missing required config sections: {', '.join(missing)}")

    dates = cfg["dates"]
    start = _parse_iso_date(dates.get("start"), "dates.start")
    end = _parse_iso_date(dates.get("end"), "dates.end")
    if start >= end:
        raise ConfigError(f"dates.start ({start}) must be strictly before dates.end ({end})")

    locked_raw = dates.get("locked_test_start")
    if locked_raw is not None:
        locked_start = _parse_iso_date(locked_raw, "dates.locked_test_start")
        if not allow_locked_test and end >= locked_start:
            raise ConfigError(
                f"dates.end ({end}) overlaps locked test period starting {locked_start}. "
                "Pass allow_locked_test=True only for final locked-period evaluation."
            )

    markets = cfg["universe"].get("markets")
    if not isinstance(markets, list) or not markets:
        raise ConfigError("universe.markets must be a non-empty list")


def load_config(path: str | Path, *, allow_locked_test: bool = False) -> dict[str, Any]:
    """Load and validate a YAML experiment config from disk."""
    config_path = Path(path)
    if not config_path.is_file():
        raise ConfigError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)

    if not isinstance(loaded, dict):
        raise ConfigError(f"Config root must be a mapping, got {type(loaded).__name__}")

    _validate_config(loaded, allow_locked_test=allow_locked_test)
    return loaded


def hash_config(cfg: dict[str, Any]) -> str:
    """Return a short deterministic SHA-256 hex digest of a config mapping."""
    canonical = json.dumps(cfg, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
