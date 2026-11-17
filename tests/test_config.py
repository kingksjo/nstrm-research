"""Tests for YAML config loading, validation, and hashing."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.config import ConfigError, hash_config, load_config


def _base_cfg() -> dict:
    return {
        "experiment": {"name": "test_exp", "seed": 7, "trial_log_path": "experiments/log.csv"},
        "dates": {"start": "2015-01-01", "end": "2022-12-31", "locked_test_start": "2023-01-01"},
        "universe": {"markets": ["CL", "GC"]},
        "costs": {"one_way_bps": 2.0, "multiplier": 1.0},
        "windows": {"vol_span": 60, "fast_ma": 16, "slow_ma": 64, "target_vol": 0.1},
    }


def test_load_config_valid(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(_base_cfg()), encoding="utf-8")

    loaded = load_config(cfg_path)
    assert loaded["experiment"]["name"] == "test_exp"
    assert loaded["universe"]["markets"] == ["CL", "GC"]


def test_load_config_blocks_locked_period_by_default(tmp_path: Path) -> None:
    cfg = _base_cfg()
    cfg["dates"]["end"] = "2023-06-01"
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    with pytest.raises(ConfigError, match="locked test period"):
        load_config(cfg_path)

    allowed = load_config(cfg_path, allow_locked_test=True)
    assert allowed["dates"]["end"] == "2023-06-01"


def test_load_config_rejects_missing_section(tmp_path: Path) -> None:
    cfg = _base_cfg()
    del cfg["costs"]
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    with pytest.raises(ConfigError, match="costs"):
        load_config(cfg_path)


def test_hash_config_is_order_independent() -> None:
    cfg_a = {"a": 1, "b": {"x": 10, "y": 20}}
    cfg_b = {"b": {"y": 20, "x": 10}, "a": 1}
    assert hash_config(cfg_a) == hash_config(cfg_b)
