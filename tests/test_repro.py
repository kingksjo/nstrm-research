"""Tests for reproducibility helpers."""

from __future__ import annotations

import random

import numpy as np
import pandas as pd

from src.repro import hash_dataframe, set_global_seed


def test_set_global_seed_reproduces_draws() -> None:
    set_global_seed(123)
    py_a = [random.random() for _ in range(5)]
    np_a = np.random.normal(size=5)

    set_global_seed(123)
    py_b = [random.random() for _ in range(5)]
    np_b = np.random.normal(size=5)

    assert py_a == py_b
    assert np.array_equal(np_a, np_b)


def test_hash_dataframe_detects_changes() -> None:
    dates = pd.bdate_range("2020-01-01", periods=3)
    df1 = pd.DataFrame({"A": [0.01, -0.02, 0.03]}, index=dates)
    df2 = pd.DataFrame({"A": [0.01, -0.02, 0.04]}, index=dates)

    assert hash_dataframe(df1) == hash_dataframe(df1.copy())
    assert hash_dataframe(df1) != hash_dataframe(df2)
