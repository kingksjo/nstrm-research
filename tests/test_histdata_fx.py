import json
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest
import yaml

from src.data.histdata_fx import run


def test_month_end_pilot_aligns_vendor_clock_and_keeps_missing_signal(tmp_path):
    config = yaml.safe_load(Path("config/dukascopy_fx_pilot.yaml").read_text(encoding="utf-8"))
    config.update(start="2024-10-30", end="2024-10-31", pairs={"EURUSD": {"pip_size": 0.0001}})
    with ZipFile(tmp_path / "EURUSD_2024-10.zip", "w") as archive:
        archive.writestr(
            "DAT_ASCII_EURUSD_T_202410.csv",
            "20241030 155959803,1.086125,1.086134,0\n"
            "20241030 160001000,1.087100,1.087200,0\n"
            "20241031 030002004,1.086000,1.086200,0\n"
            "20241031 155959999,1.086300,1.086100,0\n",
        )
    output = tmp_path / "output"
    report = tmp_path / "report.md"
    with pytest.raises(ValueError, match=r"Missing monthly HistData.*EURUSD_2024-11"):
        run(config, tmp_path, output, report)
    with ZipFile(tmp_path / "EURUSD_2024-11.zip", "w") as archive:
        archive.writestr(
            "DAT_ASCII_EURUSD_T_202411.csv", "20241101 030000512,1.086100,1.086200,0\n"
        )

    destination, usable = run(config, tmp_path, output, report)
    daily = pd.read_parquet(destination / "EURUSD.parquet")
    assert usable
    assert daily["eligible_fill"].tolist() == [True, False]
    assert daily.at[0, "signal_bid"] == 1.086125
    assert daily.at[0, "signal_quote_utc"] == datetime(2024, 10, 30, 20, 59, 59, 803000, tzinfo=UTC)
    assert daily.at[1, "london_quote_utc"] == datetime(2024, 11, 1, 8, 0, 0, 512000, tzinfo=UTC)
    assert "Invalid or crossed quotes in sampled minutes: 1." in report.read_text(encoding="utf-8")
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["sha256"]) == {"EURUSD_2024-10.zip", "EURUSD_2024-11.zip"}
