"""Download and resume HistData's public monthly Generic ASCII tick archives."""

import argparse
import shutil
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from http.client import HTTPException
from pathlib import Path
from time import sleep
from urllib.error import URLError
from urllib.parse import urlencode, urljoin
from urllib.request import Request, urlopen
from uuid import uuid4
from zipfile import BadZipFile, ZipFile

import pandas as pd
import yaml

from src.data.dukascopy_fx import session_times
from src.data.histdata_fx import quote_windows

HOST = "https://www.histdata.com"
REQUIRED_FIELDS = {"tk", "date", "datemonth", "platform", "timeframe", "fxpair"}


class _DownloadForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.active = False
        self.fields = {}
        self.action = ""

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if tag == "form":
            self.active = fields.get("id") == "file_down"
            if self.active:
                self.action = fields.get("action", "")
        if self.active and tag == "input" and fields.get("name") in REQUIRED_FIELDS:
            self.fields[fields["name"]] = fields.get("value", "")

    def handle_endtag(self, tag):
        if tag == "form":
            self.active = False


def _archive_valid(path: Path, member: str) -> bool:
    try:
        with ZipFile(path) as archive:
            return archive.getinfo(member).file_size > 0
    except (FileNotFoundError, BadZipFile, KeyError):
        return False


def download_archive(pair: str, month: str, destination: Path) -> Path:
    year, month_number = month.split("-")
    member = f"DAT_ASCII_{pair}_T_{year}{month_number}.csv"
    path = destination / f"{pair}_{month}.zip"
    if _archive_valid(path, member):
        return path
    listing = (
        f"{HOST}/download-free-forex-historical-data/?/"
        f"ascii/tick-data-quotes/{pair.lower()}/{year}/{month_number}"
    )
    headers = {"User-Agent": "Mozilla/5.0"}
    partial = path.with_suffix(f".{uuid4().hex}.part")
    for attempt in range(3):
        try:
            with urlopen(Request(listing, headers=headers), timeout=30) as response:
                form = _DownloadForm()
                form.feed(response.read().decode("utf-8", errors="replace"))
            if (
                form.action != "/get.php"
                or set(form.fields) != REQUIRED_FIELDS
                or form.fields["fxpair"] != pair
                or form.fields["datemonth"] != year + month_number
            ):
                raise ValueError(f"Unrecognized HistData download form for {pair} {month}.")
            request = Request(
                urljoin(HOST, form.action),
                urlencode(form.fields).encode(),
                {**headers, "Referer": listing, "Origin": HOST},
            )
            with urlopen(request, timeout=45) as response, partial.open("wb") as handle:
                shutil.copyfileobj(response, handle)
            if not _archive_valid(partial, member):
                raise ValueError(f"HistData returned an invalid archive for {pair} {month}.")
            partial.replace(path)
            return path
        except (URLError, TimeoutError, HTTPException, ValueError):
            partial.unlink(missing_ok=True)
            if attempt == 2:
                raise
            sleep(2 ** (attempt + 1))
    raise RuntimeError("Download attempts exhausted.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/raw/histdata_fx"))
    parser.add_argument("--pairs", nargs="+")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    minutes, _ = quote_windows(
        session_times(config), pd.Timedelta(minutes=config["window_minutes"])
    )
    months = sorted({f"{stamp[:4]}-{stamp[4:6]}" for stamp in minutes})
    pairs = args.pairs or config["pairs"]
    if len(set(pairs)) != len(pairs) or set(pairs) - set(config["pairs"]) or not months:
        parser.error("Select configured pairs and a date range with quote windows.")
    args.output.mkdir(parents=True, exist_ok=True)
    tasks = [(pair, month) for month in months for pair in pairs]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        paths = pool.map(lambda task: download_archive(*task, args.output), tasks)
        for count, path in enumerate(paths, 1):
            print(f"{count}/{len(tasks)} {path.name}", flush=True)


if __name__ == "__main__":
    main()
