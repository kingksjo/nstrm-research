"""Fetch and verify immutable snapshots of EIA daily energy futures pages."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

RANKS = (1, 2, 3, 4)
BASE_URL = "https://www.eia.gov/dnav/"


def _fetch(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "nstrm-research/0.1"})
    with urlopen(request, timeout=45) as response:
        content = response.read()
    if b"Week Of" not in content or b"Download Data" not in content:
        raise ValueError(f"Unexpected EIA daily history page at {url}")
    return content


def download_snapshot(markets: dict, root: Path) -> Path:
    urls = {
        f"{symbol}_{rank}.html": BASE_URL + market["history_path"].format(rank=rank)
        for symbol, market in markets.items()
        for rank in RANKS
    }
    with ThreadPoolExecutor(max_workers=4) as pool:
        pages = dict(zip(urls, pool.map(_fetch, urls.values()), strict=True))
    files = {
        name: {"url": urls[name], "sha256": sha256(content).hexdigest()}
        for name, content in pages.items()
    }
    version = sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    target = root / version
    if target.exists():
        verify_snapshot(target, markets)
        return target

    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as temporary:
        staging = Path(temporary) / "snapshot"
        staging.mkdir()
        for name, content in pages.items():
            (staging / name).write_bytes(content)
        manifest = {
            "version": version,
            "downloaded_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "files": files,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        try:
            staging.rename(target)
        except OSError:
            if not target.is_dir():
                raise
            verify_snapshot(target, markets)
    return target


def verify_snapshot(snapshot: Path, markets: dict) -> str:
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    files = manifest["files"]
    expected = {
        f"{symbol}_{rank}.html": BASE_URL + market["history_path"].format(rank=rank)
        for symbol, market in markets.items()
        for rank in RANKS
    }
    if set(files) != set(expected):
        raise ValueError("Snapshot does not contain the expected EIA series")
    for name, url in expected.items():
        digest = sha256((snapshot / name).read_bytes()).hexdigest()
        if files[name] != {"url": url, "sha256": digest}:
            raise ValueError(f"Snapshot source or checksum mismatch for {name}")
    version = sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if version != manifest["version"]:
        raise ValueError("Snapshot version does not match its manifest")
    return version
