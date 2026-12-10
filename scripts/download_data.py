#!/usr/bin/env python3
"""Download public ARCH datasets into data/raw/ (gitignored)."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "manifests" / "download_manifest.json"

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"
BRFSS_ASC_URL = "https://www.cdc.gov/brfss/annual_data/2015/files/LLCP2015ASC.zip"
# Derived indicator table commonly used in ML papers; primary source is CDC BRFSS 2015.
# Prefer CDC ASC when building features from scratch; this CSV is a convenience external set.
BRFSS_INDICATORS_CANDIDATES = [
    "https://raw.githubusercontent.com/doguilmak/Heart-Diseaseor-Attack-Classification/main/heart_disease_health_indicators_BRFSS2015.csv",
    "https://media.githubusercontent.com/media/doguilmak/Heart-Diseaseor-Attack-Classification/main/heart_disease_health_indicators_BRFSS2015.csv",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"skip existing {dest}")
        return
    print(f"download {url} -> {dest}")
    req = Request(url, headers={"User-Agent": "arch-research-download/0.1"})
    with urlopen(req, timeout=600) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)


def download_uci(force: bool = False) -> dict:
    out_dir = RAW / "uci_heart"
    zip_path = out_dir / "heart+disease.zip"
    if force and zip_path.exists():
        zip_path.unlink()
    _download(UCI_ZIP_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(out_dir)
    return {
        "name": "uci_heart_disease",
        "url": UCI_ZIP_URL,
        "license": "CC BY 4.0",
        "doi": "10.24432/C52P4X",
        "path": str(zip_path.relative_to(ROOT)),
        "sha256": _sha256(zip_path),
        "citation": (
            "Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). "
            "Heart Disease [Dataset]. UCI Machine Learning Repository. "
            "https://doi.org/10.24432/C52P4X"
        ),
    }


def download_brfss_asc(force: bool = False) -> dict:
    out_dir = RAW / "brfss"
    zip_path = out_dir / "LLCP2015ASC.zip"
    if force and zip_path.exists():
        zip_path.unlink()
    _download(BRFSS_ASC_URL, zip_path)
    return {
        "name": "cdc_brfss_2015_ascii",
        "url": BRFSS_ASC_URL,
        "license": "CDC public data (see CDC BRFSS terms)",
        "path": str(zip_path.relative_to(ROOT)),
        "sha256": _sha256(zip_path),
        "notes": "Official 2015 BRFSS ASCII; codebook on CDC annual_2015 page.",
    }


def download_brfss_indicators(force: bool = False) -> dict | None:
    out_dir = RAW / "brfss"
    dest = out_dir / "heart_disease_health_indicators_BRFSS2015.csv"
    if force and dest.exists():
        dest.unlink()
    last_err: Exception | None = None
    for url in BRFSS_INDICATORS_CANDIDATES:
        try:
            _download(url, dest)
            if dest.stat().st_size < 1_000_000:
                dest.unlink(missing_ok=True)
                raise RuntimeError(f"file too small from {url}")
            return {
                "name": "brfss_2015_heart_indicators_derived",
                "url": url,
                "license": "Derived from CDC BRFSS 2015; do not re-host in public repo",
                "path": str(dest.relative_to(ROOT)),
                "sha256": _sha256(dest),
                "notes": (
                    "Convenience ML table derived from BRFSS 2015. Primary authority: CDC. "
                    "Gitignored; link + hash only in manifests."
                ),
            }
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"failed {url}: {exc}")
    print(f"BRFSS indicators CSV unavailable: {last_err}")
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-brfss-asc", action="store_true")
    parser.add_argument("--skip-brfss-indicators", action="store_true")
    args = parser.parse_args()

    entries = [download_uci(force=args.force)]
    if not args.skip_brfss_asc:
        entries.append(download_brfss_asc(force=args.force))
    if not args.skip_brfss_indicators:
        ind = download_brfss_indicators(force=args.force)
        if ind:
            entries.append(ind)

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({"datasets": entries}, indent=2) + "\n")
    print(f"wrote {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
