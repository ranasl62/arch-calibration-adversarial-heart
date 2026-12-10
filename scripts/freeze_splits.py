#!/usr/bin/env python3
"""Ingest UCI (+ optional BRFSS indicators) and freeze stratified splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arch.data.brfss import load_brfss_indicators  # noqa: E402
from arch.data.splits import freeze_stratified_splits  # noqa: E402
from arch.data.uci import (  # noqa: E402
    FEATURE_NAMES,
    MULTISITE_FEATURES,
    load_uci_cleveland,
    load_uci_multisite_core,
)


def _freeze_frame(df, splits_dir, processed, name, features, seed):
    path = processed / f"{name}_clean.csv"
    # Persist only needed columns for modeling + site/target metadata
    cols = [c for c in features + ["target", "site", "num"] if c in df.columns]
    df[cols].to_csv(path, index=False)
    meta = freeze_stratified_splits(
        df.reset_index(drop=True),
        splits_dir,
        seed=seed,
        dataset_name=name,
    )
    meta["features"] = features
    meta["n_raw"] = df.attrs.get("n_raw")
    meta["n_after_clean"] = df.attrs.get("n_after_clean")
    if "site" in df.columns:
        meta["sites"] = {
            str(k): int(v) for k, v in df["site"].value_counts().sort_index().items()
        }
    return meta


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-brfss", action="store_true")
    args = parser.parse_args()

    processed = ROOT / "data" / "processed"
    splits_dir = ROOT / "data" / "splits"
    manifests = ROOT / "data" / "manifests"
    raw_uci = ROOT / "data" / "raw" / "uci_heart"
    processed.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    cleveland = load_uci_cleveland(raw_uci)
    multisite = load_uci_multisite_core(raw_uci)

    report = {
        "uci_heart": _freeze_frame(
            cleveland, splits_dir, processed, "uci_heart", FEATURE_NAMES, args.seed
        ),
        "uci_multisite_core": _freeze_frame(
            multisite,
            splits_dir,
            processed,
            "uci_multisite_core",
            MULTISITE_FEATURES,
            args.seed,
        ),
    }

    brfss_csv = (
        ROOT / "data" / "raw" / "brfss" / "heart_disease_health_indicators_BRFSS2015.csv"
    )
    if not args.skip_brfss and brfss_csv.exists():
        brfss = load_brfss_indicators(brfss_csv)
        features = brfss.attrs["feature_cols"]
        report["brfss_indicators"] = _freeze_frame(
            brfss, splits_dir, processed, "brfss_indicators", features, args.seed
        )
    else:
        report["brfss_indicators"] = {
            "status": "skipped",
            "reason": "CSV missing" if not brfss_csv.exists() else "skip flag",
        }

    out = manifests / "split_freeze_report.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
