from pathlib import Path

import numpy as np

from arch.constraints.projector import project_features
from arch.data.uci import FEATURE_NAMES, load_uci_cleveland

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "uci_heart"


def test_uci_cleveland_loads():
    if not (RAW / "processed.cleveland.data").exists():
        return
    df = load_uci_cleveland(RAW)
    assert len(df) >= 290
    assert set(df["target"].unique()) <= {0, 1}
    assert not df[FEATURE_NAMES].isna().any().any()


def test_projector_immutable_and_max_hr():
    ref = np.array([63, 1, 1, 145, 233, 1, 2, 150, 0, 2.3, 3, 0, 6], dtype=float)
    adv = ref.copy()
    adv[0] = 20  # try to change age
    adv[7] = 250  # impossible HR
    out = project_features(adv, ref, constrained=True)
    assert out[0] == ref[0]
    assert out[7] <= 220 - out[0]


def test_projector_snaps_thal_and_ca_codebooks():
    ref = np.array([63, 1, 1, 145, 233, 1, 2, 150, 0, 2.3, 3, 0, 6], dtype=float)
    adv = ref.copy()
    adv[12] = 0.2  # illegal thal
    adv[11] = 4.8  # illegal ca
    out = project_features(adv, ref, constrained=True)
    assert out[12] in {3.0, 6.0, 7.0}
    assert out[11] in {0.0, 1.0, 2.0, 3.0}


def test_projector_relative_chol_binds():
    ref = np.array([63, 1, 1, 145, 233, 1, 2, 150, 0, 2.3, 3, 0, 6], dtype=float)
    adv = ref.copy()
    adv[4] = 500  # large cholesterol jump
    out = project_features(adv, ref, constrained=True)
    assert abs(out[4] - ref[4]) <= 30.0 + 1e-9
