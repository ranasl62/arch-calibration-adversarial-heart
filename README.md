# ARCH

**A Reproducible Protocol for Evaluating Calibration and Adversarial Resilience in Clinically Constrained Heart-Disease Predictors**

Code for evaluating isotonic-calibrated heart-disease predictors under clinically constrained evasion and training-time poisoning, with a stack of defenses that preserve discrimination and calibration.

**Author:** Md Rana Hossain ([ORCID](https://orcid.org/0009-0005-5996-719X))  
**Repository:** https://github.com/ranasl62/arch-calibration-adversarial-heart  
**Archive:** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25484921.svg)](https://doi.org/10.5281/zenodo.25484921)

Research and education software only. It is **not** a clinical product and must not be used for patient care.

## Scope

- **Cohorts:** UCI Heart Disease (Cleveland, primary) and the CDC BRFSS 2015 heart-disease indicator table (external replication).
- **Models:** logistic regression, gradient-boosted trees, neural network and an averaging ensemble, each isotonic-calibrated on a held-out split.
- **Attacks:** black-box hill-climb evasion (20 restarts × 40 steps), with and without the clinical feasibility projector; label-flip and feature-trigger poisoning at 1%, 5% and 10%.
- **Defenses:**

| ID | Defense |
|----|---------|
| C0 | None (calibrated baselines) |
| C1 | Input plausibility validation |
| C2 | Adversarial training |
| C3 | Calibration-drift monitoring |
| C4 | Risk-controlled abstention |
| C5 | Combined stack |

- **Statistics:** Wilson intervals for attack success rate, exact McNemar for paired constrained/unconstrained outcomes, Kolmogorov–Smirnov drift tests with Holm adjustment.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e ".[dev]" --no-deps
PYTHONPATH=src python -m pytest -q
```

`requirements-lock.txt` pins the exact environment (Python 3.12) used for the published tables. Isotonic and tree models can change with library versions, so other versions may give slightly different counts.

## Data

Public datasets are downloaded into `data/raw/` and are not redistributed.

```bash
PYTHONPATH=src python scripts/download_data.py
PYTHONPATH=src python scripts/freeze_splits.py
```

Splits are stratified with seed 42 and written to `data/splits/` before any model is fitted.

## Experiments

```bash
PYTHONPATH=src python experiments/run_baselines.py
PYTHONPATH=src python experiments/run_multiseed_baselines.py
PYTHONPATH=src python experiments/run_evasion.py
PYTHONPATH=src python experiments/run_poisoning.py
PYTHONPATH=src python experiments/run_defenses.py
PYTHONPATH=src python experiments/run_brfss_replication.py
PYTHONPATH=src python experiments/run_reliability.py
PYTHONPATH=src python experiments/run_revision.py --cohort cleveland
PYTHONPATH=src python experiments/run_revision.py --cohort brfss
```

`run_revision.py` adds robustness checks: matched perturbation budgets, an abstention-aware attacker, mixed-batch drift, base-score guidance, a greedy feasible coordinate search (stronger query attack), white-box projected gradient descent on differentiable base scores (transfer for trees), adversarial training on coordinate-search examples, coordinate search under matched budgets, projector box sensitivity, a feasible-set sensitivity summary (both attacks, every feasible-set variant), a recalibrated ensemble, BRFSS thresholds and band widths, repeated poisoning draws, frozen `ca`/`thal`, trigger plausibility, ECE bin sensitivity and constraint-integrity tables. Use `--only` to run a subset.

`scripts/run_full_pipeline.py` runs the Cleveland sequence end to end. Outputs are written to `results/tables/` and `results/raw/`.

## Layout

```
src/arch/        library: data, models, calibration, constraints, attacks, defenses, evaluation
experiments/     experiment runners
scripts/         data download, split freezing, pipeline runner
configs/         model, constraint, defense and experiment settings
tests/           unit and smoke tests
```

## Citation

See `CITATION.cff`. Please also cite the source datasets.

## License

MIT. See `LICENSE`.
