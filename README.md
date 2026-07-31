# refiner_log — Refiner Analytics model & logic layer

The model and decision-logic layer between the data pipeline
(`refiner-analytics-data`, training data) and the product
(`freedom-analytics`, UI + serving). Models are trained against the data
repo's parquets, packaged here as versioned artifacts with their serving
logic, and consumed by the product's `apps/ml` service.

## What lives here

- `src/refiner_models/wp/` — win probability v0 (LightGBM, two variants):
  - `features.py` — canonical feature derivation, mirrored 1:1 with the
    training pipeline; parity pinned by golden vectors (the contract).
  - `model.py` — artifact loading + batch prediction (`wp` state-only /
    `wp_massey` prior-adjusted, auto-selected per row).
  - `wire.py` — the product wire schema → model state mapping. Owns every
    sign/clock convention (Vegas spread flip, quarter-clock → game/half
    seconds, venue → offense_is_home, receivesSecondHalf → receive_2h_ko).
  - `decision.py` — 4th-down decision layer: E[WP] over the five outcome
    branches (go-success/go-fail/fg-make/fg-miss/punt) with coach-overridable
    rates for P(outcome), context-aware indifference rule for saturated
    states (`toss_up`).
- `artifacts/wp/v0/` — trained boosters + `MANIFEST.json` (data provenance,
  features, params, LOSO metrics).
- `tests/` — golden feature parity, wire-convention pins, decision sanity
  against the real artifacts.
- `docs/WIRING.md` — the full UI integration plan (freedom-analytics), and
  the kickoff brief for the integration session.

## Quick start

```bash
python -m pip install -e .[dev]
python -m pytest tests/ -q          # 14 tests, ~2s
```

```python
from refiner_models.wp import WpModel, state_from_wire, decide_fourth_down

model = WpModel()                    # loads artifacts/wp/v0
state = state_from_wire(payload)     # payload = fourthDownInput JSON
wp = model.predict(state)
d = decide_fourth_down(model, state, go_rate=0.55, fg_make_rate=0.35)
d.recommendation, d.margin, d.toss_up, d.branches
```

## Model v0 at a glance

Trained on 782,421 scrimmage snapshots, 5,721 games, 8 D-III seasons
(2017-19, 2021-25) from `refiner-analytics-data`. Leave-one-season-out
out-of-fold: log loss 0.3387 (state) / 0.3350 (+Massey prior), Brier
0.110/0.109, AUC 0.927/0.929; weighted mean calibration gap 0.6-0.8%, max
bin gap ~2.5% (inside the ±3ppt product target). Baselines: coin 0.693,
Massey prior alone 0.394. Full details: `artifacts/wp/v0/MANIFEST.json` and
the training scripts in the data repo (`scripts/build_wp_training.py`,
`scripts/train_wp.py`).

## Retraining / new versions

Artifacts are versioned by folder (`artifacts/wp/v1`, ...). To cut a new
version: rebuild the training parquet and rerun the trainer in
`refiner-analytics-data`, save boosters + manifest to a NEW version folder
here, regenerate the golden vectors if (and only if) the feature derivation
changed, and update `WpModel`'s default. Never edit a shipped version folder
in place.
