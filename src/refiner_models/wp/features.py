"""Canonical WP feature derivation — SERVING-SIDE single source of truth.

This mirrors, exactly, the training-side derivation in
refiner-analytics-data ``src/compound/wp_features.py`` (build_training_frame).
Any change here MUST be mirrored there (and vice versa) and proven by the
golden vectors in tests/golden/wp_feature_vectors.json — training/serving
skew is silent and wrong, so the goldens are the contract.

Conventions (fixed at training time, 2026-07-19):
* score_diff_offense — offense minus defense (positive = offense leading).
* offense_spread — POSITIVE = offense favored by that many points.
  (The product UI's spread field is Vegas convention, negative = favored:
  wire.py owns that sign flip. Training source was Massey spread_home,
  negative = home favored.)
* elapsed_share — regulation fraction elapsed, [0,1]; overtime = 1.0.
* diff_time_ratio — score_diff_offense / exp(-4 * elapsed_share).
* spread_time — offense_spread * exp(-4 * elapsed_share).
* receive_2h_ko — 1.0 when the offense's team receives the 2nd-half kickoff,
  0.0 when it received the opener, None/NaN when unknown (LightGBM handles
  missing natively; never impute here).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

REGULATION_SECONDS = 3600.0
SPREAD_DECAY = -4.0

# Feature ORDER is part of the model contract (matches training + MANIFEST).
STATE_FEATURES = [
    "down", "distance", "yardline_100", "goal_to_go",
    "score_diff_offense", "seconds_remaining_game", "seconds_remaining_half",
    "offense_is_home", "offense_timeouts", "defense_timeouts",
    "receive_2h_ko", "elapsed_share", "diff_time_ratio", "is_overtime",
]
MASSEY_FEATURES = STATE_FEATURES + ["offense_spread", "spread_time"]


@dataclass
class WpState:
    """One game-state snapshot, offense perspective, training conventions."""
    down: int
    distance: float
    yardline_100: int
    goal_to_go: bool
    score_diff_offense: float
    seconds_remaining_game: float
    seconds_remaining_half: float
    offense_is_home: Optional[bool]       # None = unknown/neutral
    offense_timeouts: float
    defense_timeouts: float
    receive_2h_ko: Optional[float] = None  # 1.0 / 0.0 / None
    is_overtime: bool = False
    offense_spread: Optional[float] = None  # positive = offense favored


def derive(state: WpState) -> dict[str, Optional[float]]:
    """WpState -> full named feature dict (both variants' features)."""
    if state.is_overtime:
        elapsed = 1.0
    else:
        elapsed = (REGULATION_SECONDS - float(state.seconds_remaining_game)) / REGULATION_SECONDS
        elapsed = min(1.0, max(0.0, elapsed))
    decay = math.exp(SPREAD_DECAY * elapsed)
    spread = state.offense_spread
    return {
        "down": float(state.down),
        "distance": float(state.distance),
        "yardline_100": float(state.yardline_100),
        "goal_to_go": 1.0 if state.goal_to_go else 0.0,
        "score_diff_offense": float(state.score_diff_offense),
        "seconds_remaining_game": float(state.seconds_remaining_game),
        "seconds_remaining_half": float(state.seconds_remaining_half),
        "offense_is_home": (None if state.offense_is_home is None
                            else (1.0 if state.offense_is_home else 0.0)),
        "offense_timeouts": float(state.offense_timeouts),
        "defense_timeouts": float(state.defense_timeouts),
        "receive_2h_ko": state.receive_2h_ko,
        "elapsed_share": elapsed,
        "diff_time_ratio": float(state.score_diff_offense) / decay,
        "is_overtime": 1.0 if state.is_overtime else 0.0,
        "offense_spread": None if spread is None else float(spread),
        "spread_time": None if spread is None else float(spread) * decay,
    }


def vector(state: WpState, features: list[str]) -> list[Optional[float]]:
    """Feature dict -> ordered vector for the requested variant."""
    d = derive(state)
    return [d[f] for f in features]
