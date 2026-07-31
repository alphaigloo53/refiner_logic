"""Wire-schema mapping — freedom-analytics payloads -> WpState.

The product UI (apps/web in-game console) sends the fields of
``fourthDownInputSchema`` / ``thirdDownRangeInputSchema``
(packages/shared/src/models.ts). This module owns EVERY convention
difference between that wire format and the model's training conventions.
Get one of these wrong and the model silently points backwards, so each is
spelled out and pinned by tests/test_wire.py:

  wire                                   -> model
  ------------------------------------------------------------------
  quarter 1|2|3|4|"OT"                   -> is_overtime, clock reconstruction
  clockSecondsRemaining (0-900, quarter) -> seconds_remaining_game/half
  scoreDiff (offense - defense; the UI   -> score_diff_offense (unchanged —
    flips its them-us input before send)    callModel already flipped it)
  spread (Vegas: NEGATIVE = offense      -> offense_spread (POSITIVE =
    favored; stub treated <=-10 as         offense favored) — SIGN FLIP
    heavily favored)
  venue "home"|"away"|"neutral"|absent   -> offense_is_home True|False|None
  receivesSecondHalf bool|absent         -> receive_2h_ko 1.0|0.0|None
  goal_to_go (not on the wire)           -> derived: yardline100 + distance >= 100
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from .features import WpState

QUARTER_SECONDS = 900.0


def seconds_remaining(quarter: int | str, clock_seconds_remaining: float) -> tuple[float, float, bool]:
    """(seconds_remaining_game, seconds_remaining_half, is_overtime)."""
    if quarter == "OT":
        # College OT is untimed: regulation clock expired (training convention).
        return 0.0, 0.0, True
    q = int(quarter)
    clock = max(0.0, min(QUARTER_SECONDS, float(clock_seconds_remaining)))
    game = (4 - q) * QUARTER_SECONDS + clock
    half = clock + (QUARTER_SECONDS if q in (1, 3) else 0.0)
    return game, half, False


def state_from_wire(p: Mapping[str, Any], *, down: Optional[int] = None,
                    distance: Optional[float] = None) -> WpState:
    """Build a WpState from a fourth-down / third-down-range style payload.

    `down` / `distance` override the payload (the range endpoint sweeps
    distances against a fixed payload)."""
    d = int(down if down is not None else p["down"])
    dist = float(distance if distance is not None else p["distance"])
    yl = int(p["yardline100"])
    game, half, ot = seconds_remaining(p["quarter"], p.get("clockSecondsRemaining", 0))
    venue = p.get("venue")
    spread = p.get("spread")
    r2h = p.get("receivesSecondHalf")
    return WpState(
        down=d,
        distance=dist,
        yardline_100=yl,
        goal_to_go=(yl + dist >= 100),
        score_diff_offense=float(p["scoreDiff"]),
        seconds_remaining_game=game,
        seconds_remaining_half=half,
        offense_is_home=(True if venue == "home" else False if venue == "away" else None),
        offense_timeouts=float(p.get("offenseTimeouts", 3)),
        defense_timeouts=float(p.get("defenseTimeouts", 3)),
        receive_2h_ko=(None if r2h is None else 1.0 if r2h else 0.0),
        is_overtime=ot,
        offense_spread=(None if spread is None else -float(spread)),  # Vegas -> positive-favored
    )
