"""4th-down decision layer v0 — E[WP] over outcome branches.

The nfl4th pattern, matching the outcome architecture the product UI already
renders (go-success / go-fail / fg-make / fg-miss / punt):

  decision = argmax over {GO, FG, PUNT} of  sum_outcomes P(outcome) * WP(resulting state)

P(outcome) comes from the COACH-OVERRIDABLE rate tables (exactly the
goRateOverrides / fgRateOverrides already on the wire — this is how coach
tables keep steering the call). WP(resulting state) comes from the trained
model, evaluated in ONE batch. When possession flips, the offense's WP is
1 - WP(new offense).

v0 simplifications (documented, revisit in wiring): fixed play duration
(6s), TD worth +7 (XP folded in), post-score/touchback restart at own 25,
FG miss spot = snap +7, punt net fixed 35 unless provided, timeouts carried
unchanged. These affect branch STATES, not the model itself.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

from .features import WpState
from .model import WpModel

PLAY_SECONDS = 6.0
RESTART_YL = 25          # own 25 after score/touchback
PUNT_NET_DEFAULT = 35.0


def _tick(s: WpState, secs: float = PLAY_SECONDS) -> dict:
    game = max(0.0, s.seconds_remaining_game - secs)
    half = max(0.0, s.seconds_remaining_half - secs)
    return {"seconds_remaining_game": game, "seconds_remaining_half": half}


def _flip(s: WpState, new_yl: int, score_delta_for_old_offense: float = 0.0) -> WpState:
    """Possession changes: build the NEW offense's state."""
    return replace(
        s,
        down=1, distance=10.0,
        yardline_100=max(1, min(99, new_yl)),
        goal_to_go=False,
        score_diff_offense=-(s.score_diff_offense + score_delta_for_old_offense),
        offense_is_home=None if s.offense_is_home is None else not s.offense_is_home,
        offense_timeouts=s.defense_timeouts,
        defense_timeouts=s.offense_timeouts,
        receive_2h_ko=None if s.receive_2h_ko is None else 1.0 - s.receive_2h_ko,
        offense_spread=None if s.offense_spread is None else -s.offense_spread,
        **_tick(s),
    )


def _keep(s: WpState, new_yl: int, score_delta: float = 0.0) -> WpState:
    return replace(
        s,
        down=1, distance=min(10.0, 100 - min(99, new_yl)),
        yardline_100=max(1, min(99, new_yl)),
        goal_to_go=(100 - new_yl) <= 10,
        score_diff_offense=s.score_diff_offense + score_delta,
        **_tick(s),
    )


@dataclass
class Branch:
    kind: str      # go-success | go-fail | fg-make | fg-miss | punt
    prob: float
    wp: float      # offense's WP after this outcome


@dataclass
class Decision:
    go_wp: float
    fg_wp: float
    punt_wp: float
    recommendation: str          # go | fg | punt
    margin: float                # best minus second-best
    toss_up: bool                # options within INDIFFERENCE_EPS — margin is noise
    branches: list[Branch]


# Indifference band — RELATIVE to how much win probability is still in play.
# In saturated states (WP ~0.99 or ~0.01 everywhere) the argmax is model
# noise, not signal — the degenerate end-game class from the research. But an
# absolute epsilon would also swallow desperation states, where all options
# are ~0.02 and a 0.008 gap is a big RELATIVE edge. So: toss-up when the
# margin is under 10% of min(best, 1-best) (the distance from certainty),
# with a tiny absolute floor. Within the band we prefer the CONVENTIONAL call
# and mark the decision toss_up for the UI. The convention is context-aware:
# trailing -> keep the ball (go > fg > punt; punting down two scores late is
# surrender even when WP is saturated-low); leading or tied -> low risk
# (punt > fg > go).
INDIFFERENCE_REL = 0.10
INDIFFERENCE_FLOOR = 0.0005


def _indifference_eps(best_wp: float) -> float:
    return max(INDIFFERENCE_FLOOR, INDIFFERENCE_REL * min(best_wp, 1.0 - best_wp))


def _conventional_order(score_diff_offense: float) -> tuple[str, str, str]:
    return (("go", "fg", "punt") if score_diff_offense < 0
            else ("punt", "fg", "go"))


def decide_fourth_down(model: WpModel, s: WpState, *, go_rate: float,
                       fg_make_rate: float, punt_net: float = PUNT_NET_DEFAULT,
                       fg_attemptable: Optional[bool] = None) -> Decision:
    kick_distance = (100 - s.yardline_100) + 17
    if fg_attemptable is None:
        fg_attemptable = kick_distance <= 55

    to_goal = 100 - s.yardline_100
    conv_td = s.distance >= to_goal  # converting IS the touchdown

    # Branch states -----------------------------------------------------------
    if conv_td:
        go_success = _flip(s, RESTART_YL, score_delta_for_old_offense=+7.0)
        go_success_flipped = True
    else:
        go_success = _keep(s, s.yardline_100 + int(s.distance))
        go_success_flipped = False
    go_fail = _flip(s, 100 - s.yardline_100)
    fg_make = _flip(s, RESTART_YL, score_delta_for_old_offense=+3.0)
    fg_miss = _flip(s, min(99, (100 - s.yardline_100) + 7))
    punt_to = 100 - (s.yardline_100 + punt_net)
    punt = _flip(s, RESTART_YL if punt_to <= 0 else int(punt_to))

    states = [go_success, go_fail, fg_make, fg_miss, punt]
    wps = model.predict_batch(states)
    # possession flipped on every branch except a non-TD conversion
    adj = [(w if (i == 0 and not go_success_flipped) else 1.0 - w) for i, w in enumerate(wps)]

    go_wp = go_rate * adj[0] + (1 - go_rate) * adj[1]
    fg_wp = (fg_make_rate * adj[2] + (1 - fg_make_rate) * adj[3]) if fg_attemptable else 0.0
    punt_wp = adj[4]

    options = {"go": go_wp, "fg": fg_wp, "punt": punt_wp}
    if not fg_attemptable:
        options.pop("fg")
    ranked = sorted(options.items(), key=lambda kv: kv[1], reverse=True)
    best_name, best_wp = ranked[0]
    margin = float(best_wp - ranked[1][1])
    eps = _indifference_eps(float(best_wp))
    toss_up = margin < eps
    if toss_up:
        near = {k for k, v in options.items() if best_wp - v < eps}
        best_name = next(k for k in _conventional_order(s.score_diff_offense) if k in near)
    return Decision(
        go_wp=float(go_wp), fg_wp=float(fg_wp), punt_wp=float(punt_wp),
        recommendation=best_name,
        margin=margin,
        toss_up=bool(toss_up),
        branches=[
            Branch("go-success", go_rate, adj[0]),
            Branch("go-fail", 1 - go_rate, adj[1]),
            Branch("fg-make", fg_make_rate if fg_attemptable else 0.0, adj[2]),
            Branch("fg-miss", (1 - fg_make_rate) if fg_attemptable else 0.0, adj[3]),
            Branch("punt", 1.0, adj[4]),
        ],
    )
