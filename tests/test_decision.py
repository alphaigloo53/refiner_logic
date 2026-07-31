"""Decision layer sanity against the real v0 artifacts."""
import pytest

from refiner_models.wp.features import WpState
from refiner_models.wp.model import WpModel
from refiner_models.wp.decision import decide_fourth_down


@pytest.fixture(scope="module")
def model():
    return WpModel()


def _state(**kw):
    base = dict(down=4, distance=3.0, yardline_100=60, goal_to_go=False,
                score_diff_offense=0.0, seconds_remaining_game=1200.0,
                seconds_remaining_half=1200.0, offense_is_home=True,
                offense_timeouts=3.0, defense_timeouts=3.0,
                receive_2h_ko=0.0, is_overtime=False, offense_spread=0.0)
    base.update(kw)
    return WpState(**base)


def test_predictions_are_probabilities(model):
    wp = model.predict(_state())
    assert 0.0 < wp < 1.0


def test_lead_beats_deficit(model):
    up = model.predict(_state(score_diff_offense=14.0))
    down = model.predict(_state(score_diff_offense=-14.0))
    assert up > 0.8 > 0.2 > down


def test_late_lead_beats_early_lead(model):
    early = model.predict(_state(score_diff_offense=7.0, seconds_remaining_game=3300.0,
                                 seconds_remaining_half=1500.0))
    late = model.predict(_state(score_diff_offense=7.0, seconds_remaining_game=120.0,
                                seconds_remaining_half=120.0))
    assert late > early


def test_decision_shape_and_margin(model):
    d = decide_fourth_down(model, _state(), go_rate=0.5, fg_make_rate=0.35)
    assert d.recommendation in ("go", "fg", "punt")
    assert 0.0 <= d.margin <= 1.0
    assert len(d.branches) == 5
    for b in d.branches:
        assert 0.0 <= b.prob <= 1.0 and 0.0 <= b.wp <= 1.0


def test_desperation_favors_go(model):
    # Down 14 with 3:00 left, 4th & 5 at midfield: absolute WP is saturated-low
    # (~0.5% either way) so this lands in the indifference band — the
    # context-aware convention must still say GO (punting down two scores late
    # is surrender), and go must not be worse than punt.
    d = decide_fourth_down(
        model,
        _state(distance=5.0, yardline_100=50, score_diff_offense=-14.0,
               seconds_remaining_game=180.0, seconds_remaining_half=180.0),
        go_rate=0.45, fg_make_rate=0.0, fg_attemptable=False)
    assert d.recommendation == "go"
    assert d.go_wp >= d.punt_wp


def test_big_late_lead_is_a_tossup_resolved_conventionally(model):
    # Up 17 with 5:00 left every option's WP saturates near 0.99 — the argmax
    # is noise. The indifference rule must mark it toss_up and pick the
    # conventional call (punt), never a noise-driven "go" on 4th & 12.
    d = decide_fourth_down(
        model,
        _state(distance=12.0, yardline_100=40, score_diff_offense=17.0,
               seconds_remaining_game=300.0, seconds_remaining_half=300.0),
        go_rate=0.15, fg_make_rate=0.0, fg_attemptable=False)
    assert d.toss_up is True
    assert d.recommendation == "punt"


def test_clear_decisions_are_not_tossups(model):
    # 4th & 1 at the opponent 40, tied, mid-Q2: a live, competitive state
    # where going for it is a real edge — must NOT be a toss-up.
    d = decide_fourth_down(
        model,
        _state(distance=1.0, yardline_100=60, score_diff_offense=0.0,
               seconds_remaining_game=2100.0, seconds_remaining_half=300.0),
        go_rate=0.65, fg_make_rate=0.0, fg_attemptable=False)
    assert d.toss_up is False
    assert d.recommendation == "go"
