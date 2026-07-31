"""Wire-mapping conventions — every sign/clock rule pinned."""
import pytest

from refiner_models.wp.wire import seconds_remaining, state_from_wire

BASE = dict(down=4, distance=3, yardline100=60, quarter=4, clockSecondsRemaining=300,
            offenseTimeouts=2, defenseTimeouts=1, scoreDiff=-4)


def test_clock_reconstruction():
    assert seconds_remaining(1, 900) == (3600.0, 1800.0, False)
    assert seconds_remaining(2, 0) == (1800.0, 0.0, False)
    assert seconds_remaining(3, 450) == (1350.0, 1350.0, False)
    assert seconds_remaining(4, 300) == (300.0, 300.0, False)
    assert seconds_remaining("OT", 500) == (0.0, 0.0, True)


def test_spread_sign_flip_vegas_to_offense_favored():
    s = state_from_wire({**BASE, "spread": -7})   # Vegas: offense favored by 7
    assert s.offense_spread == 7.0                # model: positive = favored
    s2 = state_from_wire({**BASE, "spread": 3.5})
    assert s2.offense_spread == -3.5
    assert state_from_wire(BASE).offense_spread is None


def test_venue_and_receives_second_half():
    assert state_from_wire({**BASE, "venue": "home"}).offense_is_home is True
    assert state_from_wire({**BASE, "venue": "away"}).offense_is_home is False
    assert state_from_wire({**BASE, "venue": "neutral"}).offense_is_home is None
    assert state_from_wire(BASE).offense_is_home is None
    assert state_from_wire({**BASE, "receivesSecondHalf": True}).receive_2h_ko == 1.0
    assert state_from_wire({**BASE, "receivesSecondHalf": False}).receive_2h_ko == 0.0
    assert state_from_wire(BASE).receive_2h_ko is None


def test_goal_to_go_derivation_and_overrides():
    assert state_from_wire({**BASE, "yardline100": 96, "distance": 4}).goal_to_go is True
    assert state_from_wire({**BASE, "yardline100": 60, "distance": 4}).goal_to_go is False
    s = state_from_wire({**BASE}, down=1, distance=8)
    assert s.down == 1 and s.distance == 8.0


def test_score_diff_passthrough():
    # callModel already flips them-us -> offense-perspective; no double flip.
    assert state_from_wire(BASE).score_diff_offense == -4.0


def test_ot_state():
    s = state_from_wire({**BASE, "quarter": "OT"})
    assert s.is_overtime and s.seconds_remaining_game == 0.0
