"""plans.py: what every combination of options means, how long it takes and how it is explained."""

import itertools

import pytest

from twod2vr import plans

ALL = [dict(zip(plans.CHOICES, x)) for x in itertools.product(*plans.CHOICES.values())]


def test_unknown_choices_become_the_defaults():
    assert plans.clean({}) == plans.DEFAULTS == {"coverage": "front", "subject": "auto", "background": "none", "quality": "standard"}
    assert plans.clean({"coverage": "half", "quality": "bogus", "mode": "fast"}) == {**plans.DEFAULTS, "coverage": "half"}


def test_which_engine_makes_what():
    for kind in ("photo", "video"):
        assert all(plans.engines(kind, "front", s) == ["front"] for s in plans.SUBJECTS)
    for coverage in ("half", "full"):
        assert plans.engines("photo", coverage, "auto") == ["person", "object"] and plans.engines("video", coverage, "auto") == ["person"]
        assert plans.engines("photo", coverage, "object") == ["object"] and plans.engines("photo", coverage, "person") == ["person"]


@pytest.mark.parametrize("c", ALL, ids=lambda c: "-".join(c.values()))
def test_every_combination_is_explained_and_timed(c):
    for kind in ("photo", "video"):
        for engine in plans.engines(kind, c["coverage"], c["subject"]):
            if engine == "object" and kind == "video":
                assert not plans.possible(kind, c)
                continue
            stages = plans.stages(engine, kind, c, 1 if kind == "photo" else 100)
            assert stages[-1][0] == "save" and all(secs > 0 for _, secs in stages) and len({s for s, _ in stages}) == len(stages)
            assert ("join" in dict(stages)) == ("scene" in dict(stages)) == (c["background"] == "scene" and engine != "front")
            text = plans.about(kind, c, engine)
            assert "splats" in text and "RTX 4080" in text
    assert len(plans.lines(c)) == (3 if c["coverage"] != "front" and c["subject"] == "auto" else 2)
    assert plans.ONLY_PEOPLE in str(plans.lines(c)) or plans.possible("video", c)
    assert "photo about" in plans.times(c)


def test_better_quality_takes_longer_and_the_views_come_in_sixes():
    for c in ALL:
        if c["quality"] == "preview":
            for kind in ("photo", "video"):
                for engine in plans.engines(kind, c["coverage"], c["subject"]):
                    if plans.possible(kind, c):
                        t = [plans.seconds(engine, kind, {**c, "quality": q}, 100) for q in plans.QUALITIES]
                        assert t == sorted(t) and t[0] < t[1] < t[2], (kind, c, t)
    for plan in plans.VIEWS.values():
        assert plans.view_count(plan) % 6 == 0 and all(-15 <= p <= 45 for p in plan["pitches"])          # what 4DAnyone accepts
    assert plans.rounds(6) == 1 and plans.rounds(12) == 3 and plans.rounds(48) == 9


def test_the_part_of_a_video_that_is_used():
    assert plans.rate(25) == 25 and plans.rate(29.97) == 29.97 and plans.rate(60) == 30 and plans.rate(59.94) == 29.97 and plans.rate(50) == 25
    assert plans.rate(120) == 30 and plans.rate(None) == 30
    assert plans.front_clip({}, 60, 12.0) == (30, 12.0) and plans.front_clip({"video_fps": 60, "video_seconds": 5}, 25, 12.0) == (25, 5.0)
    fps, secs = plans.person_clip({"video_fps": 12}, 30, 60.0)
    assert fps == 30 and round(fps * secs) == 121
    fps, secs = plans.person_clip({"video_seconds": 2}, 24, 60.0)
    assert fps == 24 and secs == 2


def test_times_in_words():
    assert [plans.spoken(s) for s in (3, 47, 92, 400, 1500, 4300)] == ["about 5 s", "about 45 s", "about 1.5 min", "about 7 min", "about 25 min",
                                                                      "about 1 h 10 min"]
    assert [plans.took(s) for s in (48.2, 725, 3780, None)] == ["48 s", "12 min 5 s", "1 h 3 min", "time unknown"]
