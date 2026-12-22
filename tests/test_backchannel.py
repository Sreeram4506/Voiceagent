"""When a short listening sound ("హ్మ్") fits while the caller is talking."""

import random

from app.streaming.backchannel import ListeningCue


def talk(cue: ListeningCue, start: float, seconds: float) -> float:
    """The caller talks for `seconds` from `start`, frame by frame; returns when they stopped."""
    t = start
    while t < start + seconds:
        cue.hear(True, t)
        t += 0.02
    return t - 0.02


def test_plays_at_a_short_pause_after_a_long_stretch():
    cue = ListeningCue()
    stop = talk(cue, 0.0, 3.0)
    assert not cue.due(stop + 0.1, agent_busy=False)  # gap between words: too soon
    assert cue.due(stop + 0.25, agent_busy=False)
    assert not cue.due(stop + 0.3, agent_busy=False)  # only once per stretch


def test_not_for_short_replies_or_while_the_agent_talks():
    cue = ListeningCue()
    stop = talk(cue, 0.0, 1.0)
    assert not cue.due(stop + 0.25, agent_busy=False)
    cue = ListeningCue()
    stop = talk(cue, 0.0, 3.0)
    assert not cue.due(stop + 0.25, agent_busy=True)


def test_spaced_out_and_capped():
    cue = ListeningCue()
    stop = talk(cue, 0.0, 3.0)
    assert cue.due(stop + 0.25, agent_busy=False)
    stop = talk(cue, stop + 1.0, 3.0)  # a new stretch, but under the minimum gap
    assert not cue.due(stop + 0.25, agent_busy=False)
    stop = talk(cue, stop + 10.0, 3.0)
    assert cue.due(stop + 0.25, agent_busy=False)


def test_pick_avoids_the_last_two_clips():
    cue = ListeningCue()
    options = (b"a", b"b", b"c")
    rng = random.Random(1)
    picks = [cue.pick(options, rng) for _ in range(9)]
    assert all(picks[i] not in picks[max(0, i - 2):i] for i in range(len(picks)))
    assert cue.pick((), rng) is None
