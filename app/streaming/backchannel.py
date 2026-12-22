"""Small listening sounds ("హ్మ్", "హా", "mm-hm") played while the caller talks for a while.

People on the phone show they are following along. Gemini only speaks once the caller has finished, so
this plays a short pre-recorded clip in the agent's own voice during a brief pause in a long turn. Clips
live in audio/backchannel/<gender>_<lang>_<n>.wav (8 kHz 16-bit mono), made with Gemini TTS in the same
voices the calls use.
"""

import random
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import soundfile as sf

CLIP_DIR = Path(__file__).parent / "audio" / "backchannel"
MIN_TALK_SECONDS = 2.5  # the caller has been talking at least this long before a sound fits
PAUSE_MIN_SECONDS = 0.2  # a breath between phrases, not just a gap between words
PAUSE_MAX_SECONDS = 0.35  # play before the pause gets long enough to be the end of their turn
QUIET_RESET_SECONDS = 0.8  # this much quiet ends a stretch of talk
MIN_GAP_SECONDS = 6.0  # never more often than this
MAX_PER_CALL = 8


@lru_cache(maxsize=None)
def clips(gender: str, language: str) -> tuple[bytes, ...]:
    """The clips for this voice and language as raw 8 kHz PCM; English ones when the language has none."""
    paths = sorted(CLIP_DIR.glob(f"{gender}_{language}_*.wav")) or sorted(CLIP_DIR.glob(f"{gender}_en_*.wav"))
    return tuple(sf.read(str(path), dtype="int16")[0].astype("<i2").tobytes() for path in paths)


@dataclass
class ListeningCue:
    """Decides, from the caller's loudness frame by frame, when a listening sound would fit."""

    talk_start: float | None = None
    last_loud: float = 0.0
    last_played: float = float("-inf")
    played: int = 0
    played_this_stretch: bool = False
    _recent: list[int] = field(default_factory=list)

    def hear(self, loud: bool, now: float) -> None:
        """Note one inbound frame: whether the caller's voice is in it."""
        if not loud:
            return
        if self.talk_start is None or now - self.last_loud > QUIET_RESET_SECONDS:
            self.talk_start, self.played_this_stretch = now, False
        self.last_loud = now

    def due(self, now: float, agent_busy: bool) -> bool:
        """True once, at a short pause in a long stretch of the caller talking, while the agent is quiet."""
        if agent_busy or self.talk_start is None or self.played_this_stretch or self.played >= MAX_PER_CALL:
            return False
        pause = now - self.last_loud
        talked = self.last_loud - self.talk_start
        if not (PAUSE_MIN_SECONDS <= pause <= PAUSE_MAX_SECONDS and talked >= MIN_TALK_SECONDS):
            return False
        if now - self.last_played < MIN_GAP_SECONDS:
            return False
        self.played, self.played_this_stretch, self.last_played = self.played + 1, True, now
        return True

    def pick(self, options: tuple[bytes, ...], rng: random.Random | None = None) -> bytes | None:
        """A clip, never the same as either of the last two."""
        if not options:
            return None
        fresh = [i for i in range(len(options)) if i not in self._recent] or list(range(len(options)))
        index = (rng or random).choice(fresh)
        self._recent = (self._recent + [index])[-2:]
        return options[index]
