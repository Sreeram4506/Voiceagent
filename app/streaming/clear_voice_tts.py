"""OpenAI's separate voice model (gpt-4o-mini-tts) as the agent's voice, streamed as 8 kHz phone audio.

Measured on 2026-11-24 reading the same Telugu pitch lines over phone audio: about 2-3% of words came
out wrong, against about 8% for gpt-realtime-mini's own voice. It is told the language and accent in
plain words, which the Realtime voices cannot be.
"""

import os
from collections.abc import AsyncIterator

import httpx
import numpy as np
from scipy.signal import firwin, lfilter

from app.streaming.realtime_session import LANGUAGE_NAMES, _CITY_NAMES

CLEAR_TTS_MODEL = os.environ.get("VA_CLEAR_TTS_MODEL", "gpt-4o-mini-tts-2025-12-15")
# marin read Telugu with 2.9% of words wrong, cedar 1.7%; coral was much worse (7.8%).
CLEAR_VOICES = {"female": "marin", "male": "cedar"}
SPEECH_URL = "https://api.openai.com/v1/audio/speech"

TTS_RATE = 24000  # gpt-4o-mini-tts "pcm" is 24 kHz 16-bit mono
PHONE_RATE = 8000
_STEP = TTS_RATE // PHONE_RATE
# Keep the band a phone line carries (up to ~3.4 kHz) so dropping two of every three samples adds no hiss.
_TAPS = firwin(63, 3400, fs=TTS_RATE)
# The voice pads each piece with silence (0.1-1.3 s measured) and now and then stops for a second or
# more mid-phrase. On a call that sounds like hesitation, so long pauses are cut short as audio streams.
QUIET_LEVEL = 300  # mean |sample| of a 10 ms frame below which it is a pause
FRAME_BYTES = 160  # 10 ms of 8 kHz 16-bit audio
MAX_PAUSE_FRAMES = 35  # a pause inside a piece is kept up to 350 ms
END_PAUSE_FRAMES = 25  # a piece ends with up to 250 ms, the gap before the next sentence
LEAD_FRAMES = 3  # 30 ms kept before the first sound so its onset is not clipped
MIN_CHUNK_BYTES = 800  # 50 ms of phone audio: fewer, steadier messages to the phone
TIMEOUT = httpx.Timeout(15.0, connect=5.0)
# httpx drops an idle connection after 5 s by default; a caller often talks longer than that, and a new
# TLS handshake would land on the next reply's delay.
LIMITS = httpx.Limits(keepalive_expiry=120.0)


class Downsampler:
    """24 kHz to 8 kHz 16-bit PCM, carrying filter state across chunks so chunk edges never click."""

    def __init__(self) -> None:
        self._state = np.zeros(len(_TAPS) - 1)
        self._phase = 0  # index in the next chunk of the first sample to keep
        self._odd = b""

    def feed(self, pcm24: bytes) -> bytes:
        data = self._odd + pcm24
        whole = len(data) - len(data) % 2
        self._odd = data[whole:]
        samples = np.frombuffer(data[:whole], dtype="<i2").astype(np.float64)
        if samples.size == 0:
            return b""
        filtered, self._state = lfilter(_TAPS, 1.0, samples, zi=self._state)
        kept = filtered[self._phase::_STEP]
        self._phase = (self._phase - samples.size) % _STEP
        return np.clip(np.round(kept), -32768, 32767).astype("<i2").tobytes()


class PauseTrimmer:
    """Drops the silence before a piece's first sound, and shortens long pauses and the silence after it."""

    def __init__(self) -> None:
        self._started = False
        self._quiet: list[bytes] = []  # the pause in progress, held until we know whether speech follows
        self._partial = b""

    def feed(self, pcm: bytes) -> bytes:
        data = self._partial + pcm
        whole = len(data) - len(data) % FRAME_BYTES
        self._partial = data[whole:]
        out = []
        for i in range(0, whole, FRAME_BYTES):
            frame = data[i:i + FRAME_BYTES]
            if np.abs(np.frombuffer(frame, dtype="<i2").astype(np.int32)).mean() < QUIET_LEVEL:
                self._quiet.append(frame)
                continue
            keep = LEAD_FRAMES if not self._started else MAX_PAUSE_FRAMES
            out.extend(self._quiet[-keep:])
            self._quiet = []
            self._started = True
            out.append(frame)
        return b"".join(out)

    def flush(self) -> bytes:
        """The end of the piece: a short pause before whatever is said next."""
        tail = b"".join(self._quiet[:END_PAUSE_FRAMES]) if self._started else b""
        self._quiet, self._partial = [], b""
        return tail


def speaking_instructions(language: str) -> str:
    """How the voice should sound: the agent's language with a native accent. Pace comes from speed alone;
    asking for a slow pace in words as well made it drawl."""
    if language == "en":
        accent = "Speak natural Indian English"
    else:
        name = LANGUAGE_NAMES.get(language, language)
        city = _CITY_NAMES.get(language, "local")
        accent = f"Speak natural {name} with a native {city} accent"
    return (
        f"{accent}, warm and clear, like a polite phone agent; say every word fully. "
        "English words as an Indian speaker says them."
    )


class ClearVoiceTTS:
    """One call's voice. Reuses one HTTPS connection so each sentence starts without a new handshake."""

    def __init__(self, api_key: str, voice: str, language: str, speed: float = 1.0,
                 transport: httpx.AsyncBaseTransport | None = None):
        self.voice = voice
        self.speed = min(4.0, max(0.25, speed))
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self._instructions = speaking_instructions(language)
        self._client = httpx.AsyncClient(timeout=TIMEOUT, limits=LIMITS, transport=transport)

    async def stream(self, text: str) -> AsyncIterator[bytes]:
        """8 kHz 16-bit PCM for one sentence, chunk by chunk as OpenAI sends it."""
        body = {
            "model": CLEAR_TTS_MODEL,
            "voice": self.voice,
            "input": text,
            "instructions": self._instructions,
            "response_format": "pcm",
            "speed": self.speed,
        }
        downsampler, trimmer, pending = Downsampler(), PauseTrimmer(), b""
        async with self._client.stream("POST", SPEECH_URL, headers=self._headers, json=body) as response:
            if response.status_code != 200:
                detail = " ".join((await response.aread())[:300].decode(errors="replace").split())
                raise RuntimeError(f"gpt-4o-mini-tts refused ({response.status_code}): {detail}")
            async for raw in response.aiter_bytes():
                pending += trimmer.feed(downsampler.feed(raw))
                if len(pending) >= MIN_CHUNK_BYTES:
                    yield pending
                    pending = b""
        pending += trimmer.flush()
        if pending:
            yield pending

    async def aclose(self) -> None:
        await self._client.aclose()
