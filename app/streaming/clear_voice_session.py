"""A Realtime call with the clearer voice: Realtime still listens, decides and handles interruptions,
but writes each reply as text, and gpt-4o-mini-tts speaks it one sentence at a time.

Each sentence goes to the voice the moment it is written and the later ones are voiced while the first
plays, so the caller waits only for the first piece (about 0.7 s more than the Realtime voice).
If the voice keeps failing (no credits, bad key) the call switches back to Realtime's own voice.
"""

import asyncio
import re
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress

from app.streaming.clear_voice_tts import CLEAR_VOICES, ClearVoiceTTS
from app.streaming.protocol import clear_message
from app.streaming.realtime_session import RealtimeSession, is_goodbye

Synthesize = Callable[[str], AsyncIterator[bytes]]
# A full stop, ! ? or the Devanagari danda followed by a space ends a sentence; "10.30" and "2.5" do not.
_SENTENCE_END = re.compile(r"(?<=[.!?।])\s+|\n+")
# Very short pieces make the voice drawl or even repeat words ("హలో, శ్రీరామ్ గారో, శ్రీరామ్"), so a
# short sentence is voiced together with the next one.
MIN_PIECE_CHARS = 25
# The caller waits for the first piece only, so a long first clause is voiced at its comma.
_CLAUSE_END = re.compile(r"(?<=,)\s+")
MIN_FIRST_CLAUSE_CHARS = 40
# Never hold the hang-up longer than this waiting for the goodbye to be voiced.
SPEECH_WAIT_SECONDS = 20.0
# This many sentences in a row failing to voice means the voice is down: use Realtime's own voice.
MAX_VOICE_FAILURES = 2
SAY_AGAIN = 'Your last reply did not reach the caller. Say exactly this again, nothing else: "{text}"'
BYTES_PER_SECOND = 16000  # 8 kHz 16-bit phone audio


def split_sentences(text: str, first: bool = False) -> tuple[list[str], str]:
    """The finished sentences in text, and the unfinished rest still being written.

    first: nothing of this reply is voiced yet, so a first clause ending in a comma counts too
    (the earliest comma that leaves at least MIN_FIRST_CLAUSE_CHARS before it).
    """
    *sentences, rest = _SENTENCE_END.split(text)
    ready, piece = [], ""
    for sentence in (s.strip() for s in sentences):
        piece = f"{piece} {sentence}".strip()
        if len(piece) >= MIN_PIECE_CHARS:
            ready.append(piece)
            piece = ""
    if piece:  # too short alone: it waits for what comes next
        rest = f"{piece} {rest}" if rest else f"{piece} "
    if first and not ready:
        for comma in _CLAUSE_END.finditer(rest):
            clause = rest[:comma.start()].strip()
            if len(clause) >= MIN_FIRST_CLAUSE_CHARS:
                return [clause], rest[comma.end():]
    return ready, rest


class _SentenceMark:
    """Rides in the pre-pickup audio buffer where a sentence begins, so its timing is known once it plays."""

    def __init__(self, sentence: str):
        self.sentence = sentence


class SentenceSpeaker:
    """Voices one reply: every sentence is sent to the voice as soon as it is written, and played in order."""

    def __init__(self, synthesize: Synthesize, play: Callable[[bytes], Awaitable[None]],
                 on_sentence: Callable[[str], None], after: "SentenceSpeaker | None" = None):
        self._synthesize = synthesize
        self._play = play
        self._on_sentence = on_sentence
        self._lines: asyncio.Queue = asyncio.Queue()
        self._voicing: list[asyncio.Task] = []
        self._text = ""
        self.finished = False
        self.stopped = False
        self.started = False  # some of it has reached the phone
        self._player = asyncio.create_task(self._play_in_order(after))

    @property
    def done(self) -> bool:
        return self._player.done()

    def feed(self, delta: str) -> None:
        if self.finished or self.stopped:
            return
        ready, self._text = split_sentences(self._text + delta, first=not self._voicing)
        for sentence in ready:
            self._say(sentence)

    def finish(self) -> None:
        """The reply is fully written: voice what is left and end once it has played."""
        if self.finished or self.stopped:
            return
        self.finished = True
        self._say(self._text.strip())
        self._text = ""
        self._lines.put_nowait(None)

    def stop(self) -> None:
        self.stopped = True
        for task in self.tasks:
            task.cancel()

    @property
    def tasks(self) -> list[asyncio.Task]:
        return [*self._voicing, self._player]

    async def wait(self) -> None:
        await asyncio.wait([self._player])

    def _say(self, sentence: str) -> None:
        if not sentence:
            return
        chunks: asyncio.Queue = asyncio.Queue()
        self._voicing.append(asyncio.create_task(self._voice(sentence, chunks)))
        self._lines.put_nowait((sentence, chunks))

    async def _voice(self, sentence: str, chunks: asyncio.Queue) -> None:
        try:
            async for pcm in self._synthesize(sentence):
                chunks.put_nowait(pcm)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # one lost sentence must not end the call
            print(f"[ClearVoice] could not voice {sentence[:40]!r}: {type(e).__name__}: {e}")
        finally:
            chunks.put_nowait(None)

    async def _play_in_order(self, after: "SentenceSpeaker | None") -> None:
        if after is not None:
            await after.wait()  # the previous reply finishes first
        try:
            while (line := await self._lines.get()) is not None:
                sentence, chunks = line
                first = True
                while (pcm := await chunks.get()) is not None:
                    if first:
                        self._on_sentence(sentence)
                        first = False
                    self.started = True
                    await self._play(pcm)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # the phone socket went away mid-reply
            print(f"[ClearVoice] playback stopped: {type(e).__name__}: {e}")


class ClearVoiceSession(RealtimeSession):
    def __init__(self, api_key: str, script: str, language: str, *, voice_gender: str = "female",
                 synthesize: Synthesize | None = None, **kwargs):
        super().__init__(api_key, script, language, voice_gender=voice_gender, **kwargs)
        self._tts: ClearVoiceTTS | None = None
        if synthesize is None:
            voice = CLEAR_VOICES.get(voice_gender, CLEAR_VOICES["female"])
            self._tts = ClearVoiceTTS(api_key, voice, language, self._speed)
            synthesize = self._tts.stream
        self._source = synthesize
        self._realtime_voice = self._voice  # the fallback if the clear voice is down
        self._voice = f"{self._tts.voice if self._tts else 'test'} (gpt-4o-mini-tts)"  # for the logs
        self._speakers: dict[str, SentenceSpeaker] = {}  # agent item_id -> its voice, in call order
        self._last_speaker: SentenceSpeaker | None = None
        self._item_before: dict[str, str] = {}  # item_id -> the item just before it in the conversation
        self._replaced: dict[str, str] = {}  # cut item_id -> the item holding what was heard ("" if nothing)
        self._sentences: dict[str, list[list]] = {}  # item_id -> [starts, ends, sentence] on the line
        self._item_ends: dict[str, float] = {}  # item_id -> when the phone finishes playing it
        self._voice_failures = 0
        self._fell_back = False

    # ---- settings --------------------------------------------------------

    def _session_update(self) -> dict:
        update = super()._session_update()
        session = update["session"]
        audio = {key: value for key, value in session["audio"].items() if key != "output"}
        return {**update, "session": {**session, "output_modalities": ["text"], "audio": audio}}

    # ---- events ----------------------------------------------------------

    async def _on_event(self, event: dict) -> None:
        kind = event.get("type", "")
        if kind == "response.output_text.delta":
            self._on_text(event.get("item_id", ""), event.get("response_id", ""), event.get("delta", ""))
        elif kind == "response.output_text.done":
            item_id = event.get("item_id", "")
            print(f"[Realtime] agent: {event.get('text', '')!r}")
            if item_id not in self._interrupted:  # a cut reply keeps only what was heard
                self._items.setdefault(item_id, ["agent", ""])[1] = event.get("text", "")
                self._speaker_for(item_id).finish()
        elif kind in ("conversation.item.added", "conversation.item.created"):
            item_id = (event.get("item") or {}).get("id", "")
            if item_id:
                self._item_before[item_id] = event.get("previous_item_id") or ""
        elif kind == "response.done":
            for speaker in self._speakers.values():
                speaker.finish()  # a reply cut short still ends, so the hang-up never waits forever
            await super()._on_event(event)
            self._hang_up_after_goodbye(event.get("response", {}))
        else:
            await super()._on_event(event)

    def _on_text(self, item_id: str, response_id: str, delta: str) -> None:
        if response_id and response_id in self._talked_over and item_id not in self._speakers:
            self._interrupted.add(item_id)  # the caller kept talking before a word of it was voiced
        if item_id in self._interrupted:
            return
        self._items.setdefault(item_id, ["agent", ""])[1] += delta
        self._speaker_for(item_id).feed(delta)

    def _speaker_for(self, item_id: str) -> SentenceSpeaker:
        speaker = self._speakers.get(item_id)
        if speaker is None:
            async def play(pcm: bytes) -> None:
                await self._speak(item_id, pcm)

            speaker = SentenceSpeaker(self._synthesize, play, lambda s: self._sentence_starts(item_id, s),
                                      after=self._last_speaker)
            self._speakers[item_id] = speaker
            self._last_speaker = speaker
        return speaker

    async def _synthesize(self, text: str) -> AsyncIterator[bytes]:
        """The voice, with what it produces counted for the cost and its failures watched."""
        voiced = False
        try:
            async for pcm in self._source(text):
                voiced = True
                self.usage.tts_seconds += len(pcm) / BYTES_PER_SECOND  # billed even if later cut off
                yield pcm
        except asyncio.CancelledError:
            raise
        except Exception:
            self._voice_failed()
            raise
        if voiced:
            self._voice_failures = 0

    def _voice_failed(self) -> None:
        self._voice_failures += 1
        if self._voice_failures >= MAX_VOICE_FAILURES and not self._fell_back:
            self._fell_back = True
            asyncio.get_running_loop().create_task(self._fall_back())

    async def _fall_back(self) -> None:
        """The clear voice is down: carry on with Realtime's own voice, repeating a reply that never played."""
        print(f"[ClearVoice] VOICE DOWN after {self._voice_failures} failures: switching to Realtime's own voice")
        self._voice = self._realtime_voice
        await self._to_openai(super()._session_update())
        last = next(reversed(self._speakers), "")
        unheard = last and not self._speakers[last].started and last not in self._interrupted
        text = self._items.get(last, ["", ""])[1].strip()
        if unheard and text and not self._responding:
            ask = f"{self._instructions}\n\n{SAY_AGAIN.format(text=text)}"
            await self._to_openai({"type": "response.create", "response": {"instructions": ask, "tool_choice": "none"}})

    def _sentence_starts(self, item_id: str, sentence: str) -> None:
        if self._send is None:  # before pickup: time it when the buffered audio actually plays
            self._pending_out.append((item_id, _SentenceMark(sentence)))
            return
        starts = max(time.monotonic(), self._play_until)
        self._sentences.setdefault(item_id, []).append([starts, starts, sentence])

    async def _speak(self, item_id: str, pcm: bytes) -> None:
        if item_id not in self._interrupted:
            await self._play(item_id, pcm)

    async def _play(self, item_id: str, pcm) -> None:
        """Play on the line, keeping when each sentence and reply ends there (for cutting in)."""
        if isinstance(pcm, _SentenceMark):  # replayed from the pre-pickup buffer
            self._sentence_starts(item_id, pcm.sentence)
            return
        await super()._play(item_id, pcm)
        if self._send is None:
            return
        self._item_ends[item_id] = self._play_until
        if self._sentences.get(item_id):
            self._sentences[item_id][-1][1] = self._play_until

    def _hang_up_after_goodbye(self, response: dict) -> None:
        """Hang up after a goodbye the caller heard, once it has been voiced and played."""
        if response.get("status") != "completed" or self._end_task is not None:
            return
        said = [item.get("id", "") for item in response.get("output") or [] if item.get("type") == "message"]
        heard = [i for i in said if i in self._speakers and i not in self._interrupted]
        if any(is_goodbye(self._items.get(i, ["", ""])[1]) for i in heard):
            self._end_task = asyncio.create_task(self._finish())

    # ---- interruptions, silence and hanging up ---------------------------

    async def _barge_in(self) -> None:
        """Caller spoke over the agent: stop voicing, clear the line, keep only what they heard."""
        if self._fell_back:
            await super()._barge_in()
        if self._send is None or self._end_task is not None:
            return
        now = time.monotonic()
        cut = [item_id for item_id, speaker in self._speakers.items() if item_id not in self._interrupted
               and (not speaker.done or self._item_ends.get(item_id, 0.0) > now)]
        if not cut:
            return
        for item_id in cut:
            self._speakers[item_id].stop()
            self._interrupted.add(item_id)
        self._play_until = now
        with suppress(RuntimeError, OSError):
            await self._send(clear_message(self.stream_sid))
        await self._keep_only_heard(cut, now)

    def _heard(self, item_id: str, now: float) -> str:
        """What of the reply reached the caller: whole sentences, and the words of one cut mid-way."""
        parts = []
        for starts, ends, sentence in self._sentences.get(item_id, []):
            if starts >= now:
                break
            if ends <= now:
                parts.append(sentence)
                continue
            words = sentence.split()
            kept = int(len(words) * (now - starts) / (ends - starts))
            if kept:
                parts.append(" ".join(words[:kept]) + "…")
            break
        return " ".join(parts)

    async def _keep_only_heard(self, cut: list[str], now: float) -> None:
        """Rewrite the cut replies in the conversation as what the caller heard, keeping their order."""
        heard = {item_id: self._heard(item_id, now) for item_id in cut}
        before = self._live(self._item_before.get(cut[0], ""))
        for item_id in cut:
            self._items.setdefault(item_id, ["agent", ""])[1] = heard[item_id]
            await self._to_openai({"type": "conversation.item.delete", "item_id": item_id})
        for item_id in cut:
            self._replaced[item_id] = ""
            if not heard[item_id]:
                continue
            new_id = f"heard_{uuid.uuid4().hex[:20]}"
            content = [{"type": "output_text", "text": heard[item_id]}]
            create = {"type": "conversation.item.create",
                      "item": {"id": new_id, "type": "message", "role": "assistant", "content": content}}
            if before:
                create["previous_item_id"] = before
            await self._to_openai(create)
            self._replaced[item_id] = before = new_id

    def _live(self, item_id: str) -> str:
        """The item now standing where item_id was, following earlier rewrites ("" if none)."""
        seen = set()
        while item_id in self._replaced and item_id not in seen:
            seen.add(item_id)
            if self._replaced[item_id]:
                return self._replaced[item_id]
            item_id = self._item_before.get(item_id, "")
        return item_id

    def _silent_for(self, now: float) -> float:
        if any(not speaker.done for speaker in self._speakers.values()):
            return 0.0  # a reply is still being voiced
        return super()._silent_for(now)

    async def speech_done(self, timeout: float | None = None) -> None:
        """Every reply so far has been voiced (or stopped)."""
        waiting = [speaker._player for speaker in self._speakers.values() if not speaker.done]
        if waiting:
            await asyncio.wait(waiting, timeout=timeout)

    async def _finish(self) -> None:
        await self.speech_done(SPEECH_WAIT_SECONDS)
        await super()._finish()

    async def cancel(self) -> None:
        tasks = [task for speaker in self._speakers.values() for task in speaker.tasks]
        for speaker in self._speakers.values():
            speaker.stop()
        await asyncio.gather(*tasks, return_exceptions=True)
        await super().cancel()
        if self._tts is not None:
            with suppress(Exception):
                await self._tts.aclose()
