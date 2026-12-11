"""Clear voice: Realtime writes the reply as text, gpt-4o-mini-tts speaks it sentence by sentence (no network)."""

import asyncio
import json

import httpx
import numpy as np
import pytest

from app.streaming import clear_voice_session
from app.streaming.clear_voice_session import ClearVoiceSession, split_sentences
from app.streaming.clear_voice_tts import (
    CLEAR_TTS_MODEL,
    CLEAR_VOICES,
    ClearVoiceTTS,
    Downsampler,
    PauseTrimmer,
    speaking_instructions,
)

REAL_LENGTHS = (clear_voice_session.MIN_PIECE_CHARS, clear_voice_session.MIN_FIRST_CLAUSE_CHARS)


@pytest.fixture(autouse=True)
def short_pieces(monkeypatch):
    """Session tests use short sentences; each is voiced on its own here. The length rules have their own tests."""
    monkeypatch.setattr(clear_voice_session, "MIN_PIECE_CHARS", 1)
    monkeypatch.setattr(clear_voice_session, "MIN_FIRST_CLAUSE_CHARS", 8)


def real_lengths(monkeypatch) -> None:
    monkeypatch.setattr(clear_voice_session, "MIN_PIECE_CHARS", REAL_LENGTHS[0])
    monkeypatch.setattr(clear_voice_session, "MIN_FIRST_CLAUSE_CHARS", REAL_LENGTHS[1])

SECOND = 16000  # bytes of 8 kHz 16-bit audio


def text_delta(item_id: str, delta: str) -> dict:
    return {"type": "response.output_text.delta", "item_id": item_id, "delta": delta}


def text_done(item_id: str, text: str) -> dict:
    return {"type": "response.output_text.done", "item_id": item_id, "text": text}


def response_done(*item_ids: str, status: str = "completed") -> dict:
    output = [{"type": "message", "id": item_id} for item_id in item_ids]
    return {"type": "response.done", "response": {"status": status, "output": output, "usage": {}}}


class FakeVoice:
    """Stands in for gpt-4o-mini-tts: one second of audio per sentence, in two chunks."""

    def __init__(self, fail_on: str = "", hold: asyncio.Event | None = None):
        self.asked: list[str] = []
        self.fail_on = fail_on
        self.hold = hold

    async def __call__(self, text: str):
        self.asked.append(text)
        if self.hold is not None:
            await self.hold.wait()
        if self.fail_on and self.fail_on in text:
            raise RuntimeError("429 rate limited")
        for _ in range(2):
            yield bytes(SECOND // 2)


def make_session(voice: FakeVoice | None = None, **kwargs):
    voice = voice or FakeVoice()
    session = ClearVoiceSession("key", "Book a site visit.", "te", synthesize=voice, **kwargs)
    to_openai: list[dict] = []
    to_phone: list[dict] = []
    ended: list[bool] = []

    async def capture(event: dict) -> None:
        to_openai.append(event)

    async def send(message: str) -> None:
        to_phone.append(json.loads(message))

    async def end() -> None:
        ended.append(True)

    session._to_openai = capture
    return session, voice, to_openai, to_phone, send, end, ended


def rewind(session, seconds: float) -> None:
    """Pretend the phone has been playing for this long already."""
    session._play_until -= seconds
    session._item_ends = {k: v - seconds for k, v in session._item_ends.items()}
    for sentences in session._sentences.values():
        for line in sentences:
            line[0] -= seconds
            line[1] -= seconds


async def settle() -> None:
    for _ in range(20):
        await asyncio.sleep(0)


# ---- sentences --------------------------------------------------------------


def test_reply_is_cut_into_sentences_at_telugu_and_english_stops(monkeypatch):
    real_lengths(monkeypatch)
    ready, rest = split_sentences("మా AI agent calls చేస్తుంది! ఎప్పుడు మీకు free time ఉంటుంది? ఇంకా")
    assert ready == ["మా AI agent calls చేస్తుంది!", "ఎప్పుడు మీకు free time ఉంటుంది?"]
    assert rest == "ఇంకా"


def test_a_short_sentence_is_voiced_together_with_the_next(monkeypatch):
    real_lengths(monkeypatch)
    ready, rest = split_sentences("హా అండి. మా AI agent calls చేస్తుంది! ఎప్పుడు free? ఇంకా")
    assert ready == ["హా అండి. మా AI agent calls చేస్తుంది!"]
    assert rest == "ఎప్పుడు free? ఇంకా"
    ready, rest = split_sentences(rest + " ఏమైనా doubts ఉన్నాయా? ")
    assert ready == ["ఎప్పుడు free? ఇంకా ఏమైనా doubts ఉన్నాయా?"]


def test_a_long_first_clause_is_voiced_at_its_comma_to_start_sooner(monkeypatch):
    real_lengths(monkeypatch)
    text = "హలో Sreeram గారు, నేను Suma, Indraam నుంచి మాట్లాడుతున్నాను, మీకు"
    assert split_sentences(text, first=True) == (["హలో Sreeram గారు, నేను Suma, Indraam నుంచి మాట్లాడుతున్నాను,"], "మీకు")
    assert split_sentences(text) == ([], text)
    assert split_sentences("హా, సరే అండి, మా agent", first=True) == ([], "హా, సరే అండి, మా agent")


def test_times_and_prices_with_a_dot_are_not_cut():
    ready, rest = split_sentences("ఉదయం 10.30 కి, ₹2.5 lakh")
    assert ready == [] and rest == "ఉదయం 10.30 కి, ₹2.5 lakh"


# ---- the session ------------------------------------------------------------


def test_session_asks_realtime_for_text_and_keeps_its_ears():
    session, *_ = make_session()
    settings = session._session_update()["session"]
    assert settings["output_modalities"] == ["text"]
    assert "output" not in settings["audio"]
    assert settings["audio"]["input"]["turn_detection"]["interrupt_response"] is True
    assert [tool["name"] for tool in settings["tools"]] == ["book_appointment", "end_call"]


def test_first_sentence_is_voiced_before_the_reply_is_finished():
    async def scenario():
        session, voice, _, to_phone, send, end, _ = make_session()
        await session.attach("sid", send, end)
        await session._on_event(text_delta("a1", "హా అండి. మా agent "))
        await settle()
        assert voice.asked == ["హా అండి."]
        assert [m["event"] for m in to_phone] == ["playAudio", "playAudio"]

        await session._on_event(text_delta("a1", "calls చేస్తుంది."))
        await session._on_event(text_done("a1", "హా అండి. మా agent calls చేస్తుంది."))
        await session._on_event(response_done("a1"))
        await session.speech_done()
        assert voice.asked == ["హా అండి.", "మా agent calls చేస్తుంది."]
        assert len(to_phone) == 4
        assert session.turns == [("agent", "హా అండి. మా agent calls చేస్తుంది.")]

    asyncio.run(scenario())


def test_greeting_voiced_before_pickup_plays_once_the_phone_attaches():
    async def scenario():
        session, _, _, to_phone, send, end, _ = make_session(greeting="హలో అండి")
        await session._on_event(text_delta("greet", "హలో అండి, ఇప్పుడు free గా ఉన్నారా?"))
        await session._on_event(text_done("greet", "హలో అండి, ఇప్పుడు free గా ఉన్నారా?"))
        await session._on_event(response_done("greet"))
        await session.speech_done()
        assert to_phone == []

        await session.attach("sid", send, end)
        assert [m["event"] for m in to_phone] == ["playAudio"] * 4  # "హలో అండి," then the question

    asyncio.run(scenario())


def test_cutting_into_the_greeting_voiced_before_pickup_keeps_what_was_heard():
    async def scenario():
        session, _, to_openai, _, send, end, _ = make_session()
        await session._on_event(text_delta("greet", "హలో Sreeram గారు. ఇప్పుడు free గా ఉన్నారా?"))
        await session._on_event(text_done("greet", "హలో Sreeram గారు. ఇప్పుడు free గా ఉన్నారా?"))
        await session._on_event(response_done("greet"))
        await session.speech_done()
        await session.attach("sid", send, end)
        session._guard_until = 0
        rewind(session, 1.0)  # the first sentence has played since pickup
        await session._on_event({"type": "input_audio_buffer.speech_started"})
        assert to_openai[-1]["item"]["content"][0]["text"] == "హలో Sreeram గారు."

    asyncio.run(scenario())


def test_next_reply_waits_for_the_previous_one_to_be_voiced():
    async def scenario():
        hold = asyncio.Event()
        session, voice, _, to_phone, send, end, _ = make_session(FakeVoice(hold=hold))
        await session.attach("sid", send, end)
        for item_id, text in (("a1", "మొదటిది."), ("a2", "రెండోది.")):
            await session._on_event(text_delta(item_id, text))
            await session._on_event(text_done(item_id, text))
            await session._on_event(response_done(item_id))
        hold.set()
        await session.speech_done()
        assert session.turns == [("agent", "మొదటిది."), ("agent", "రెండోది.")]
        assert voice.asked == ["మొదటిది.", "రెండోది."]
        assert len(to_phone) == 4

    asyncio.run(scenario())


def test_a_sentence_the_voice_fails_on_is_skipped_and_the_call_goes_on():
    async def scenario():
        session, voice, _, to_phone, send, end, _ = make_session(FakeVoice(fail_on="రెండు"))
        await session.attach("sid", send, end)
        await session._on_event(text_delta("a1", "ఒకటి. రెండు. మూడు."))
        await session._on_event(text_done("a1", "ఒకటి. రెండు. మూడు."))
        await session._on_event(response_done("a1"))
        await session.speech_done()
        assert voice.asked == ["ఒకటి.", "రెండు.", "మూడు."]
        assert len(to_phone) == 4  # two sentences of two chunks

    asyncio.run(scenario())


def test_barge_in_stops_the_voice_and_keeps_only_what_the_caller_heard():
    async def scenario():
        session, voice, to_openai, to_phone, send, end, _ = make_session()
        await session.attach("sid", send, end)
        await session._on_event({"type": "conversation.item.added", "previous_item_id": "c1", "item": {"id": "a1"}})
        await session._on_event(text_delta("a1", "మా agent calls చేస్తుంది. Appointments కూడా book చేస్తుంది."))
        await settle()
        rewind(session, 1.0)  # the first sentence has played in full
        await session._on_event({"type": "input_audio_buffer.speech_started"})

        assert to_phone[-1] == {"event": "clearAudio", "streamId": "sid"}
        assert to_openai[-2] == {"type": "conversation.item.delete", "item_id": "a1"}
        heard = to_openai[-1]
        assert heard["type"] == "conversation.item.create" and heard["previous_item_id"] == "c1"
        assert heard["item"]["content"][0]["text"] == "మా agent calls చేస్తుంది."

        sent = len(to_phone)
        await session._on_event(text_delta("a1", " late words"))
        await session._on_event(text_done("a1", "మా agent calls చేస్తుంది. Appointments కూడా book చేస్తుంది."))
        await session._on_event(response_done("a1", status="cancelled"))
        await session.speech_done()
        assert len(to_phone) == sent  # nothing more of the cut-off reply reaches the line
        assert session.turns == [("agent", "మా agent calls చేస్తుంది.")]  # late text does not undo the cut

    asyncio.run(scenario())


def test_a_sentence_cut_midway_keeps_only_the_words_that_played():
    async def scenario():
        session, _, to_openai, _, send, end, _ = make_session()
        await session.attach("sid", send, end)
        await session._on_event(text_delta("a1", "మా agent calls చేస్తుంది. "))
        await settle()
        rewind(session, 0.5)  # half of the one-second sentence has played
        await session._on_event({"type": "input_audio_buffer.speech_started"})
        assert to_openai[-1]["item"]["content"][0]["text"] == "మా agent…"

    asyncio.run(scenario())


def test_barge_in_also_cuts_an_earlier_reply_still_playing_and_keeps_the_order():
    async def scenario():
        session, _, to_openai, to_phone, send, end, _ = make_session()
        await session.attach("sid", send, end)
        await session._on_event({"type": "conversation.item.added", "previous_item_id": "c1", "item": {"id": "a1"}})
        await session._on_event(text_delta("a1", "ఒకటి. రెండు మూడు."))
        await session._on_event(text_done("a1", "ఒకటి. రెండు మూడు."))
        await session._on_event(response_done("a1"))
        await session._on_event({"type": "conversation.item.added", "previous_item_id": "a1", "item": {"id": "a2"}})
        await session._on_event(text_delta("a2", "మూడు నాలుగు."))
        await session._on_event(text_done("a2", "మూడు నాలుగు."))
        await session._on_event(response_done("a2"))
        await session.speech_done()
        assert session._speakers["a1"].done and session._speakers["a2"].done  # all sent, still playing
        rewind(session, 1.5)  # a1's second sentence is half way; a2 has not started
        await session._on_event({"type": "input_audio_buffer.speech_started"})

        deletes = [e["item_id"] for e in to_openai if e["type"] == "conversation.item.delete"]
        creates = [e for e in to_openai if e["type"] == "conversation.item.create"]
        assert deletes == ["a1", "a2"]
        assert [c["item"]["content"][0]["text"] for c in creates] == ["ఒకటి. రెండు…"]
        assert creates[0]["previous_item_id"] == "c1"
        assert [t for _, t in session.turns] == ["ఒకటి. రెండు…"]

    asyncio.run(scenario())


def test_a_reply_after_an_earlier_rewrite_is_placed_after_the_rewritten_one():
    async def scenario():
        session, _, to_openai, _, send, end, _ = make_session()
        await session.attach("sid", send, end)
        await session._on_event({"type": "conversation.item.added", "previous_item_id": "c1", "item": {"id": "a1"}})
        await session._on_event(text_delta("a1", "ఒకటి రెండు. "))
        await settle()
        rewind(session, 0.5)
        await session._on_event({"type": "input_audio_buffer.speech_started"})
        first = to_openai[-1]["item"]["id"]

        # the next reply follows a1 by id, but a1 is gone: it must follow what replaced it
        await session._on_event({"type": "conversation.item.added", "previous_item_id": "a1", "item": {"id": "a2"}})
        await session._on_event(text_delta("a2", "మూడు నాలుగు. "))
        await settle()
        rewind(session, 0.5)
        await session._on_event({"type": "input_audio_buffer.speech_started"})
        assert to_openai[-1]["previous_item_id"] == first

    asyncio.run(scenario())


def test_reply_the_caller_kept_talking_over_is_never_voiced():
    async def scenario():
        session, voice, _, to_phone, send, end, _ = make_session()
        await session.attach("sid", send, end)
        await session._on_event({"type": "response.created", "response": {"id": "r1"}})
        await session._on_event({"type": "input_audio_buffer.speech_started"})
        await session._on_event({**text_delta("a1", "సరే అండి. "), "response_id": "r1"})
        await session._on_event(response_done("a1", status="cancelled"))
        await session.speech_done()
        assert voice.asked == [] and to_phone == []

    asyncio.run(scenario())


def test_when_the_voice_keeps_failing_the_call_switches_to_the_realtime_voice():
    async def scenario():
        session, voice, to_openai, to_phone, send, end, _ = make_session(FakeVoice(fail_on="."))
        await session.attach("sid", send, end)
        await session._on_event(text_delta("a1", "ఒకటి. రెండు."))
        await session._on_event(text_done("a1", "ఒకటి. రెండు."))
        await session._on_event(response_done("a1"))
        await session.speech_done()
        await settle()

        update = next(e for e in to_openai if e["type"] == "session.update")["session"]
        assert update["output_modalities"] == ["audio"] and update["audio"]["output"]["voice"] == "marin"
        again = to_openai[-1]
        assert again["type"] == "response.create"
        assert again["response"]["instructions"].endswith('Say exactly this again, nothing else: "ఒకటి. రెండు."')

    asyncio.run(scenario())


def test_reply_the_caller_talked_over_before_any_audio_is_dropped_from_the_conversation():
    async def scenario():
        hold = asyncio.Event()
        session, voice, to_openai, to_phone, send, end, _ = make_session(FakeVoice(hold=hold))
        await session.attach("sid", send, end)
        await session._on_event(text_delta("a1", "సరే అండి. "))
        await settle()
        await session._on_event({"type": "input_audio_buffer.speech_started"})
        hold.set()
        await session.speech_done()

        assert to_openai[-1] == {"type": "conversation.item.delete", "item_id": "a1"}
        assert [m["event"] for m in to_phone] == ["clearAudio"]
        assert session.turns == []

    asyncio.run(scenario())


def test_goodbye_hangs_up_only_after_it_has_been_voiced_and_played():
    async def scenario():
        hold = asyncio.Event()
        session, voice, _, to_phone, send, end, ended = make_session(FakeVoice(hold=hold))
        await session.attach("sid", send, end)
        await session._on_event(text_delta("a1", "సరే అండి, థాంక్యూ, bye."))
        await session._on_event(text_done("a1", "సరే అండి, థాంక్యూ, bye."))
        await session._on_event(response_done("a1"))
        await settle()
        assert ended == [] and to_phone == []  # still being voiced

        hold.set()
        await session.speech_done()
        assert len(to_phone) == 4  # "సరే అండి," then "థాంక్యూ, bye."
        assert session._end_task is not None
        session._play_until = 0  # skip waiting out the playback in the test
        await session._end_task
        assert ended == [True]

    asyncio.run(scenario())


def test_line_is_not_silent_while_a_reply_is_still_being_voiced():
    async def scenario():
        hold = asyncio.Event()
        session, voice, _, _, send, end, _ = make_session(FakeVoice(hold=hold))
        await session.attach("sid", send, end)
        await session._on_event(text_delta("a1", "ఒక్క నిమిషం."))
        await session._on_event(response_done("a1"))
        session._quiet_since = 0.0
        assert session._silent_for(1_000_000.0) == 0.0
        hold.set()
        await session.speech_done()
        assert session._silent_for(1_000_000.0) > 0.0

    asyncio.run(scenario())


def test_call_cost_includes_the_voiced_seconds():
    async def scenario():
        session, _, _, _, send, end, _ = make_session()
        await session.attach("sid", send, end)
        await session._on_event(text_delta("a1", "ఒకటి. రెండు."))
        await session._on_event(response_done("a1"))
        await session.speech_done()
        assert session.usage.tts_seconds == pytest.approx(2.0)
        assert session.cost_usd() == pytest.approx(2.0 / 60 * 0.015)
        assert "voiced 2.0 s" in session.usage_report()

    asyncio.run(scenario())


# ---- the voice --------------------------------------------------------------


def test_downsampling_in_chunks_matches_doing_it_in_one_go():
    t = np.arange(24000) / 24000
    pcm = (np.sin(2 * np.pi * 440 * t) * 10000).astype("<i2").tobytes()
    whole = Downsampler().feed(pcm)
    chunked = Downsampler()
    pieces = b"".join(chunked.feed(pcm[i:i + 1001]) for i in range(0, len(pcm), 1001))
    assert len(whole) == 8000 * 2
    assert pieces == whole
    tone = np.frombuffer(whole, dtype="<i2")[200:]
    assert 8000 < np.abs(tone).max() < 11000  # a 440 Hz tone keeps its level


def test_downsampling_removes_what_a_phone_line_cannot_carry():
    t = np.arange(24000) / 24000
    hiss = (np.sin(2 * np.pi * 6000 * t) * 10000).astype("<i2").tobytes()
    out = np.frombuffer(Downsampler().feed(hiss), dtype="<i2")[200:]
    assert np.abs(out).max() < 1500


def test_voice_is_told_the_language_and_accent_but_not_a_pace():
    telugu = speaking_instructions("te")
    assert "Telugu" in telugu and "Hyderabad" in telugu
    assert "pace" not in telugu  # pace in words on top of speed made it drawl
    assert "Hindi" in speaking_instructions("hi")


def tone(seconds: float) -> bytes:
    t = np.arange(int(8000 * seconds)) / 8000
    return (np.sin(2 * np.pi * 300 * t) * 5000).astype("<i2").tobytes()


def quiet(seconds: float) -> bytes:
    return bytes(int(8000 * seconds) * 2)


def test_silence_before_a_piece_is_dropped_and_long_pauses_are_cut_short():
    trimmer = PauseTrimmer()
    piece = quiet(0.6) + tone(0.5) + quiet(1.5) + tone(0.5) + quiet(0.2) + tone(0.3) + quiet(1.0)
    out = b"".join(trimmer.feed(piece[i:i + 999]) for i in range(0, len(piece), 999)) + trimmer.flush()
    seconds = len(out) / SECOND
    # 30 ms lead + 0.5 tone + 350 ms pause + 0.5 tone + 0.2 short pause kept + 0.3 tone + 250 ms tail
    assert seconds == pytest.approx(0.03 + 0.5 + 0.35 + 0.5 + 0.2 + 0.3 + 0.25, abs=0.02)


def test_a_silent_piece_produces_nothing():
    trimmer = PauseTrimmer()
    assert trimmer.feed(quiet(1.0)) + trimmer.flush() == b""


def test_voice_streams_8k_phone_audio_from_gpt_4o_mini_tts():
    seen: list[httpx.Request] = []

    t = np.arange(7200) / 24000
    speech = (np.sin(2 * np.pi * 300 * t) * 5000).astype("<i2").tobytes()  # 300 ms of 24 kHz audio

    async def body():
        for i in range(3):
            yield speech[i * 4800:(i + 1) * 4800]

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=body())

    async def scenario():
        tts = ClearVoiceTTS("key-1", CLEAR_VOICES["female"], "te", 0.9, transport=httpx.MockTransport(handler))
        audio = b"".join([chunk async for chunk in tts.stream("హలో అండి")])
        await tts.aclose()
        return audio

    audio = asyncio.run(scenario())
    assert abs(len(audio) - 3 * 1600) <= 2 * 160  # about 300 ms at 8 kHz (the filter's first ms is quiet)
    request = seen[0]
    sent = json.loads(request.content)
    assert request.headers["authorization"] == "Bearer key-1"
    assert sent["model"] == CLEAR_TTS_MODEL and sent["voice"] == "marin"
    assert sent["response_format"] == "pcm" and sent["input"] == "హలో అండి"
    assert "Telugu" in sent["instructions"]


def test_voice_says_why_openai_refused():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"code": "insufficient_quota"}})

    async def scenario():
        tts = ClearVoiceTTS("key", "marin", "te", transport=httpx.MockTransport(handler))
        with pytest.raises(RuntimeError, match="429"):
            async for _ in tts.stream("హలో"):
                pass
        await tts.aclose()

    asyncio.run(scenario())


# ---- choosing it per agent --------------------------------------------------


def test_agent_set_to_the_clear_voice_gets_it_on_the_realtime_call(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    from app.models import VoiceTier
    from app.streaming import ws

    monkeypatch.setattr(ws.factory, "use_realtime", lambda tier, mode: True)
    monkeypatch.setattr(ws.factory, "voice_engine", lambda: "openai")
    monkeypatch.setattr(ClearVoiceSession, "connect", lambda self: None)
    monkeypatch.setattr(ws.RealtimeSession, "connect", lambda self: None)
    employee = type("E", (), {"name": "Suma", "language": "te", "voice_tier": VoiceTier.PREMIUM,
                              "script": "You are Suma from Indraam."})()

    def start(extras: dict):
        ctx = ws.CallContext(employee=employee, extras=extras, mode="ai_agent", greeting="", caller_name="Sreeram")
        return ws._start_realtime(ctx)

    clear = start({"voice_engine": "clear", "voice_gender": "male"})
    assert isinstance(clear, ClearVoiceSession) and clear._tts.voice == CLEAR_VOICES["male"]
    assert not isinstance(start({}), ClearVoiceSession)


def test_dashboard_accepts_only_known_voice_engines():
    from app.dashboard_ops import _agent_extras

    assert _agent_extras({"voice_engine": "clear"}) == {"voice_engine": "clear"}
    assert _agent_extras({"voice_engine": "realtime"}) == {"voice_engine": "realtime"}
    assert _agent_extras({"voice_engine": "nonsense"}) == {"voice_engine": "realtime"}
