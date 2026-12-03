"""Which speech-to-speech service runs a call."""

import pytest

from app.streaming import factory


@pytest.fixture
def env(monkeypatch):
    for name in ("VA_VOICE_ENGINE", "GEMINI_API_KEY", "OPENAI_API_KEY", "TESTING", "VA_VOICE_PIPELINE"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


def test_gemini_runs_calls_by_default_when_its_key_is_set(env):
    env.setenv("GEMINI_API_KEY", "g")
    assert factory.voice_engine() == "gemini"


def test_openai_runs_calls_when_there_is_no_gemini_key(env):
    env.setenv("OPENAI_API_KEY", "o")
    assert factory.voice_engine() == "openai"
    assert factory.use_realtime("standard", "outbound")


def test_va_voice_engine_openai_overrides_the_gemini_default(env):
    env.setenv("GEMINI_API_KEY", "g")
    env.setenv("VA_VOICE_ENGINE", "OpenAI")
    assert factory.voice_engine() == "openai"


def test_gemini_default_uses_the_live_voice_not_the_relay(env):
    env.setenv("GEMINI_API_KEY", "g")
    assert factory.use_realtime("standard", "outbound")


@pytest.fixture
def unblocked(monkeypatch):
    monkeypatch.setattr(factory, "_gemini_location_blocked", False)


def test_openai_takes_over_when_gemini_rejects_the_server_location(env, unblocked):
    env.setenv("GEMINI_API_KEY", "g")
    env.setenv("OPENAI_API_KEY", "o")
    factory.mark_gemini_location_blocked()
    assert factory.voice_engine() == "openai"
    assert factory.use_realtime("standard", "outbound")


def test_gemini_stays_when_location_blocked_but_no_openai_key(env, unblocked):
    env.setenv("GEMINI_API_KEY", "g")
    factory.mark_gemini_location_blocked()
    assert factory.voice_engine() == "gemini"


def test_explicit_engine_choice_wins_over_location_block(env, unblocked):
    env.setenv("GEMINI_API_KEY", "g")
    env.setenv("OPENAI_API_KEY", "o")
    env.setenv("VA_VOICE_ENGINE", "gemini")
    factory.mark_gemini_location_blocked()
    assert factory.voice_engine() == "gemini"


def test_location_rejection_message_is_recognised():
    from app.streaming.gemini_live_session import is_location_rejection

    assert is_location_rejection(Exception("received 1007 User location is not supported for the API use."))
    assert not is_location_rejection(Exception("connection reset"))
