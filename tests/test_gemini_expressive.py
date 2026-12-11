"""Gemini's expressive setting (ignoring noise and "mm" sounds) and the voice-delivery prompt."""

import pytest

from app.streaming import factory, vertex_auth
from app.streaming import gemini_live_session as gls
from app.streaming.gemini_live_session import GeminiLiveSession


@pytest.fixture
def env(monkeypatch):
    for name in ("GEMINI_EXPRESSIVE", "GEMINI_BACKEND", "GOOGLE_CLOUD_PROJECT", "GOOGLE_SERVICE_ACCOUNT_JSON"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(factory, "_gemini_location_blocked", False)
    monkeypatch.setattr(vertex_auth, "_cached", None)
    return monkeypatch


def session(style: str = "humanized") -> GeminiLiveSession:
    return GeminiLiveSession("", "Book a site visit.", "te", model="gemini-3.8-live", speaking_style=style)


def test_expressive_settings_are_on_by_default(env):
    setup = session()._setup_message()["setup"]
    assert "enableAffectiveDialog" not in setup["generationConfig"]  # gemini-3.8-live rejects it (1007)
    assert setup["proactivity"] == {"proactiveAudio": True}
    assert "v1alpha" in gls.gemini_url()


def test_expressive_settings_can_be_switched_off(env):
    env.setenv("GEMINI_EXPRESSIVE", "0")
    setup = session()._setup_message()["setup"]
    assert "enableAffectiveDialog" not in setup["generationConfig"]
    assert "proactivity" not in setup
    assert "v1beta" in gls.gemini_url()


def test_vertex_leaves_them_off_until_asked(env):
    env.setenv("GEMINI_BACKEND", "vertex")
    env.setenv("GOOGLE_CLOUD_PROJECT", "suma-prod")
    assert "proactivity" not in session()._setup_message()["setup"]
    env.setenv("GEMINI_EXPRESSIVE", "1")
    assert session()._setup_message()["setup"]["proactivity"] == {"proactiveAudio": True}


def test_humanized_agents_get_voice_delivery_guidance(env):
    assert "# How your voice sounds" in session()._instructions


def test_professional_agents_keep_their_steady_voice(env):
    assert "# How your voice sounds" not in session("professional")._instructions
