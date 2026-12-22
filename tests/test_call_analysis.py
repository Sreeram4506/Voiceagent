"""The post-call analyser: parsing the model's verdict and skipping calls where nobody talked."""

import json

import httpx

from app.services.call_analysis import analyze_call, parse_analysis, transcript_text


def test_parse_reads_a_full_verdict():
    raw = json.dumps({"interest": "ready", "ready_for_meeting": True, "business": "lab",
                      "questions_asked": ["price?"], "meeting": "Thursday 11 AM", "summary": "Booked."})
    verdict = parse_analysis(raw)
    assert verdict.interest == "ready"
    assert verdict.ready_for_meeting is True
    assert verdict.questions_asked == ("price?",)
    assert verdict.meeting == "Thursday 11 AM"


def test_parse_falls_back_safely_on_bad_json_or_unknown_interest():
    assert parse_analysis("not json").interest == "unknown"
    verdict = parse_analysis(json.dumps({"interest": "maybe", "ready_for_meeting": "yes"}))
    assert verdict.interest == "unknown"
    assert verdict.ready_for_meeting is False  # only a real true counts as ready


def test_silent_call_is_judged_without_the_model():
    def fail(request):  # any request would be a bug
        raise AssertionError("model was called")

    with httpx.Client(transport=httpx.MockTransport(fail)) as client:
        verdict = analyze_call([("agent", "హలో?"), ("caller", "  ")], client)
    assert verdict.interest == "no_conversation"


def test_model_reply_becomes_the_verdict(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    content = json.dumps({"interest": "unsure", "ready_for_meeting": False})

    def reply(request):
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        verdict = analyze_call([("agent", "హలో"), ("caller", "ఆలోచిస్తాను")], client)
    assert verdict.interest == "unsure"


def test_transcript_labels_each_side():
    text = transcript_text([("agent", "హలో"), ("caller", "హా"), ("caller", " ")])
    assert text == "Agent: హలో\nCustomer: హా"
