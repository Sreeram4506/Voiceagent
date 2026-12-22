"""Read a finished call's transcript and judge how the person spoke and whether they are ready for a meeting.

One OpenAI chat request per call, asked to return a fixed JSON shape. Used by the campaign report script; the
result is advice for the sales team, so an unreadable reply becomes an "unknown" verdict rather than an error.
"""

import json
import logging
import os
from dataclasses import dataclass

import httpx

log = logging.getLogger(__name__)

ANALYSIS_MODEL = "gpt-4.1-mini"
OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"
REQUEST_TIMEOUT_S = 60.0
INTEREST_LEVELS = ("ready", "interested", "unsure", "not_interested", "no_conversation")

_SYSTEM = """You review phone calls made by Suma, an AI voice agent selling itself to business owners in Andhra \
Pradesh and Telangana. The transcript is in Telugu mixed with English; the customer's lines came from speech \
recognition, so some words may be misheard: judge by the overall meaning.

Return only JSON with these keys, all text in simple English:
- interest: one of "ready" (wants to go ahead or agreed a meeting), "interested" (positive, asked real questions, \
but no meeting), "unsure" (will think, maybe later), "not_interested" (said no), "no_conversation" (no real talk: \
silent, wrong number, hung up at once)
- ready_for_meeting: true only if the customer clearly wanted a meeting or next step
- business: the customer's business if they said it, else ""
- how_they_spoke: one or two sentences on their tone and attitude (warm, curious, rushed, sceptical, annoyed...)
- questions_asked: list of the customer's questions, short
- objections: list of concerns they raised (price, already have staff, busy...), short
- meeting: the agreed day and time in the customer's words if a meeting was fixed, else ""
- next_step: one short line on what the sales team should do now
- agent_issues: list of things the agent did badly in this call (repeated itself, misheard, too long...), may be empty
- summary: two or three sentences on what happened"""


@dataclass(frozen=True)
class CallAnalysis:
    interest: str
    ready_for_meeting: bool
    business: str
    how_they_spoke: str
    questions_asked: tuple[str, ...]
    objections: tuple[str, ...]
    meeting: str
    next_step: str
    agent_issues: tuple[str, ...]
    summary: str


def transcript_text(turns: list[tuple[str, str]]) -> str:
    """The call as plain lines, "Agent: ..." and "Customer: ...", the way the reviewer model reads it."""
    who = {"agent": "Agent", "assistant": "Agent", "caller": "Customer", "user": "Customer"}
    return "\n".join(f"{who.get(role, role)}: {text}" for role, text in turns if text.strip())


def _as_tuple(value: object) -> tuple[str, ...]:
    return tuple(str(v) for v in value) if isinstance(value, list) else ()


def parse_analysis(raw: str) -> CallAnalysis:
    """The model's JSON as a CallAnalysis; anything missing or malformed falls back to a safe value."""
    try:
        data = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    interest = data.get("interest") if data.get("interest") in INTEREST_LEVELS else "unknown"
    return CallAnalysis(
        interest=interest,
        ready_for_meeting=data.get("ready_for_meeting") is True,
        business=str(data.get("business") or ""),
        how_they_spoke=str(data.get("how_they_spoke") or ""),
        questions_asked=_as_tuple(data.get("questions_asked")),
        objections=_as_tuple(data.get("objections")),
        meeting=str(data.get("meeting") or ""),
        next_step=str(data.get("next_step") or ""),
        agent_issues=_as_tuple(data.get("agent_issues")),
        summary=str(data.get("summary") or ""),
    )


def no_conversation() -> CallAnalysis:
    """The verdict for a call with nothing said by the customer: no model call needed."""
    return parse_analysis(json.dumps({"interest": "no_conversation", "summary": "The customer did not talk."}))


def analyze_call(turns: list[tuple[str, str]], client: httpx.Client) -> CallAnalysis:
    """Judge one call. A call where the customer never spoke is judged without asking the model."""
    if not any(role in ("caller", "user") and text.strip() for role, text in turns):
        return no_conversation()
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set; it is needed to analyse call transcripts.")
    response = client.post(
        OPENAI_CHAT_URL,
        headers={"Authorization": f"Bearer {key}"},
        json={
            "model": ANALYSIS_MODEL,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": _SYSTEM},
                         {"role": "user", "content": transcript_text(turns)}],
        },
        timeout=REQUEST_TIMEOUT_S,
    )
    if response.status_code != 200:
        log.error("call analysis failed: HTTP %s %s", response.status_code, response.text[:300])
        return parse_analysis("{}")
    return parse_analysis(response.json()["choices"][0]["message"]["content"])
