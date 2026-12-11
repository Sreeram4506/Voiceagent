"""Shared report surfaces.

Two coexisting, login-free report systems:

1. Per-agent client report (``report_token`` / ``build_report``): the agent's
   details and every call's yes/no outcome, served at ``/dashboard/report`` and
   rendered by ``agent_report.html``. Token-gated; shows per-call detail and
   recording links to whoever holds the link.

2. Per-campaign and per-agent AGGREGATE report (``share_link`` + the ``reports``
   router): an unguessable HMAC token PLUS a 4-digit passcode, serving
   aggregate-only stats (never per-lead PII) at ``/report/{c,a}/{token}`` and
   rendered by ``report.html``. The token and passcode are both derived from a
   server secret, so links are stable and revoked by rotating it (``SHARE_SECRET``,
   else the app's ``stream_secret``).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, JSONResponse
from sqlalchemy import func

from app.config import get_settings
from app.db import SessionLocal
from app.models import (
    AIEmployee,
    AppSetting,
    Appointment,
    Call,
    CallStatus,
    CallTurn,
    Campaign,
    Lead,
    LeadStatus,
)
from app.streaming.call_recorder import recording_path

# =========================================================================== #
# 1) Per-agent client report (#18): per-call detail + recordings, token-gated.
# =========================================================================== #

# How each saved outcome maps to what a client wants to see.
_INTERESTED = {"said_yes", "appointment_booked"}
_NOT_INTERESTED = {"said_no", "do_not_call"}
_NOT_REACHED_STATUS = {CallStatus.NO_ANSWER, CallStatus.BUSY, CallStatus.FAILED, CallStatus.DIALING}

CATEGORIES = ("interested", "not_interested", "maybe", "not_reached")
CATEGORY_LABEL = {
    "interested": "Interested (yes)",
    "not_interested": "Not interested (no)",
    "maybe": "Answered, no clear answer",
    "not_reached": "Not reached",
}


def report_token(employee_id: int) -> str:
    """An unguessable token that lets the agent's own report be opened without a dashboard login."""
    key = get_settings().stream_secret.encode()
    return hmac.new(key, f"report:{int(employee_id)}".encode(), hashlib.sha256).hexdigest()[:32]


def _agent_outcome(call: Call) -> str:
    """The agent's own outcome, read from the summary where the telephony hang-up cause has overwritten it."""
    match = re.search(r"outcome=([a-z_]+)", call.summary or "")
    return match.group(1) if match else (call.outcome or "")


def category(call: Call) -> str:
    answered = (call.billed_seconds or 0) > 0
    if not answered or call.status in _NOT_REACHED_STATUS:
        return "not_reached"
    outcome = _agent_outcome(call)
    if outcome in _INTERESTED:
        return "interested"
    if outcome in _NOT_INTERESTED:
        return "not_interested"
    return "maybe"


def _extras(db, employee: AIEmployee) -> dict:
    row = db.get(AppSetting, f"t{employee.tenant_id}:employee_extras")
    value = row.value if row and isinstance(row.value, dict) else {}
    extra = value.get(str(employee.id), {})
    return extra if isinstance(extra, dict) else {}


def _engine() -> str:
    from app.streaming import factory

    return "Google Gemini" if factory.voice_engine() == "gemini" and factory.gemini_available() else "OpenAI"


def _agent_block(db, employee: AIEmployee, extras: dict) -> dict:
    mode = str(extras.get("agent_mode") or "ai_agent")
    return {
        "id": employee.id,
        "name": employee.name,
        "language": employee.language,
        "mode": mode,
        "mode_label": "Recorded message" if mode == "recorded_audio" else "AI conversation",
        "voice": str(extras.get("voice_gender") or "female").capitalize(),
        "engine": _engine(),
        "style": str(extras.get("speaking_style") or "professional").capitalize(),
        "purpose": (employee.script or "").strip()[:280],
    }


def _caller_words(db, call_id: int) -> str:
    turns = db.query(CallTurn).filter(CallTurn.call_id == call_id, CallTurn.role == "caller").order_by(CallTurn.id).all()
    return " ".join(t.text.strip() for t in turns if t.text and t.text.strip())[:200]


def build_report(db, employee: AIEmployee) -> dict:
    """The agent's details, a yes/no summary, and every call — the whole payload the dashboard page renders."""
    extras = _extras(db, employee)
    calls = db.query(Call).filter(Call.employee_id == employee.id).order_by(Call.id.desc()).all()
    # When each call booked a demo: the call id -> the agreed slot (stored as naive UTC), shown on the page.
    demo_at = {
        row.call_id: row.scheduled_at
        for row in db.query(Appointment.call_id, Appointment.scheduled_at).filter(Appointment.employee_id == employee.id).all()
        if row.call_id
    }
    booked = set(demo_at)

    token = report_token(employee.id)  # the same share token opens each call's recording
    rows, counts = [], dict.fromkeys(CATEGORIES, 0)
    for call in calls:
        cat = category(call)
        counts[cat] += 1
        lead = db.get(Lead, call.lead_id) if call.lead_id else None
        captured = call.captured_fields or {}
        rows.append({
            "id": call.id,
            "name": (lead.name if lead else captured.get("name")) or "—",
            "phone": (lead.phone_e164 if lead else captured.get("phone")) or "—",
            "category": cat,
            "category_label": CATEGORY_LABEL[cat],
            "said": _caller_words(db, call.id),
            "talk_seconds": call.billed_seconds or 0,
            "recording": (f"/dashboard/api/calls/{call.id}/recording?token={token}"
                          if recording_path(call.recording_file) else None),
            "booked": call.id in booked,
            "demo_at": (demo_at[call.id].replace(tzinfo=timezone.utc).isoformat() if call.id in demo_at and demo_at[call.id] else None),
            "at": (call.started_at.replace(tzinfo=timezone.utc).isoformat() if call.started_at else None),
        })

    answered = sum(1 for r in rows if r["talk_seconds"] > 0)
    return {
        "agent": _agent_block(db, employee, extras),
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": {
            "total": len(rows),
            "answered": answered,
            "booked": len(booked & {r["id"] for r in rows}),
            **counts,
        },
        "calls": rows,
    }


# =========================================================================== #
# 2) Per-campaign / per-agent AGGREGATE report: token + 4-digit passcode,
#    login-free, aggregate-only (never per-lead PII).
# =========================================================================== #

reports = APIRouter(prefix="/report", tags=["report"])

_REPORT_HTML = Path(__file__).parent / "report.html"
_KINDS = {"c": "campaign", "a": "agent"}


# ---- Token + passcode (HMAC-derived; no storage) ---- #
def _secret() -> bytes:
    return (
        os.environ.get("SHARE_SECRET")
        or get_settings().stream_secret
        or "dev-share-secret-change-me"
    ).encode()


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _unb64(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def _sign(payload: str) -> str:
    return _b64(hmac.new(_secret(), payload.encode(), hashlib.sha256).digest()[:16])


def make_token(kind: str, tenant_id: int, obj_id: int) -> str:
    payload = f"{kind}:{tenant_id}:{obj_id}"
    return _b64(payload.encode()) + "." + _sign(payload)


def verify_token(token: str):
    """Return (kind, tenant_id, obj_id) for a valid token, else None."""
    try:
        body, sig = token.split(".", 1)
        payload = _unb64(body).decode()
        if not hmac.compare_digest(sig, _sign(payload)):
            return None
        kind, tid, oid = payload.split(":")
        if kind not in _KINDS:
            return None
        return kind, int(tid), int(oid)
    except Exception:
        return None


def make_passcode(kind: str, tenant_id: int, obj_id: int) -> str:
    payload = f"pass:{kind}:{tenant_id}:{obj_id}"
    digest = hmac.new(_secret(), payload.encode(), hashlib.sha256).hexdigest()
    return f"{int(digest, 16) % 10000:04d}"


def share_path(kind: str, tenant_id: int, obj_id: int) -> str:
    return f"/report/{kind}/{make_token(kind, tenant_id, obj_id)}"


def share_link(kind: str, tenant_id: int, obj_id: int) -> dict:
    base = (get_settings().public_url or "").rstrip("/")
    path = share_path(kind, tenant_id, obj_id)
    return {
        "path": path,
        "url": (base + path) if base else path,
        "passcode": make_passcode(kind, tenant_id, obj_id),
    }


# ---- Aggregate-only reporting (NO PII) ---- #
def _rate_per_min() -> float:
    try:
        return float(os.environ.get("CALL_RATE_PER_MIN", "0") or 0)
    except ValueError:
        return 0.0


def _outcomes(query) -> dict:
    counts: Counter = Counter()
    for status, outcome, n in query.with_entities(
        Call.status, Call.outcome, func.count(Call.id)
    ).group_by(Call.status, Call.outcome):
        key = outcome or (status.value if status else "unknown")
        counts[str(key)] += n
    return dict(counts)


def _cost_block(talk_seconds: int) -> dict | None:
    rate = _rate_per_min()
    if rate <= 0:
        return None
    return {"estimated": True, "currency": "INR", "amount": round((talk_seconds / 60.0) * rate, 2)}


def _campaign_lead_ids(db, c: Campaign, tid: int) -> list[int]:
    q = db.query(Lead.id).filter(Lead.tenant_id == tid)
    if c.contact_list_id:
        q = q.filter(Lead.source == f"list:{c.contact_list_id}")
    else:
        q = q.filter((Lead.campaign_id == c.id) | (Lead.source == f"campaign:{c.id}"))
    return [row[0] for row in q.all()]


def _campaign_report(db, c: Campaign, tid: int) -> dict:
    lead_ids = _campaign_lead_ids(db, c, tid)
    contacts = len(lead_ids)
    done = (
        db.query(Lead)
        .filter(
            Lead.tenant_id == tid,
            Lead.id.in_(lead_ids),
            Lead.status.in_([LeadStatus.DONE, LeadStatus.FAILED]),
        )
        .count()
        if lead_ids
        else 0
    )
    calls_q = db.query(Call).filter(Call.tenant_id == tid)
    calls_q = calls_q.filter(Call.lead_id.in_(lead_ids)) if lead_ids else calls_q.filter(False)
    placed = calls_q.count()
    answered = calls_q.filter(Call.status == CallStatus.COMPLETED).count()
    booked = db.query(Appointment).filter(
        Appointment.tenant_id == tid, Appointment.campaign_id == c.id
    ).count()
    talk = int(calls_q.with_entities(func.coalesce(func.sum(Call.billed_seconds), 0)).scalar() or 0)
    avg = int(
        calls_q.filter(Call.billed_seconds > 0)
        .with_entities(func.coalesce(func.avg(Call.billed_seconds), 0))
        .scalar()
        or 0
    )
    emp = db.get(AIEmployee, c.employee_id) if c.employee_id else None
    return {
        "kind": "campaign",
        "title": c.name,
        "code": f"CMP-{c.created_at.year if c.created_at else 2026}-{c.id:03d}",
        "status": c.status.value,
        "language": c.language,
        "agent": emp.name if emp else None,
        "objective": c.objective,
        "launched_at": c.launched_at.isoformat() if c.launched_at else None,
        "kpis": {
            "contacts": contacts,
            "calls_placed": placed,
            "answered": answered,
            "answer_rate": round((answered / placed) * 100, 1) if placed else 0,
            "booked": booked,
            "conversion": round((booked / answered) * 100, 1) if answered else 0,
            "progress": int(round((done / contacts) * 100)) if contacts else 0,
            "talk_seconds": talk,
            "avg_seconds": avg,
        },
        "outcomes": _outcomes(calls_q),
        "cost": _cost_block(talk),
    }


def _agent_report(db, emp: AIEmployee, tid: int) -> dict:
    calls_q = db.query(Call).filter(Call.tenant_id == tid, Call.employee_id == emp.id)
    placed = calls_q.count()
    answered = calls_q.filter(Call.status == CallStatus.COMPLETED).count()
    booked = calls_q.filter(Call.outcome == "appointment_booked").count()
    talk = int(calls_q.with_entities(func.coalesce(func.sum(Call.billed_seconds), 0)).scalar() or 0)
    avg = int(
        calls_q.filter(Call.billed_seconds > 0)
        .with_entities(func.coalesce(func.avg(Call.billed_seconds), 0))
        .scalar()
        or 0
    )
    return {
        "kind": "agent",
        "title": emp.name,
        "code": f"AGT-{emp.id:03d}",
        "status": "active",
        "language": emp.language,
        "agent": emp.name,
        "objective": None,
        "launched_at": None,
        "kpis": {
            "contacts": None,
            "calls_placed": placed,
            "answered": answered,
            "answer_rate": round((answered / placed) * 100, 1) if placed else 0,
            "booked": booked,
            "conversion": round((booked / answered) * 100, 1) if answered else 0,
            "progress": None,
            "talk_seconds": talk,
            "avg_seconds": avg,
        },
        "outcomes": _outcomes(calls_q),
        "cost": _cost_block(talk),
    }


# ---- Routes (unauthenticated; token + passcode gated) ---- #
def _page() -> HTMLResponse:
    return HTMLResponse(_REPORT_HTML.read_text(encoding="utf-8"))


@reports.get("/c/{token}", response_class=HTMLResponse)
def report_campaign_page(token: str):
    return _page()


@reports.get("/a/{token}", response_class=HTMLResponse)
def report_agent_page(token: str):
    return _page()


@reports.post("/api/{kind}/{token}")
def report_data(kind: str, token: str, payload: dict):
    denied = JSONResponse({"error": "Invalid link or passcode."}, status_code=403)
    parsed = verify_token(token)
    if not parsed or parsed[0] != kind:
        return denied
    _, tid, oid = parsed
    supplied = str((payload or {}).get("passcode", "")).strip()
    if not hmac.compare_digest(supplied, make_passcode(kind, tid, oid)):
        return denied
    with SessionLocal() as db:
        if kind == "c":
            obj = db.query(Campaign).filter(Campaign.id == oid, Campaign.tenant_id == tid).first()
            if not obj:
                return denied
            return _campaign_report(db, obj, tid)
        obj = db.query(AIEmployee).filter(AIEmployee.id == oid, AIEmployee.tenant_id == tid).first()
        if not obj:
            return denied
        return _agent_report(db, obj, tid)
