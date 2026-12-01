"""Login-free, shareable report links for a single campaign or AI agent.

Security model (user-confirmed):
  * Each link carries an HMAC-signed, non-enumerable token.
  * The viewer must also supply a 4-digit passcode (shared separately).
  * Responses are AGGREGATE ONLY — never per-lead PII (no names, phone
    numbers, emails or transcripts).

No database schema change: the token and the passcode are both derived from a
server secret, so links are stable and are revoked by rotating the secret
(`SHARE_SECRET`, else the app's `stream_secret`).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
from collections import Counter
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, JSONResponse
from sqlalchemy import func

from app.config import get_settings
from app.db import SessionLocal
from app.models import (
    AIEmployee,
    Appointment,
    Call,
    CallStatus,
    Campaign,
    Lead,
    LeadStatus,
)

reports = APIRouter(prefix="/report", tags=["report"])

_REPORT_HTML = Path(__file__).parent / "report.html"
_KINDS = {"c": "campaign", "a": "agent"}


# --------------------------------------------------------------------------- #
# Token + passcode (HMAC-derived; no storage)
# --------------------------------------------------------------------------- #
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


# --------------------------------------------------------------------------- #
# Aggregate-only reporting (NO PII)
# --------------------------------------------------------------------------- #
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


# --------------------------------------------------------------------------- #
# Routes (unauthenticated; token + passcode gated)
# --------------------------------------------------------------------------- #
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
