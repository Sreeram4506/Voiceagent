"""Live board for one campaign: progress, calls on the line now, outcomes and bookings.

GET /dashboard/campaign-live/{id}         the page (refreshes itself every few seconds)
GET /dashboard/api/campaigns/{id}/live    the JSON it reads
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse

from app.db import SessionLocal
from app.models import Call, CallStatus, Campaign, Lead, LeadStatus
from app.streaming.call_recorder import recording_url

live = APIRouter(prefix="/dashboard", tags=["campaign-live"])

PAGE = Path(__file__).with_name("campaign_live.html")
RECENT_CALLS = 40
IN_FLIGHT = (CallStatus.DIALING, CallStatus.CONNECTED)
IN_FLIGHT_VALUES = {status.value for status in IN_FLIGHT}
PENDING_LEADS = (LeadStatus.NEW, LeadStatus.QUEUED, LeadStatus.CALLING)


def _seconds_since(start: datetime | None) -> int:
    if start is None:
        return 0
    if start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)
    return max(0, int((datetime.now(timezone.utc) - start).total_seconds()))


def _call_row(call: Call, lead: Lead) -> dict:
    live_now = call.status in IN_FLIGHT
    return {
        "id": call.id,
        "phone": lead.phone_e164,
        "name": lead.name or "",
        "status": call.status.value,
        "outcome": call.outcome or "",
        "seconds": _seconds_since(call.connected_at or call.started_at) if live_now else (call.billed_seconds or 0),
        "started": call.started_at.isoformat() if call.started_at else None,
        "summary": call.summary or "",
        "recording": None if live_now else recording_url(call),
    }


def campaign_snapshot(db, tid: int, campaign_id: int) -> dict | None:
    campaign = db.query(Campaign).filter(Campaign.id == campaign_id, Campaign.tenant_id == tid).first()
    if campaign is None:
        return None
    leads = db.query(Lead).filter(Lead.tenant_id == tid, Lead.campaign_id == campaign_id).all()
    lead_by_id = {lead.id: lead for lead in leads}
    since = campaign.launched_at or campaign.created_at
    query = db.query(Call).filter(Call.tenant_id == tid, Call.lead_id.in_(lead_by_id or [0]))
    if since is not None:
        query = query.filter(Call.started_at >= since)
    calls = query.order_by(Call.id.desc()).all()

    outcomes = Counter(call.outcome for call in calls if call.status == CallStatus.COMPLETED and call.outcome)
    rows = [_call_row(call, lead_by_id[call.lead_id]) for call in calls]
    return {
        "campaign": {"id": campaign.id, "name": campaign.name, "status": campaign.status.value},
        "totals": {
            "contacts": len(leads),
            "pending": sum(1 for lead in leads if lead.status in PENDING_LEADS),
            "dialed": len({call.lead_id for call in calls}),
            "reached": len({call.lead_id for call in calls if call.status == CallStatus.COMPLETED}),
            "booked": outcomes.get("appointment_booked", 0),
            "calls": len(calls),
        },
        "call_status": dict(Counter(call.status.value for call in calls)),
        "outcomes": dict(outcomes),
        "live": [row for row in rows if row["status"] in IN_FLIGHT_VALUES],
        "recent": [row for row in rows if row["status"] not in IN_FLIGHT_VALUES][:RECENT_CALLS],
        "booked": [row for row in rows if row["outcome"] == "appointment_booked"],
        "updated": datetime.now(timezone.utc).isoformat(),
    }


@live.get("/api/campaigns/{campaign_id}/live")
def campaign_live_data(request: Request, campaign_id: int):
    from app.dashboard_ops import _require_tid

    tid = _require_tid(request)
    with SessionLocal() as db:
        snapshot = campaign_snapshot(db, tid, campaign_id)
    if snapshot is None:
        return JSONResponse({"error": "Campaign not found"}, status_code=404)
    return snapshot


@live.get("/campaign-live/{campaign_id}", response_class=HTMLResponse)
def campaign_live_page(campaign_id: int):
    return HTMLResponse(PAGE.read_text(encoding="utf-8"))
