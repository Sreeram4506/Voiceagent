"""Excel report of finished calls: how each person spoke, whether they are ready, and the booked meetings.

Every call's transcript is judged by app.services.call_analysis. The workbook has three sheets:
Summary (counts), Ready & meetings (the people to follow up first), and All calls (one row per call with the
full transcript).

Usage (pick the calls one way):
    .venv/bin/python scripts/call_report.py --employee 150
    .venv/bin/python scripts/call_report.py --campaign 12
    .venv/bin/python scripts/call_report.py --calls 399,400,401
Reads .env for OPENAI_API_KEY and VA_DATABASE_URL (or set them in the environment).
"""

import argparse
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _load_env() -> None:
    """Fill missing settings from .env without overriding what the shell already set."""
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            name, value = line.split("=", 1)
            os.environ.setdefault(name.strip(), value.strip())


_load_env()

from app.db import SessionLocal  # noqa: E402
from app.models import Appointment, Call, Lead  # noqa: E402
from app.services.call_analysis import CallAnalysis, analyze_call, transcript_text  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
REPORTS_DIR = ROOT / "reports"
INTEREST_LABELS = {
    "ready": "Ready", "interested": "Interested", "unsure": "Unsure", "not_interested": "Not interested",
    "no_conversation": "No conversation", "unknown": "Could not judge",
}
INTEREST_ORDER = list(INTEREST_LABELS)
READY_FILL = PatternFill("solid", fgColor="D9F2E3")
HEADER_FONT = Font(bold=True)
CALL_COLUMNS = [
    ("Call", 8), ("Name", 16), ("Phone", 16), ("Called at (IST)", 18), ("Talk (s)", 9), ("Interest", 15),
    ("Ready for meeting", 10), ("Meeting booked (IST)", 20), ("Business", 20), ("How they spoke", 45),
    ("Questions", 40), ("Objections", 30), ("Next step", 35), ("Summary", 55), ("Agent issues", 40),
    ("Recording", 22), ("Transcript", 90),
]


def _ist(moment: datetime | None) -> str:
    if moment is None:
        return ""
    return moment.replace(tzinfo=timezone.utc).astimezone(IST).strftime("%a %d %b %Y, %I:%M %p")


def _select_calls(db, args: argparse.Namespace) -> list[Call]:
    query = db.query(Call)
    if args.calls:
        ids = [int(part) for part in args.calls.split(",") if part.strip()]
        query = query.filter(Call.id.in_(ids))
    elif args.employee:
        query = query.filter(Call.employee_id == args.employee)
    else:
        lead_ids = [lead.id for lead in db.query(Lead.id).filter(Lead.campaign_id == args.campaign)]
        query = query.filter(Call.lead_id.in_(lead_ids))
    return query.order_by(Call.id).all()


def _row(db, call: Call, verdict: CallAnalysis, turns: list[tuple[str, str]]) -> list:
    lead = db.get(Lead, call.lead_id) if call.lead_id else None
    booking = db.query(Appointment).filter(Appointment.call_id == call.id).order_by(Appointment.id.desc()).first()
    meeting = _ist(booking.scheduled_at) if booking else verdict.meeting
    return [
        call.id, lead.name if lead else "", lead.phone_e164 if lead else "", _ist(call.started_at),
        call.billed_seconds, INTEREST_LABELS[verdict.interest], "Yes" if verdict.ready_for_meeting else "No",
        meeting, verdict.business, verdict.how_they_spoke, "\n".join(verdict.questions_asked),
        "\n".join(verdict.objections), verdict.next_step, verdict.summary, "\n".join(verdict.agent_issues),
        call.recording_file or "", transcript_text(turns),
    ]


def _write_sheet(sheet, rows: list[list]) -> None:
    sheet.append([name for name, _ in CALL_COLUMNS])
    for cell in sheet[1]:
        cell.font = HEADER_FONT
    for index, (_, width) in enumerate(CALL_COLUMNS, start=1):
        sheet.column_dimensions[sheet.cell(1, index).column_letter].width = width
    for row in rows:
        sheet.append(row)
        if row[6] == "Yes":
            for cell in sheet[sheet.max_row]:
                cell.fill = READY_FILL
    for line in sheet.iter_rows(min_row=2):
        for cell in line:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    sheet.freeze_panes = "C2"


def _write_summary(sheet, rows: list[list]) -> None:
    counts = Counter(row[5] for row in rows)
    sheet.append(["Calls analysed", len(rows)])
    sheet.append(["Ready for a meeting", sum(row[6] == "Yes" for row in rows)])
    sheet.append(["Meetings booked", sum(bool(row[7]) for row in rows)])
    sheet.append([])
    sheet.append(["Interest", "Calls"])
    for key in INTEREST_ORDER:
        label = INTEREST_LABELS[key]
        if counts[label]:
            sheet.append([label, counts[label]])
    for cell in sheet["A"]:
        cell.font = HEADER_FONT
    sheet.column_dimensions["A"].width = 24


def build_report(args: argparse.Namespace) -> Path:
    rows: list[list] = []
    with SessionLocal() as db, httpx.Client() as client:
        calls = _select_calls(db, args)
        if not calls:
            sys.exit("No calls matched.")
        for call in calls:
            turns = [(turn.role, turn.text) for turn in call.turns]
            verdict = analyze_call(turns, client)
            rows.append(_row(db, call, verdict, turns))
            print(f"call {call.id}: {verdict.interest}, ready={verdict.ready_for_meeting}")
    workbook = Workbook()
    _write_summary(workbook.active, rows)
    workbook.active.title = "Summary"
    _write_sheet(workbook.create_sheet("Ready & meetings"), [r for r in rows if r[6] == "Yes" or r[7]])
    _write_sheet(workbook.create_sheet("All calls"), rows)
    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / f"call_report_{datetime.now(IST):%Y%m%d_%H%M}.xlsx"
    workbook.save(path)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--employee", type=int, help="every call made by this agent")
    group.add_argument("--campaign", type=int, help="every call to this campaign's contacts")
    group.add_argument("--calls", help="comma-separated call ids")
    print(build_report(parser.parse_args()))


if __name__ == "__main__":
    main()
