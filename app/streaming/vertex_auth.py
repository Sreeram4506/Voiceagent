"""Gemini Live through Google Cloud Vertex AI instead of the public Gemini API.

The public API refuses some server regions (Render Singapore: "User location is not supported").
Vertex runs Gemini Live from regional endpoints under a Google Cloud project, so the server location
is not checked. Turn it on with GEMINI_BACKEND=vertex and either:

- GOOGLE_SERVICE_ACCOUNT_JSON: the service-account key file's JSON, pasted raw or base64-encoded
  (easiest on Render), or
- Application Default Credentials (GOOGLE_APPLICATION_CREDENTIALS, or `gcloud auth application-default login`).

GOOGLE_CLOUD_PROJECT is the project id (read from the key when not set), GOOGLE_CLOUD_LOCATION the
region (default asia-south1, Mumbai, closest to Indian callers) and GEMINI_VERTEX_MODEL an optional
model id if Vertex names the model differently from GEMINI_LIVE_MODEL.
"""

import base64
import binascii
import json
import os
import threading
from datetime import datetime, timedelta, timezone

SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]
DEFAULT_LOCATION = "asia-south1"
REFRESH_MARGIN = timedelta(minutes=5)  # mint a new token this long before the old one expires
_PATH = "/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent"

_lock = threading.Lock()
_cached = None  # google.auth credentials, reused so each call does not pay for a fresh token


def chosen() -> bool:
    return os.getenv("GEMINI_BACKEND", "").strip().lower() == "vertex"


def service_account_info(raw: str) -> dict:
    """The key file's JSON, pasted as-is or base64-encoded."""
    text = raw.strip()
    if not text.startswith("{"):
        try:
            text = base64.b64decode(text, validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError):
            pass
    try:
        info = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError("GOOGLE_SERVICE_ACCOUNT_JSON is not the service-account key JSON "
                         "(paste the whole key file, or its base64)") from e
    if not isinstance(info, dict):
        raise ValueError("GOOGLE_SERVICE_ACCOUNT_JSON must be a JSON object")
    return info


def _key_info() -> dict | None:
    raw = os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON", "").strip()
    return service_account_info(raw) if raw else None


def project() -> str:
    explicit = os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
    if explicit:
        return explicit
    try:
        info = _key_info()
    except ValueError:
        return ""
    return str((info or {}).get("project_id") or "")


def enabled() -> bool:
    """Vertex is chosen and has a project to bill."""
    return chosen() and bool(project())


def location() -> str:
    return os.getenv("GOOGLE_CLOUD_LOCATION", "").strip() or DEFAULT_LOCATION


def url() -> str:
    region = location()
    host = "aiplatform.googleapis.com" if region == "global" else f"{region}-aiplatform.googleapis.com"
    return f"wss://{host}{_PATH}"


def model_path(model: str) -> str:
    name = os.getenv("GEMINI_VERTEX_MODEL", "").strip() or model
    return f"projects/{project()}/locations/{location()}/publishers/google/models/{name}"


def _load_credentials():
    import google.auth
    from google.oauth2 import service_account

    info = _key_info()
    if info:
        return service_account.Credentials.from_service_account_info(info, scopes=SCOPES)
    credentials, _ = google.auth.default(scopes=SCOPES)
    return credentials


def _fresh(credentials) -> bool:
    if not credentials.token or credentials.expiry is None:
        return False
    expiry = credentials.expiry
    now = datetime.now(timezone.utc).replace(tzinfo=None) if expiry.tzinfo is None else datetime.now(timezone.utc)
    return expiry - now > REFRESH_MARGIN


def access_token() -> str:
    """A bearer token for Vertex, minted once and reused until shortly before it expires (blocking)."""
    global _cached
    with _lock:
        if _cached is None:
            _cached = _load_credentials()
        if not _fresh(_cached):
            from google.auth.transport.requests import Request

            _cached.refresh(Request())
        if not _cached.token:
            raise RuntimeError("Google Cloud credentials returned no access token")
        return _cached.token
