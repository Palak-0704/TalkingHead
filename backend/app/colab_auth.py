"""Google Colab CLI authentication (OAuth2 via google-colab-cli keyring) and session helpers."""
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import uuid
from pathlib import Path

GPU_SPECS = [
    {"id": "T4", "label": "NVIDIA T4 GPU (recommended free/pro)"},
    {"id": "L4", "label": "NVIDIA L4 GPU"},
    {"id": "A100", "label": "NVIDIA A100 GPU"},
]

_PENDING_FLOWS: dict[str, object] = {}


def find_colab() -> str | None:
    """Prefer the colab executable inside the current Python venv."""
    exe_name = "colab.exe" if os.name == "nt" else "colab"
    venv_bin = Path(sys.executable).parent / exe_name
    if venv_bin.is_file():
        return str(venv_bin)
    return shutil.which("colab")


def _load_client_config() -> dict:
    from importlib import resources
    cfg_path = os.path.expanduser("~/.config/colab-cli/oauth_config.json")
    if os.path.exists(cfg_path):
        return json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    res = resources.files("colab_cli").joinpath("oauth_config.json")
    if res.is_file():
        return json.loads(res.read_text(encoding="utf-8"))
    raise RuntimeError("Colab CLI oauth_config.json not found.")


def _user_email(token: str) -> str:
    try:
        req = urllib.request.Request(
            "https://www.googleapis.com/oauth2/v2/userinfo",
            headers={"Authorization": f"Bearer {token}"},
        )
        with urllib.request.urlopen(req, timeout=3) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8")).get("email", "")
    except Exception:
        pass
    return ""


def _load_token(colab_auth) -> str | None:
    try:
        raw = colab_auth._get_token_from_keyring()
        if raw:
            return raw
    except Exception:
        pass
    if os.path.exists(colab_auth.LEGACY_TOKEN_PATH):
        return Path(colab_auth.LEGACY_TOKEN_PATH).read_text(encoding="utf-8")
    return None


def _save_token(colab_auth, token_json: str) -> None:
    try:
        colab_auth._save_token_to_keyring(token_json)
        return
    except Exception:
        pass
    p = Path(colab_auth.LEGACY_TOKEN_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(token_json, encoding="utf-8")


def status(settings) -> dict:
    exe = find_colab()
    if not exe:
        return {
            "configured": False,
            "authenticated": False,
            "engine": settings.engine,
            "flame_license_accepted": settings.flame_license_accepted,
            "ready": settings.engine != "colab",
            "setup": "Install google-colab-cli: pip install -r backend/requirements-colab.txt",
        }
    try:
        from colab_cli import auth as colab_auth
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials

        raw = _load_token(colab_auth)
        if not raw:
            return {
                "configured": True, "authenticated": False, "engine": settings.engine,
                "flame_license_accepted": settings.flame_license_accepted,
                "ready": settings.engine != "colab", "problem": "Not signed in",
            }
        creds = Credentials.from_authorized_user_info(json.loads(raw))
        if creds.expired and creds.refresh_token:
            creds.refresh(Request())
            _save_token(colab_auth, creds.to_json())
        if not creds.valid:
            return {
                "configured": True, "authenticated": False, "engine": settings.engine,
                "flame_license_accepted": settings.flame_license_accepted,
                "ready": settings.engine != "colab", "problem": "Token expired; sign in again",
            }
        email = _user_email(creds.token) if creds.token else ""
        return {
            "configured": True,
            "authenticated": True,
            "email": email,
            "engine": settings.engine,
            "flame_license_accepted": settings.flame_license_accepted,
            "ready": (settings.engine != "colab") or settings.flame_license_accepted,
        }
    except Exception:
        return {
            "configured": True, "authenticated": False, "engine": settings.engine,
            "flame_license_accepted": settings.flame_license_accepted,
            "ready": settings.engine != "colab",
            "problem": "Colab sign-in expired or invalid; sign in again",
        }


def start_oauth() -> dict:
    from colab_cli import auth as colab_auth
    from google_auth_oauthlib.flow import InstalledAppFlow

    client_config = _load_client_config()
    flow = InstalledAppFlow.from_client_config(client_config, colab_auth.PUBLIC_SCOPES)
    flow.redirect_uri = colab_auth.REMOTE_REDIRECT_URI
    auth_url, _ = flow.authorization_url(prompt="consent", token_usage="remote")
    state_id = uuid.uuid4().hex[:16]
    _PENDING_FLOWS[state_id] = flow
    if len(_PENDING_FLOWS) > 20:
        _PENDING_FLOWS.pop(next(iter(_PENDING_FLOWS)))
    return {"authorization_url": auth_url, "state_id": state_id}


def finish_oauth(settings, state_id: str, code: str) -> dict:
    from colab_cli import auth as colab_auth

    flow = _PENDING_FLOWS.pop(state_id, None)
    if flow is None:
        raise ValueError("OAuth session expired or invalid. Click Sign in with Google again.")
    code = code.strip()
    if not code:
        raise ValueError("Authorization code is required.")
    flow.oauth2session.scope = None
    token = flow.fetch_token(code=code)
    flow.oauth2session.scope = token.get("scope")
    _save_token(colab_auth, flow.credentials.to_json())
    return status(settings)


def logout(settings) -> dict:
    exe = find_colab()
    if exe:
        subprocess.run([exe, "logout"], capture_output=True, text=True, timeout=15)
    try:
        from colab_cli import auth as colab_auth
        colab_auth._remove_legacy_token()
    except Exception:
        pass
    return status(settings)


def list_sessions(auth: str = "oauth2") -> list[str]:
    exe = find_colab()
    if not exe:
        return []
    cmd = [exe] + (["--auth", auth] if auth else []) + ["sessions"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=20,
                         encoding="utf-8", errors="replace", env={**os.environ, "PYTHONUTF8": "1"})
    lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
    return [ln for ln in lines if "No active sessions" not in ln]


def stop_all_sessions(auth: str = "oauth2", session_name: str = "artalk") -> dict:
    exe = find_colab()
    if not exe:
        return {"stopped": False, "output": "Colab CLI not found."}
    cmd = [exe] + (["--auth", auth] if auth else []) + ["stop", "-s", session_name]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=30,
                         encoding="utf-8", errors="replace", env={**os.environ, "PYTHONUTF8": "1"})
    return {"stopped": res.returncode == 0, "output": (res.stdout + "\n" + res.stderr).strip()}
