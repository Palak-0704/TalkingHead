import re
import secrets
from contextlib import asynccontextmanager

from fastapi import FastAPI, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import colab_auth
from .avatar import BadAvatar, inspect_glb, inspect_pt
from .config import ROOT, Settings
from .engines import make_engine
from .jobs import BadAudio, Jobs, QueueFull
from .local_models import LocalModelManager


class ColabCallbackBody(BaseModel):
    state_id: str
    code: str


class ColabGpuBody(BaseModel):
    gpu: str | None = None


def create_app(settings=None):
    settings = settings or Settings()
    jobs = Jobs(settings, make_engine(settings))
    models = LocalModelManager(settings.data_dir / "models", settings.flame_path)

    @asynccontextmanager
    async def lifespan(app):
        jobs.start()
        yield
        jobs.stop()

    app = FastAPI(title="Audio to 3D avatar lip sync", lifespan=lifespan)

    def find(job_id):
        state = jobs.status(job_id) if re.fullmatch(r"[0-9a-f]{32}", job_id) else None
        if not state:
            raise HTTPException(404, "No such job.")
        return state

    def _read_limited(upload: UploadFile, max_mb: int, label: str) -> bytes:
        limit = max_mb * 1024 * 1024
        data = upload.file.read(limit + 1 if limit else -1)
        if limit and len(data) > limit:
            raise HTTPException(413, f"{label} is larger than {max_mb} MB.")
        return data

    def _require_admin(x_admin_token: str | None):
        if settings.admin_token and not secrets.compare_digest(x_admin_token or "", settings.admin_token):
            raise HTTPException(401, "Admin token required for Colab controls.")

    @app.get("/api/health")
    def health():
        return {"ok": True, "engine": jobs.engine.name}

    @app.get("/api/colab/status")
    def colab_status():
        res = colab_auth.status(settings)
        res["admin_required"] = bool(settings.admin_token)
        return res

    @app.get("/api/colab/specs")
    def colab_specs():
        return {"specs": colab_auth.GPU_SPECS, "current": settings.colab_gpu}

    @app.post("/api/colab/login")
    def colab_login(x_admin_token: str | None = Header(default=None)):
        _require_admin(x_admin_token)
        try:
            return colab_auth.start_oauth()
        except Exception as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/colab/callback")
    def colab_callback(body: ColabCallbackBody, x_admin_token: str | None = Header(default=None)):
        _require_admin(x_admin_token)
        try:
            return colab_auth.finish_oauth(settings, body.state_id, body.code)
        except ValueError as exc:
            raise HTTPException(400, str(exc))

    @app.post("/api/colab/logout")
    def colab_logout(x_admin_token: str | None = Header(default=None)):
        _require_admin(x_admin_token)
        return colab_auth.logout(settings)

    @app.get("/api/colab/sessions")
    def colab_sessions():
        return {"sessions": colab_auth.list_sessions(settings.colab_auth)}

    @app.post("/api/colab/stop-all")
    def colab_stop_all(x_admin_token: str | None = Header(default=None)):
        _require_admin(x_admin_token)
        res = colab_auth.stop_all_sessions(settings.colab_auth, settings.colab_session)
        if hasattr(jobs.engine, "ready"):
            jobs.engine.ready = False
            jobs.engine.used = False
            with jobs.engine.log_lock:
                jobs.engine.prepare_state = "idle"
            jobs.engine.append_log("Colab session stopped by user.")
        return res

    @app.post("/api/colab/gpu")
    def colab_set_gpu(body: ColabGpuBody, x_admin_token: str | None = Header(default=None)):
        _require_admin(x_admin_token)
        if body.gpu and body.gpu in {g["id"] for g in colab_auth.GPU_SPECS}:
            settings.colab_gpu = body.gpu
        return {"gpu": settings.colab_gpu}

    @app.post("/api/colab/prepare")
    def colab_prepare(x_admin_token: str | None = Header(default=None)):
        _require_admin(x_admin_token)
        if hasattr(jobs.engine, "start_prepare"):
            return jobs.engine.start_prepare()
        return {"state": "ready", "ready": True, "error": None,
                "logs": [f"Using '{jobs.engine.name}' engine (no Colab model load needed)."]}

    @app.get("/api/colab/logs")
    def colab_logs():
        if hasattr(jobs.engine, "get_logs"):
            return jobs.engine.get_logs()
        return {"state": "ready", "ready": True, "error": None,
                "logs": [f"Using '{jobs.engine.name}' engine."]}

    @app.get("/api/models/local/status")
    def local_models_status():
        return models.status()

    @app.post("/api/models/local/download")
    def local_models_download():
        return models.start_download()

    @app.post("/api/avatars/inspect")
    def inspect_avatar(avatar: UploadFile):
        data = _read_limited(avatar, settings.max_avatar_mb, "Avatar")
        try:
            return inspect_glb(data)
        except BadAvatar as error:
            raise HTTPException(400, str(error))

    @app.post("/api/models/inspect-pt")
    def inspect_pt_model(flame_model: UploadFile):
        if not flame_model.filename or not flame_model.filename.lower().endswith(".pt"):
            raise HTTPException(400, "Custom FLAME model must be a .pt file. Please use a different model.")
        data = _read_limited(flame_model, settings.max_avatar_mb, "FLAME model")
        return inspect_pt(data)

    @app.get("/api/jobs")
    def list_jobs():
        return {"jobs": jobs.list_all()}

    @app.post("/api/jobs", status_code=202)
    def create(
        audio: UploadFile,
        avatar: UploadFile | None = None,
        flame_model: UploadFile | None = None,
        style: str | None = Form(None),
    ):
        data = _read_limited(audio, settings.max_upload_mb, "File")
        avatar_data = _read_limited(avatar, settings.max_avatar_mb, "Avatar") if avatar and avatar.filename else None
        flame_data = None
        if flame_model and flame_model.filename:
            if not flame_model.filename.lower().endswith(".pt"):
                raise HTTPException(400, "Custom FLAME model must be a .pt file.")
            flame_data = _read_limited(flame_model, settings.max_avatar_mb, "FLAME model")
        clean_style = style.strip() if style and re.fullmatch(r"[A-Za-z0-9_]+", style.strip()) else None
        try:
            return {"id": jobs.submit(data, avatar_data=avatar_data, style=clean_style, flame_data=flame_data)}
        except (BadAudio, BadAvatar) as error:
            raise HTTPException(400, str(error))
        except QueueFull as error:
            raise HTTPException(429, str(error))

    @app.get("/api/jobs/{job_id}")
    def status(job_id: str):
        return find(job_id)

    @app.delete("/api/jobs/{job_id}")
    def remove(job_id: str):
        find(job_id)
        outcome = jobs.delete(job_id)
        if outcome == "running":
            raise HTTPException(409, "Cannot delete a job while it is running.")
        return {"id": job_id, "deleted": True}

    @app.get("/api/jobs/{job_id}/{name}")
    def result(job_id: str, name: str):
        if find(job_id)["status"] != "done":
            raise HTTPException(409, "The job is not finished.")
        folder = jobs.folder(job_id)
        if name == "audio":
            audio_file = next(folder.glob("audio.*"), None)
            if not audio_file:
                raise HTTPException(404, "No such file.")
            return FileResponse(audio_file)
        if name not in ("meta.json", "vertices.bin", "faces.bin", "video.mp4", "avatar.glb", "motion.json"):
            raise HTTPException(404, "No such file.")
        target = folder / name
        if not target.is_file():
            raise HTTPException(404, "No such file.")
        return FileResponse(target)

    frontend = ROOT / "frontend"
    if (frontend / "index.html").exists():
        app.mount("/", StaticFiles(directory=frontend, html=True))
    return app
