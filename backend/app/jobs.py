"""Audio checks, job files on disk, and a single background worker."""
import json
import logging
import queue
import shutil
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.io import wavfile
from scipy.signal import resample_poly

from .avatar import BadAvatar, inspect_glb, inspect_pt
from .motion import save_motion
from .video import render_video

log = logging.getLogger("lipsync")
FORMATS = {"WAV": "wav", "WAVEX": "wav", "MP3": "mp3", "FLAC": "flac", "OGG": "ogg"}


class BadAudio(ValueError):
    pass


class QueueFull(RuntimeError):
    pass


def prepare_audio(data, folder, max_seconds):
    """Keep the original for playback and write 16 kHz mono input.wav for the model."""
    upload = folder / "upload"
    upload.write_bytes(data)
    try:
        info = sf.info(upload)
        if info.format not in FORMATS:
            raise BadAudio("Use a WAV, MP3, FLAC or OGG file.")
        if max_seconds and info.duration > max_seconds:
            raise BadAudio(f"Audio must be at most {max_seconds:g} seconds.")
        audio, rate = sf.read(upload, dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        raise BadAudio("This is not a readable audio file.")
    mono = audio.mean(axis=1)
    if len(mono) < rate // 10:
        raise BadAudio("Audio is too short.")
    if rate != 16000:
        mono = resample_poly(mono, 16000, rate)
    wavfile.write(folder / "input.wav", 16000, (np.clip(mono, -1, 1) * 32767).astype(np.int16))
    upload.rename(folder / f"audio.{FORMATS[info.format]}")


def save_mesh(folder, vertices, faces, fps):
    """int16 vertices (value * scale / 32767) and uint32 faces, little endian."""
    scale = float(np.abs(vertices).max()) or 1.0
    np.round(vertices / scale * 32767).astype("<i2").tofile(folder / "vertices.bin")
    faces.astype("<u4").tofile(folder / "faces.bin")
    meta = {"fps": fps, "frames": len(vertices), "vertices": vertices.shape[1],
            "faces": len(faces), "scale": scale}
    (folder / "meta.json").write_text(json.dumps(meta))


class Jobs:
    def __init__(self, settings, engine):
        self.settings, self.engine = settings, engine
        self.root = settings.data_dir / "jobs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.queue = queue.Queue()
        self.lock = threading.Lock()
        self.status_lock = threading.Lock()
        self.waiting = 0
        self.cancelled: set[str] = set()
        self.thread = threading.Thread(target=self._work, daemon=True)
        # Jobs cut off by a restart can never finish.
        for folder in self.root.iterdir():
            if (self.status(folder.name) or {}).get("status") in ("queued", "running"):
                self._set(folder.name, "failed", "The server restarted. Upload again.")
        self.cleanup()

    def start(self):
        self.thread.start()

    def stop(self):
        self.queue.put(None)
        self.thread.join(timeout=5)
        self.engine.close()

    def folder(self, job_id):
        return self.root / job_id

    def status(self, job_id):
        with self.status_lock:
            try:
                return json.loads((self.folder(job_id) / "status.json").read_text())
            except (OSError, ValueError):
                return None

    def list_all(self) -> list[dict]:
        """List all jobs on disk, newest first."""
        items = []
        for folder in sorted(self.root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if not folder.is_dir():
                continue
            st = self.status(folder.name)
            if not st:
                continue
            style_file = folder / "style.txt"
            items.append({
                **st,
                "has_flame": (folder / "flame.pt").is_file(),
                "has_video": (folder / "video.mp4").is_file(),
                "style": style_file.read_text().strip() if style_file.is_file() else "natural_0",
                "created_at": int(folder.stat().st_mtime),
            })
        return items

    def _set(self, job_id, status, error=None, stage=None):
        folder = self.folder(job_id)
        temp = folder / "status.tmp"
        payload = {"id": job_id, "status": status, "stage": stage, "error": error,
                   "rigged": (folder / "avatar.glb").is_file()}
        with self.status_lock:
            temp.write_text(json.dumps(payload))
            for attempt in range(5):
                try:
                    temp.replace(folder / "status.json")
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.01)

    def submit(self, data, avatar_data=None, style=None, flame_data=None):
        inspection = None
        if avatar_data is not None:
            inspection = inspect_glb(avatar_data)
            if not inspection["eligible"]:
                raise BadAvatar(inspection["reason"])
        if flame_data is not None:
            pt_info = inspect_pt(flame_data)
            if not pt_info["eligible"]:
                raise BadAvatar(pt_info["reason"])
        with self.lock:
            if self.waiting >= self.settings.max_queued_jobs:
                raise QueueFull("The queue is full. Try again shortly.")
            self.waiting += 1
        job_id = uuid.uuid4().hex
        folder = self.folder(job_id)
        try:
            folder.mkdir()
            prepare_audio(data, folder, self.settings.max_audio_seconds)
            if style:
                (folder / "style.txt").write_text(style.strip())
            if flame_data is not None:
                (folder / "flame.pt").write_bytes(flame_data)
            if avatar_data is not None and inspection is not None:
                (folder / "avatar.glb").write_bytes(avatar_data)
                (folder / "avatar.json").write_text(json.dumps(inspection))
            self._set(job_id, "queued")
        except Exception:
            shutil.rmtree(folder, ignore_errors=True)
            with self.lock:
                self.waiting -= 1
            raise
        self.queue.put(job_id)
        return job_id

    def cancel(self, job_id: str) -> str:
        """Cancel a queued job. Returns 'cancelled', 'not_found', or 'not_queued'."""
        with self.lock:
            state = self.status(job_id)
            if not state:
                return "not_found"
            if state["status"] != "queued":
                return "not_queued"
            self.cancelled.add(job_id)
            self._set(job_id, "failed", "Cancelled by user.")
            return "cancelled"

    def delete(self, job_id: str) -> str:
        """Delete a non-running job folder from disk. Returns 'deleted', 'not_found', or 'running'."""
        with self.lock:
            state = self.status(job_id)
            if not state:
                return "not_found"
            if state["status"] == "running":
                return "running"
            if state["status"] == "queued":
                self.cancelled.add(job_id)
            shutil.rmtree(self.folder(job_id), ignore_errors=True)
            return "deleted"

    def _work(self):
        while (job_id := self.queue.get()) is not None:
            with self.lock:
                self.waiting -= 1
                if job_id in self.cancelled:
                    self.cancelled.discard(job_id)
                    continue
            try:
                folder = self.folder(job_id)
                style_file = folder / "style.txt"
                style = style_file.read_text().strip() if style_file.is_file() else None
                self._set(job_id, "running", stage="Creating face motion")
                output = self.engine.generate(
                    folder / "input.wav",
                    folder,
                    style=style,
                    on_stage=lambda msg, jid=job_id: self._set(jid, "running", stage=msg),
                )
                if not isinstance(output, Path):  # a mesh: draw it here
                    if len(output) == 4:
                        vertices, faces, fps, colors = output
                    else:
                        vertices, faces, fps = output
                        colors = None
                    save_mesh(folder, vertices, faces, fps)
                    if (folder / "avatar.glb").is_file():
                        self._set(job_id, "running", stage="Mapping lip sync to avatar")
                        inspection = json.loads((folder / "avatar.json").read_text())
                        save_motion(folder, vertices, fps, inspection)
                    else:
                        self._set(job_id, "running", stage="Rendering video")
                        render_video(vertices, faces, fps, next(folder.glob("audio.*")),
                                     folder / "video.mp4", colors=colors)
                self._set(job_id, "done")
            except Exception as error:
                log.exception("job %s failed", job_id)
                self._set(job_id, "failed", str(error))
            try:
                self.cleanup()
            except OSError:
                log.exception("cleanup failed")  # never stop the worker

    def cleanup(self):
        limit = time.time() - self.settings.job_ttl_hours * 3600
        for folder in self.root.iterdir():
            state = self.status(folder.name)
            if state and state["status"] in ("done", "failed") and folder.stat().st_mtime < limit:
                shutil.rmtree(folder, ignore_errors=True)
