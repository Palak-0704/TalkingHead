"""Download ARTalk model weights locally for offline inspection or local GPU use."""
import json
import threading
import urllib.request
from pathlib import Path

HF_REPO = "xg-chu/ARTalk"
HF_API = f"https://huggingface.co/api/models/{HF_REPO}"
HF_RESOLVE = f"https://huggingface.co/{HF_REPO}/resolve/main"


class LocalModelManager:
    def __init__(self, models_dir: Path, flame_path: Path):
        self.models_dir = models_dir / "ARTalk"
        self.flame_path = flame_path
        self.lock = threading.Lock()
        self.state = "idle"  # idle | downloading | done | failed
        self.error: str | None = None
        self.current_file: str | None = None
        self.done_files = 0
        self.total_files = 0
        self.bytes_downloaded = 0

    def status(self) -> dict:
        files = []
        if self.models_dir.is_dir():
            for p in sorted(self.models_dir.rglob("*")):
                if p.is_file() and not p.name.endswith(".tmp"):
                    files.append({"name": p.relative_to(self.models_dir).as_posix(), "bytes": p.stat().st_size})
        with self.lock:
            return {
                "state": self.state,
                "error": self.error,
                "current_file": self.current_file,
                "done_files": self.done_files,
                "total_files": self.total_files,
                "bytes_downloaded": self.bytes_downloaded,
                "models_dir": str(self.models_dir),
                "files": files,
                "flame_present": self.flame_path.is_file(),
                "flame_bytes": self.flame_path.stat().st_size if self.flame_path.is_file() else 0,
            }

    def start_download(self) -> dict:
        with self.lock:
            if self.state == "downloading":
                return self.status()
            self.state = "downloading"
            self.error = None
            self.current_file = "Fetching file list from Hugging Face..."
            self.done_files = 0
            self.total_files = 0
            self.bytes_downloaded = 0
        threading.Thread(target=self._run, daemon=True).start()
        return self.status()

    def _run(self) -> None:
        try:
            req = urllib.request.Request(HF_API, headers={"User-Agent": "TalkingHeadStudio/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                info = json.loads(resp.read().decode("utf-8"))
            siblings = [
                s["rfilename"] for s in (info.get("siblings") or [])
                if isinstance(s.get("rfilename"), str) and not s["rfilename"].startswith(".")
            ]
            if not siblings:
                raise RuntimeError(f"No model files found in Hugging Face repo {HF_REPO}.")
            self.models_dir.mkdir(parents=True, exist_ok=True)
            with self.lock:
                self.total_files = len(siblings)
            for rel in siblings:
                target = self.models_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.is_file() and target.stat().st_size > 0:
                    with self.lock:
                        self.done_files += 1
                        self.bytes_downloaded += target.stat().st_size
                    continue
                with self.lock:
                    self.current_file = rel
                tmp = target.with_suffix(target.suffix + ".tmp")
                url = f"{HF_RESOLVE}/{rel}"
                dl_req = urllib.request.Request(url, headers={"User-Agent": "TalkingHeadStudio/1.0"})
                with urllib.request.urlopen(dl_req, timeout=120) as r, tmp.open("wb") as out:
                    while chunk := r.read(1024 * 256):
                        out.write(chunk)
                        with self.lock:
                            self.bytes_downloaded += len(chunk)
                tmp.replace(target)
                with self.lock:
                    self.done_files += 1
            with self.lock:
                self.state = "done"
                self.current_file = None
        except Exception as exc:
            with self.lock:
                self.state = "failed"
                self.error = str(exc)
                self.current_file = None
