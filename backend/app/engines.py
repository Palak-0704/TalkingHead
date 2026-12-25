"""An engine turns a 16 kHz mono WAV into (vertices [frames, V, 3], faces [F, 3], fps)."""
import logging
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
from scipy.io import wavfile

log = logging.getLogger("lipsync")
WORKER = Path(__file__).resolve().parents[1] / "gpu_worker" / "worker.py"
FPS = 25


class FakeEngine:
    """No GPU: a ball whose lower half drops with the volume."""
    name = "fake"

    def generate(self, wav, workdir, style=None, on_stage=None):
        rate, audio = wavfile.read(wav)
        audio = audio.astype(np.float32) / 32768
        step = rate // FPS
        frames = max(1, int(np.ceil(len(audio) / step)))
        loud = np.array([np.sqrt(np.mean(audio[i * step:(i + 1) * step] ** 2)) for i in range(frames)])
        loud /= max(float(loud.max()), 1e-6)

        rows, cols = 24, 32
        lat = np.linspace(0, np.pi, rows)
        lon = np.linspace(0, 2 * np.pi, cols, endpoint=False)
        base = np.array([[0.1 * np.sin(a) * np.sin(b), 0.1 * np.cos(a), 0.1 * np.sin(a) * np.cos(b)]
                         for a in lat for b in lon], dtype=np.float32)
        faces = []
        for r in range(rows - 1):
            for c in range(cols):
                a, b = r * cols + c, r * cols + (c + 1) % cols
                faces += [[a, a + cols, b], [b, a + cols, b + cols]]
        vertices = np.repeat(base[None], frames, axis=0)
        mouth = (base[:, 1] < -0.02) & (base[:, 2] > 0.04)
        vertices[:, mouth, 1] -= 0.03 * loud[:, None]
        return vertices, np.array(faces, dtype=np.uint32), FPS

    def close(self):
        pass


def find_colab():
    """Prefer the Colab CLI installed in this virtual environment, then the one on PATH."""
    local = Path(sys.executable).parent / ("colab.exe" if os.name == "nt" else "colab")
    return str(local) if local.is_file() else shutil.which("colab") or "colab"


class ColabEngine:
    """Runs gpu_worker/worker.py on a Colab GPU through the Colab CLI."""
    name = "colab"

    def __init__(self, settings, command=None):
        self.settings = settings
        base = list(command) if isinstance(command, (list, tuple)) else [command or find_colab()]
        self.command = base + (["--auth", settings.colab_auth] if settings.colab_auth else [])
        self.ready = False
        self.used = False
        self.log_lock = threading.Lock()
        self.logs: list[str] = []
        self.prepare_state = "idle"  # idle | running | ready | failed
        self.prepare_error: str | None = None

    def append_log(self, line: str):
        line = line.strip()
        if not line:
            return
        with self.log_lock:
            self.logs.append(line)
            if len(self.logs) > 300:
                self.logs = self.logs[-300:]

    def get_logs(self) -> dict:
        with self.log_lock:
            return {
                "state": self.prepare_state,
                "ready": self.ready,
                "error": self.prepare_error,
                "logs": list(self.logs),
            }

    def start_prepare(self) -> dict:
        with self.log_lock:
            if self.prepare_state == "running":
                return self.get_logs()
            self.prepare_state = "running"
            self.prepare_error = None
            self.logs.clear()

        def _worker():
            try:
                self._prepare()
                with self.log_lock:
                    self.prepare_state = "ready"
            except Exception as exc:
                self.append_log(f"ERROR: {exc}")
                with self.log_lock:
                    self.prepare_state = "failed"
                    self.prepare_error = str(exc)

        threading.Thread(target=_worker, daemon=True).start()
        return self.get_logs()

    def _colab(self, *args, code=None, limit=600, check=True, on_line=None):
        cmd = self.command + list(args)
        env = {**os.environ, "PYTHONUTF8": "1"}
        try:
            if on_line is None:
                done = subprocess.run(cmd, input=code or "", text=True, capture_output=True,
                                      timeout=limit, encoding="utf-8", errors="replace", env=env)
                stdout, stderr, rc = done.stdout, done.stderr, done.returncode
            else:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                        errors="replace", env=env)
                if code:
                    proc.stdin.write(code)
                proc.stdin.close()
                lines = []
                for line in proc.stdout:
                    lines.append(line)
                    on_line(line.rstrip("\r\n"))
                rc = proc.wait(timeout=limit)
                stdout, stderr = "".join(lines), ""
        except FileNotFoundError:
            raise RuntimeError("Colab CLI not found. Run: pip install -r backend/requirements-colab.txt")
        except subprocess.TimeoutExpired:
            raise RuntimeError(f"colab {args[0]} took longer than {limit} seconds")
        if check and rc != 0:
            tail = (stderr or stdout).strip()[-1500:]
            raise RuntimeError(f"colab {args[0]} failed: {tail}")
        return subprocess.CompletedProcess(cmd, rc, stdout, stderr)

    def _exec(self, code, seconds, on_stage=None):
        name = self.settings.colab_session
        prelude = "import sys\nsys.path.insert(0, '/content')\n"

        def handle_line(line):
            self.append_log(line)
            if line.startswith("[lipsync]"):
                msg = line[len("[lipsync]"):].strip()
                log.info("colab: %s", msg)
                if on_stage and msg and not msg.startswith("done:"):
                    on_stage(msg[:80])

        # --timeout is the silence allowed between outputs; the CLI default is only 30 s.
        done = self._colab("exec", "-s", name, "--timeout", str(seconds),
                           code=prelude + code + "print('LIPSYNC_OK')\n", limit=seconds + 120,
                           on_line=handle_line)
        # Do not rely on the exit code alone: the marker shows that the code reached its end.
        if "LIPSYNC_OK" not in done.stdout:
            raise RuntimeError(f"Code on Colab failed: {(done.stdout + done.stderr).strip()[-1500:]}")
        return done

    def _prepare(self, on_stage=None):
        name = self.settings.colab_session
        if not self.settings.flame_license_accepted:
            raise RuntimeError("Accept the license at https://flame.is.tue.mpg.de, "
                               "then set FLAME_LICENSE_ACCEPTED=1.")
        if self._colab("status", "-s", name, check=False).returncode != 0:
            self.ready = False
            if on_stage:
                on_stage("Starting Colab GPU")
            msg = f"Starting Colab GPU session '{name}' ({self.settings.colab_gpu})"
            log.info(msg)
            self.append_log(msg)
            self._colab("new", "-s", name, "--gpu", self.settings.colab_gpu)
        self.used = True
        if not self.ready:
            if on_stage:
                on_stage("Uploading worker to Colab")
            self.append_log(f"Uploading worker script to Colab session '{name}'")
            log.info("Uploading worker script to Colab session %r", name)
            self._colab("upload", "-s", name, str(WORKER), "content/lipsync_worker.py")
            if self.settings.flame_path.is_file():  # use your own head model
                self.append_log(f"Uploading {self.settings.flame_path.name} to Colab")
                self._colab("upload", "-s", name, str(self.settings.flame_path), "content/FLAME_with_eye.pt")
            self.append_log("Setting up ARTalk on Colab (first run downloads ~2 GB)...")
            log.info("Setting up ARTalk on Colab (first run downloads ~2 GB)")
            self._exec("import importlib, lipsync_worker\n"
                       f"importlib.reload(lipsync_worker).setup(flame_license_accepted=True, "
                       f"avatar={self.settings.avatar != 'mesh'})\n", 3600, on_stage=on_stage)
            self.ready = True
            self.append_log("Colab GPU and ARTalk setup ready.")

    def generate(self, wav, workdir, style=None, on_stage=None):
        self._prepare(on_stage=on_stage)
        name = self.settings.colab_session
        job = Path(workdir).name
        mesh = self.settings.avatar == "mesh"
        chosen_style = style or self.settings.style
        custom_flame = Path(workdir) / "flame.pt"
        remote_flame = f"content/{job}_flame.pt" if custom_flame.is_file() else None
        audio, result = f"content/{job}.wav", f"content/{job}.{'npz' if mesh else 'mp4'}"
        local = Path(workdir) / ("result.npz" if mesh else "video.mp4")
        try:
            self._colab("upload", "-s", name, str(wav), audio)
            if remote_flame:
                if on_stage:
                    on_stage("Uploading custom .pt model")
                self._colab("upload", "-s", name, str(custom_flame), remote_flame)
            flame_arg = f", flame_path='/{remote_flame}'" if remote_flame else ""
            self._exec("import lipsync_worker\n"
                       f"lipsync_worker.run('/{audio}', '/{result}', {chosen_style!r}, {self.settings.avatar!r}{flame_arg})\n",
                       7200, on_stage=on_stage)
            self._colab("download", "-s", name, result, str(local))
            if not mesh:
                return local  # Colab already made the video
            with np.load(local) as data:
                colors = data["colors"].astype(np.uint8) if "colors" in data else None
                return (data["vertices"].astype(np.float32), data["faces"].astype(np.uint32),
                        int(data["fps"]), colors)
        except Exception:
            self.ready = False  # set up again next time, the runtime may have been reset
            raise
        finally:
            cleanup_paths = [audio, result] + ([remote_flame] if remote_flame else [])
            for path in cleanup_paths:
                try:
                    self._colab("rm", "-s", name, path, check=False, limit=60)
                except RuntimeError:
                    pass
            if mesh:
                local.unlink(missing_ok=True)

    def close(self):
        if self.used or self.ready or self.prepare_state == "running":
            self.append_log(f"Stopping Colab session '{self.settings.colab_session}'...")
            self._colab("stop", "-s", self.settings.colab_session, check=False, limit=120)
            self.ready = False
            self.used = False
            with self.log_lock:
                self.prepare_state = "idle"
            self.append_log("Colab session stopped.")


def check_colab(settings, command=None, timeout=120):
    """Check Colab CLI authentication and active sessions."""
    if settings.engine != "colab":
        return {
            "ready": True,
            "engine": settings.engine,
            "flame_license_accepted": settings.flame_license_accepted,
            "output": f"Using '{settings.engine}' engine (Colab GPU not required).",
        }
    auth = settings.colab_auth or "oauth2"
    cmd = (list(command) if isinstance(command, (list, tuple)) else [command or find_colab()]) + ["--auth", auth, "sessions"]
    try:
        done = subprocess.run(
            cmd, text=True, capture_output=True, timeout=timeout,
            encoding="utf-8", errors="replace", env={**os.environ, "PYTHONUTF8": "1"},
        )
    except FileNotFoundError:
        return {
            "ready": False,
            "engine": settings.engine,
            "flame_license_accepted": settings.flame_license_accepted,
            "output": "Colab CLI not found. Run: pip install -r backend/requirements-colab.txt",
        }
    except subprocess.TimeoutExpired:
        return {
            "ready": False,
            "engine": settings.engine,
            "flame_license_accepted": settings.flame_license_accepted,
            "output": "Colab sign-in timed out. Try again and complete browser authentication.",
        }
    text = (done.stdout + "\n" + done.stderr).strip() or f"Exit code {done.returncode}"
    return {
        "ready": done.returncode == 0 and settings.flame_license_accepted,
        "signed_in": done.returncode == 0,
        "engine": settings.engine,
        "flame_license_accepted": settings.flame_license_accepted,
        "output": text if settings.flame_license_accepted else f"{text}\nSet FLAME_LICENSE_ACCEPTED=1 after accepting the FLAME license.",
    }


def make_engine(settings):
    if settings.engine == "fake":
        return FakeEngine()
    if settings.engine == "colab":
        return ColabEngine(settings)
    raise ValueError(f"ENGINE must be fake or colab, not {settings.engine!r}")
