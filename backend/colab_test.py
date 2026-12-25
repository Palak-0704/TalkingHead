"""Test the model on a Colab GPU with one command, showing Colab's output live.

    python backend/colab_test.py path/to/audio.mp3
    python backend/colab_test.py path/to/audio.mp3 --avatar 12.jpg
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from scipy.io import wavfile

from app.config import ROOT, Settings
from app.engines import WORKER, find_colab
from app.jobs import prepare_audio
from app.video import render_video

settings = Settings()
AUTH = settings.colab_auth or "oauth2"
COLAB = [find_colab(), "--auth", AUTH]
NAME = settings.colab_session
ENV = {**os.environ, "PYTHONUTF8": "1"}


def colab(*args, code=None, check=True):
    done = subprocess.run(COLAB + list(args), input=code, text=True, encoding="utf-8", env=ENV)
    if check and done.returncode != 0:
        sys.exit(f"FAILED: colab {args[0]} (see the messages above)")
    return done.returncode


def remote(code):
    colab("exec", "-s", NAME, "--timeout", "3600",
          code="import sys\nsys.path.insert(0, '/content')\nimport lipsync_worker\n" + code)


def fetch(source, target):
    target.unlink(missing_ok=True)
    colab("download", "-s", NAME, source, str(target))
    if not target.is_file():
        sys.exit(f"FAILED: {target.name} was not made (see the error above)")
    print(f"OK: {target}")


def main():
    parser = argparse.ArgumentParser(description="Test ARTalk on a Colab GPU.")
    parser.add_argument("audio", help="Path to input audio file (WAV, MP3, FLAC, OGG)")
    parser.add_argument("--avatar", default="mesh", help="Avatar mode: 'mesh' (default) or a GAGAvatar id")
    args = parser.parse_args()

    out = ROOT / "data" / "colab_test"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("audio.*"):
        old.unlink()
    prepare_audio(Path(args.audio).read_bytes(), out, 0)
    rate, samples = wavfile.read(out / "input.wav")
    wavfile.write(out / "input.wav", rate, samples[:5 * rate])  # first 5 seconds only

    print("== 1/5 Colab GPU session", flush=True)
    if colab("status", "-s", NAME, check=False) != 0:
        colab("new", "-s", NAME, "--gpu", settings.colab_gpu)
    print("== 2/5 Uploading files", flush=True)
    colab("upload", "-s", NAME, str(WORKER), "content/lipsync_worker.py")
    if settings.flame_path.is_file():
        colab("upload", "-s", NAME, str(settings.flame_path), "content/FLAME_with_eye.pt")
    colab("upload", "-s", NAME, str(out / "input.wav"), "content/test.wav")

    print("== 3/5 Loading ARTalk", flush=True)
    remote("lipsync_worker.setup(flame_license_accepted=True)\n")
    print("== 4/5 Testing the model (built-in FLAME mesh)", flush=True)
    remote("lipsync_worker.run('/content/test.wav', '/content/test.npz')\n")
    fetch("content/test.npz", out / "mesh.npz")
    import numpy as np
    with np.load(out / "mesh.npz") as data:
        render_video(data["vertices"].astype(np.float32), data["faces"].astype(np.uint32),
                     int(data["fps"]), next(out.glob("audio.*")), out / "mesh.mp4")
    print(f"OK: {out / 'mesh.mp4'}")

    if args.avatar != "mesh":
        print(f"== 5/5 Realistic avatar ({args.avatar}, slow the first time)", flush=True)
        remote("import importlib\n"
               "lipsync_worker.setup(flame_license_accepted=True, avatar=True)\n"
               "importlib.invalidate_caches()\n"
               f"lipsync_worker.run('/content/test.wav', '/content/test.mp4', avatar={args.avatar!r})\n")
        fetch("content/test.mp4", out / "avatar.mp4")
    print(f"All steps passed. Stop the GPU when done: .venv\\Scripts\\colab --auth={AUTH} stop -s {NAME}")


if __name__ == "__main__":
    main()
