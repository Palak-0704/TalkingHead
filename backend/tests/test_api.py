import io
import json
import os
import struct
import sys
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.io import wavfile

from app.config import Settings
from app.engines import ColabEngine
from app.jobs import Jobs
from app.main import create_app


def wav(seconds=1.0, rate=44100):
    t = np.arange(int(seconds * rate)) / rate
    buffer = io.BytesIO()
    wavfile.write(buffer, rate, (np.sin(2 * np.pi * 220 * t) * 16000).astype(np.int16))
    return buffer.getvalue()


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(Settings(engine="fake", data_dir=tmp_path))) as c:
        yield c


def upload(client, data):
    return client.post("/api/jobs", files={"audio": ("a.wav", data, "audio/wav")})


def wait(client, job_id):
    for _ in range(1200):
        state = client.get(f"/api/jobs/{job_id}").json()
        if state["status"] in ("done", "failed"):
            return state
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_upload_to_mesh(client):
    job = upload(client, wav(2)).json()["id"]
    assert wait(client, job)["status"] == "done"
    meta = client.get(f"/api/jobs/{job}/meta.json").json()
    assert meta["frames"] == 50 and meta["fps"] == 25
    assert len(client.get(f"/api/jobs/{job}/vertices.bin").content) == 50 * meta["vertices"] * 3 * 2
    assert len(client.get(f"/api/jobs/{job}/faces.bin").content) == meta["faces"] * 3 * 4
    assert client.get(f"/api/jobs/{job}/audio").content == wav(2)
    assert b"ftyp" in client.get(f"/api/jobs/{job}/video.mp4").content[:32]
    assert any(j["id"] == job for j in client.get("/api/jobs").json()["jobs"])
    assert client.delete(f"/api/jobs/{job}").status_code == 200
    assert client.get(f"/api/jobs/{job}").status_code == 404
    assert all(j["id"] != job for j in client.get("/api/jobs").json()["jobs"])


def test_render_video_with_vertex_colors(tmp_path):
    from app.video import render_video

    wav_path = tmp_path / "a.wav"
    wav_path.write_bytes(wav(0.3, 16000))
    verts = np.array([[[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.uint32)
    colors = np.array([[200, 100, 50], [200, 100, 50], [200, 100, 50]], dtype=np.uint8)
    out = tmp_path / "colored.mp4"
    render_video(verts, faces, 25, wav_path, out, colors=colors)
    assert out.is_file() and b"ftyp" in out.read_bytes()[:32]


def test_rejects_bad_input(client):
    assert upload(client, b"not audio").status_code == 400
    assert upload(client, wav(0.05, 8000)).status_code == 400  # too short
    assert upload(client, wav(31, 8000)).status_code == 400  # exceeds default 30s limit
    assert client.get("/api/jobs/nope").status_code == 404
    job = upload(client, wav()).json()["id"]
    wait(client, job)
    assert client.get(f"/api/jobs/{job}/status.json").status_code == 404


def test_upload_size_limit(tmp_path):
    with TestClient(create_app(Settings(engine="fake", data_dir=tmp_path, max_upload_mb=1))) as c:
        oversized = b"\x00" * (1024 * 1024 + 1)
        assert upload(c, oversized).status_code == 413


def test_queue_full_returns_429(tmp_path):
    started = threading.Event()
    gate = threading.Event()

    class BlockingEngine:
        name = "blocking"

        def generate(self, wav_path, workdir, **kwargs):
            started.set()
            gate.wait(timeout=5)
            raise RuntimeError("stopped")

        def close(self):
            gate.set()

    jobs = Jobs(Settings(data_dir=tmp_path, max_queued_jobs=1), BlockingEngine())
    jobs.start()
    try:
        jobs.submit(wav(0.5, 8000))
        assert started.wait(timeout=2)
        jobs.submit(wav(0.5, 8000))  # fills the 1-slot queue
        with pytest.raises(Exception, match="queue is full"):
            jobs.submit(wav(0.5, 8000))
    finally:
        gate.set()
        jobs.stop()


def test_cleanup_removes_expired_jobs(tmp_path):
    with TestClient(create_app(Settings(engine="fake", data_dir=tmp_path, job_ttl_hours=1))) as c:
        job = upload(c, wav(0.5, 8000)).json()["id"]
        assert wait(c, job)["status"] == "done"
        folder = tmp_path / "jobs" / job
        old = time.time() - 7200
        os.utime(folder, (old, old))
        # Submitting a new job or running cleanup removes the expired one
        Jobs(Settings(engine="fake", data_dir=tmp_path, job_ttl_hours=1), type("E", (), {"close": lambda self: None})())
        assert not folder.exists()


# A stand-in for the Colab CLI: logs each call and writes the file "download" asks for.
FAKE_CLI = """import sys, numpy as np
args = sys.argv[1:]
open({log!r}, "a").write(args[0] + "\\n")
if args[0] == "status":
    sys.exit(1)
if args[0] == "exec":
    print("LIPSYNC_OK")
if args[0] == "download":
    np.savez(args[-1], vertices=np.zeros((3, 4, 3)), faces=np.zeros((2, 3), int), fps=25)
"""


def test_colab_command_sequence(tmp_path):
    cli, log = tmp_path / "colab_fake.py", tmp_path / "log"
    cli.write_text(FAKE_CLI.format(log=str(log)))
    settings = Settings(engine="colab", data_dir=tmp_path, flame_license_accepted=True,
                        flame_path=tmp_path / "none")
    engine = ColabEngine(settings, command=[sys.executable, str(cli)])
    (tmp_path / "input.wav").write_bytes(wav(rate=16000))
    vertices, faces, fps, colors = engine.generate(tmp_path / "input.wav", tmp_path)
    engine.close()
    assert vertices.shape == (3, 4, 3) and fps == 25 and colors is None
    assert log.read_text().split() == ["status", "new", "upload", "exec", "upload", "exec",
                                       "download", "rm", "rm", "stop"]


def make_glb(gltf_dict: dict) -> bytes:
    raw = json.dumps(gltf_dict).encode("utf-8")
    pad = (4 - len(raw) % 4) % 4
    chunk = raw + b" " * pad
    header = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(chunk))
    chunk_hdr = struct.pack("<II", len(chunk), 0x4E4F534A)
    return header + chunk_hdr + chunk


def test_avatar_inspect_and_rigged_job(client):
    blendshape_glb = make_glb({
        "asset": {"version": "2.0"},
        "meshes": [{"name": "Head", "extras": {"targetNames": ["jawOpen", "mouthFunnel"]}}],
        "nodes": [{"name": "HeadMesh", "mesh": 0}],
    })
    r = client.post("/api/avatars/inspect", files={"avatar": ("head.glb", blendshape_glb, "model/gltf-binary")})
    assert r.status_code == 200
    assert r.json()["eligible"] is True and r.json()["mode"] == "blendshapes"

    job = client.post(
        "/api/jobs",
        files={
            "audio": ("a.wav", wav(1), "audio/wav"),
            "avatar": ("head.glb", blendshape_glb, "model/gltf-binary"),
        },
    ).json()["id"]
    state = wait(client, job)
    assert state["status"] == "done" and state["rigged"] is True
    motion = client.get(f"/api/jobs/{job}/motion.json").json()
    assert motion["mode"] == "blendshapes" and len(motion["blendshapes"]["jawOpen"]) == motion["frames"]
    assert len(motion["headRotation"]) == motion["frames"]
    assert client.get(f"/api/jobs/{job}/avatar.glb").content == blendshape_glb


def test_avatar_inspect_jaw_bone_and_rejects_unrigged(client):
    jaw_glb = make_glb({
        "asset": {"version": "2.0"},
        "meshes": [{"name": "Body"}],
        "nodes": [{"name": "Root"}, {"name": "Jaw"}],
        "skins": [{"joints": [0, 1]}],
    })
    r = client.post("/api/avatars/inspect", files={"avatar": ("jaw.glb", jaw_glb, "model/gltf-binary")})
    assert r.status_code == 200 and r.json()["eligible"] is True and r.json()["mode"] == "jaw_bone"

    static_glb = make_glb({
        "asset": {"version": "2.0"},
        "meshes": [{"name": "Statue"}],
        "nodes": [{"name": "Statue", "mesh": 0}],
    })
    r_bad = client.post("/api/avatars/inspect", files={"avatar": ("statue.glb", static_glb, "model/gltf-binary")})
    assert r_bad.status_code == 200 and r_bad.json()["eligible"] is False

    r_job = client.post(
        "/api/jobs",
        files={
            "audio": ("a.wav", wav(1), "audio/wav"),
            "avatar": ("statue.glb", static_glb, "model/gltf-binary"),
        },
    )
    assert r_job.status_code == 400
    assert client.post("/api/avatars/inspect", files={"avatar": ("bad.glb", b"not glb", "model/gltf-binary")}).status_code == 400


def test_cancel_queued_job_and_style(tmp_path):
    started = threading.Event()
    gate = threading.Event()
    seen_styles = []

    class StyleBlockingEngine:
        name = "blocking"

        def generate(self, wav_path, workdir, style=None, on_stage=None):
            seen_styles.append(style)
            started.set()
            gate.wait(timeout=5)
            raise RuntimeError("stopped")

        def close(self):
            gate.set()

    jobs = Jobs(Settings(data_dir=tmp_path, max_queued_jobs=2), StyleBlockingEngine())
    jobs.start()
    try:
        j1 = jobs.submit(wav(0.5, 8000), style="happy_0")
        assert started.wait(timeout=2)
        j2 = jobs.submit(wav(0.5, 8000))
        assert jobs.cancel(j2) == "cancelled"
        assert jobs.status(j2)["status"] == "failed"
        assert jobs.cancel(j1) == "not_queued"
        assert seen_styles == ["happy_0"]
    finally:
        gate.set()
        jobs.stop()


def make_pt(keys: list[str]) -> bytes:
    import pickle
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("model/data.pkl", pickle.dumps({k: 1 for k in keys}))
    return buf.getvalue()


def test_custom_flame_pt_upload_and_validation(client, tmp_path):
    # Non-.pt extension rejected
    r_ext = client.post(
        "/api/jobs",
        files={"audio": ("a.wav", wav(1), "audio/wav"), "flame_model": ("bad.bin", b"x" * 128, "application/octet-stream")},
    )
    assert r_ext.status_code == 400

    # Tiny/corrupt .pt rejected
    r_small = client.post(
        "/api/jobs",
        files={"audio": ("a.wav", wav(1), "audio/wav"), "flame_model": ("tiny.pt", b"tiny", "application/octet-stream")},
    )
    assert r_small.status_code == 400

    # Non-FLAME .pt rejected by inspect-pt and jobs
    non_flame = make_pt(["some_other_model", "weights"])
    r_insp_bad = client.post(
        "/api/models/inspect-pt",
        files={"flame_model": ("other.pt", non_flame, "application/octet-stream")},
    )
    assert r_insp_bad.status_code == 200 and r_insp_bad.json()["eligible"] is False
    r_job_bad = client.post(
        "/api/jobs",
        files={"audio": ("a.wav", wav(1), "audio/wav"), "flame_model": ("other.pt", non_flame, "application/octet-stream")},
    )
    assert r_job_bad.status_code == 400

    # Valid FLAME .pt accepted by inspect-pt and rendered to video.mp4
    valid_flame = make_pt(["flame_model", "v_template", "f"])
    r_insp_ok = client.post(
        "/api/models/inspect-pt",
        files={"flame_model": ("custom.pt", valid_flame, "application/octet-stream")},
    )
    assert r_insp_ok.status_code == 200 and r_insp_ok.json()["eligible"] is True
    r_ok = client.post(
        "/api/jobs",
        files={"audio": ("a.wav", wav(1), "audio/wav"), "flame_model": ("custom.pt", valid_flame, "application/octet-stream")},
    )
    assert r_ok.status_code == 202
    job = r_ok.json()["id"]
    assert wait(client, job)["status"] == "done"
    assert b"ftyp" in client.get(f"/api/jobs/{job}/video.mp4").content[:32]
    assert any(j["id"] == job for j in client.get("/api/jobs").json()["jobs"])
    assert client.delete(f"/api/jobs/{job}").status_code == 200
    assert client.get(f"/api/jobs/{job}").status_code == 404
    assert all(j["id"] != job for j in client.get("/api/jobs").json()["jobs"])


def test_render_video_with_vertex_colors(tmp_path):
    from app.video import render_video

    wav_path = tmp_path / "a.wav"
    wav_path.write_bytes(wav(0.3, 16000))
    verts = np.array([[[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]]], dtype=np.float32)
    faces = np.array([[0, 1, 2]], dtype=np.uint32)
    colors = np.array([[200, 100, 50], [200, 100, 50], [200, 100, 50]], dtype=np.uint8)
    out = tmp_path / "colored.mp4"
    render_video(verts, faces, 25, wav_path, out, colors=colors)
    assert out.is_file() and b"ftyp" in out.read_bytes()[:32]


def test_colab_status_and_local_models_endpoints(client):
    r1 = client.get("/api/colab/status")
    assert r1.status_code == 200 and r1.json()["ready"] is True and r1.json()["engine"] == "fake"
    r_specs = client.get("/api/colab/specs")
    assert r_specs.status_code == 200 and any(s["id"] == "T4" for s in r_specs.json()["specs"])
    r_gpu = client.post("/api/colab/gpu", json={"gpu": "L4"})
    assert r_gpu.status_code == 200 and r_gpu.json()["gpu"] == "L4"
    r_local = client.get("/api/models/local/status")
    assert r_local.status_code == 200 and r_local.json()["state"] == "idle"
    r_prep = client.post("/api/colab/prepare")
    assert r_prep.status_code == 200 and r_prep.json()["ready"] is True
    r_logs = client.get("/api/colab/logs")
    assert r_logs.status_code == 200 and len(r_logs.json()["logs"]) >= 1


def test_admin_token_protects_colab_controls(tmp_path):
    with TestClient(create_app(Settings(engine="fake", data_dir=tmp_path, admin_token="secret123"))) as c:
        assert c.get("/api/colab/status").json()["admin_required"] is True
        assert c.post("/api/colab/prepare").status_code == 401
        assert c.post("/api/colab/gpu", json={"gpu": "L4"}).status_code == 401
        assert c.post("/api/colab/prepare", headers={"X-Admin-Token": "secret123"}).status_code == 200
        assert c.post("/api/colab/gpu", json={"gpu": "L4"}, headers={"X-Admin-Token": "secret123"}).status_code == 200


def test_colab_needs_license(tmp_path):
    engine = ColabEngine(Settings(data_dir=tmp_path, flame_license_accepted=False))
    with pytest.raises(RuntimeError, match="FLAME_LICENSE_ACCEPTED"):
        engine.generate(tmp_path / "input.wav", tmp_path)
