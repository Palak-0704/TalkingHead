# Phase 1: Backend core

State: **Done** (7/7 backend tests passing on Windows)

- [x] API routes (`backend/app/main.py`: `/api/health`, `POST /api/jobs`, `GET /api/jobs/{id}`, `GET /api/jobs/{id}/{name}`)
- [x] Audio validation, 16 kHz mono WAV resampling, disk job store, atomic `status.json`, startup recovery, and TTL cleanup (`backend/app/jobs.py`)
- [x] Environment-based configuration (`backend/app/config.py`, `.env.example`)
- [x] `FakeEngine` and `ColabEngine` (`backend/app/engines.py`)
- [x] Colab GPU worker script with `_stub_pytorch3d()`, ARTalk checkout, HF weight download, and `_read_wav` (`backend/gpu_worker/worker.py`)
- [x] Basic API & license tests (`backend/tests/test_api.py`)
- [x] Run `pytest` on Windows locally (`..\.venv\Scripts\python.exe -m pytest -v` -> 7 passed)
