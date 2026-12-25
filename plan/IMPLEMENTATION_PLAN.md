# Implementation plan: Audio to 3D Mesh Lip-Sync Video (ARTalk + Colab)

This is the upgraded plan for the current backend-first scope, aligned with the actual codebase and lessons from `ARtalk_(2).ipynb`.

## Goal
Build an AI avatar lip-syncing backend (with a minimal web UI) where:
1. A user uploads an audio file (`WAV`, `MP3`, `FLAC`, or `OGG`).
2. The FastAPI backend validates/normalizes the audio to 16 kHz mono WAV and queues a job.
3. `ColabEngine` sends the audio and `FLAME_with_eye.pt` to a Google Colab T4 GPU via `google-colab-cli`.
4. `gpu_worker/worker.py` loads **ARTalk** (from Hugging Face / GitHub) and runs lip-sync inference on the **built-in FLAME 3D mesh** (`AVATAR=mesh`).
5. The backend downloads the mesh frames (`vertices`, `faces`, `fps`), renders them with the original audio into an `MP4` video, and serves it to the user.

## Architecture & Key Decisions
| Topic | Decision | Notes |
|---|---|---|
| Input | `WAV`, `MP3`, `FLAC`, `OGG` | Normalized to 16 kHz mono PCM `input.wav`; set safe default limits (`MAX_UPLOAD_MB=20`, `MAX_AUDIO_SECONDS=30`) in `config.py` |
| Inference | ARTalk (`xg-chu/ARTalk`) on Colab T4 | Uses `_stub_pytorch3d()` in `worker.py` so `mesh` mode skips compiling `pytorch3d` (which failed/took 20+ min via `pip` in `ARtalk_(2).ipynb`) |
| Avatar | Built-in FLAME mesh (`AVATAR=mesh`) | `assets/FLAME_with_eye.pt` (26.8 MB) is already present locally and uploaded to Colab |
| Audio loading on Colab | `_read_wav` via `scipy.io.wavfile` | Monkey-patches `artalk_runtime.load_audio` to avoid `torchaudio` codec issues on Colab |
| Video rendering | `backend/app/video.py` (`512x512`, 25 fps, H.264/AAC) | CPU painter's-algorithm renderer + `imageio_ffmpeg`; verify framing & speed on 5,023-vertex FLAME output |
| Queue & storage | Single-worker thread + disk store (`data/jobs/`) | Atomic writes (`status.tmp` -> `status.json`, `video.tmp.mp4` -> `video.mp4`), startup recovery, TTL cleanup |
| Dev without GPU | `ENGINE=fake` | Ball-shaped placeholder mesh for fast local API/UI testing |

## Flow
```text
Browser -> FastAPI (POST /api/jobs) -> prepare_audio (16 kHz mono WAV)
  -> Job Queue (single worker) -> ColabEngine (google-colab-cli)
  -> Colab T4: worker.py (ARTalk + FLAME_with_eye.pt, AVATAR=mesh) -> result.npz
  -> Local: render_video() + ffmpeg -> video.mp4 -> Browser (<video> + download)
```

## Phases
| Phase | Focus | Current State |
|---|---|---|
| [1. Backend core](status/phase-1-backend.md) | FastAPI routes, audio prep, job queue, `FakeEngine`, `ColabEngine`, `worker.py` | Code complete; needs test run on Windows |
| [2. MP4 output](status/phase-2-mp4.md) | CPU mesh-to-MP4 renderer, `/video.mp4` route, `FLAME_with_eye.pt` upload | Code complete (tested with `FakeEngine`); needs real FLAME mesh check |
| [3. First Colab mesh run](status/phase-3-colab.md) | Fix `run-colab.ps1` to `mesh`, run 5s clip on real T4, verify ARTalk & FLAME render | **Next up** (code written, not yet run on Colab) |
| [4. Frontend](status/phase-4-frontend.md) | Landing, upload, progress polling, MP4 playback/download | Written; needs browser verification with Colab output |
| [5. Backend hardening & tests](status/phase-5-testing.md) | Safe defaults in `config.py`, Colab disconnect/log handling, Windows tests, docs sync | Partly done; needs hardening after Phase 3 |
| [6. Later, optional](status/phase-6-later.md) | Photorealistic GAGAvatar (conda `pytorch3d`), speaking styles, `ENGINE=local` Docker, auth/HTTPS | Not started |

## Status
See [status/STATUS.md](status/STATUS.md) and each `status/phase-*.md` file for detailed checklists.
