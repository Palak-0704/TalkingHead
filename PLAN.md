# Implementation plan: audio to 3D avatar lip sync

## Scope of version 1
WAV, MP3, FLAC or OGG up to 30 seconds, a standard FLAME head in the browser, play/pause/rotate/zoom.
Not included: live microphone, your own 3D character, photorealistic face, accounts.

## Architecture

```mermaid
flowchart TD
    W[Web page + Three.js viewer] <--> A[FastAPI routes]
    A --> S[Job service: validate, queue, one worker]
    S --> D[(Job store: files on disk)]
    S --> E{InferenceEngine}
    E --> F[fake: no GPU]
    E --> C[colab: Colab CLI, development]
    E --> L[local: GPU server, deployment]
    C --> M[ARTalk + FLAME]
    L --> M
```

## Modules

| Folder | Responsibility | Depends on |
|---|---|---|
| backend/app/api | HTTP only | services |
| backend/app/services | Validation, queue, mesh packing | storage, engines |
| backend/app/storage | Job files | domain |
| backend/app/engines | Where inference runs | domain |
| backend/app/core, domain | Settings, errors, data types | nothing |
| backend/gpu_worker | Code that touches ARTalk | torch, ARTalk |
| frontend/js | api, viewer, main | Three.js |

## API

| Route | Purpose |
|---|---|
| GET /api/health | Server and engine name |
| POST /api/jobs | Upload audio, returns a job id |
| GET /api/jobs/{id} | queued, running, done or failed |
| GET /api/jobs/{id}/meta.json, vertices.bin, faces.bin, audio | Results |

Mesh format: int16 vertices (frames x vertices x 3), value x scale / 32767; uint32 faces.

## Milestones

| # | Milestone | Done when | State |
|---|---|---|---|
| 1 | App with fake engine | Tests pass, upload plays in the browser | Built and tested |
| 2 | Real model on Colab | A real face speaks a 5 second clip in sync | Code written, not run |
| 3 | Real model on a GPU server | Docker image builds and serves a job | Code written, not run |
| 4 | Public release | Checklist below is complete | Not started |
| 5 | Extras | Speaking styles, video export, streaming | Not started |

## Before going public
- [ ] License: FLAME's academic license is non-commercial. Check it, and ARTalk's model assets.
- [ ] HTTPS through a reverse proxy, with request body size limit
- [ ] Sign-in or API key, and per-user rate limits (anyone can currently submit jobs)
- [ ] Privacy notice: uploads are kept for JOB_TTL_HOURS (cleanup runs at start and after jobs)
- [ ] Self-host Three.js instead of the CDN, or accept that dependency
- [ ] More than one server needs a shared queue (e.g. Redis) and object storage
- [ ] Logging, monitoring and backups
