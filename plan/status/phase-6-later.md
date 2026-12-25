# Phase 6: Later, optional

State: **Not started**

- [ ] Realistic avatar (`GAGAvatar`) — if added later, use prebuilt conda `pytorch3d` (as in `ARtalk_(2).ipynb`, Python 3.9 + `pytorch=2.4.1` + `pytorch3d=0.7.8`) rather than compiling from source via `pip`
- [ ] Choice of speaking style (`ARTALK_STYLE`) exposed in API/UI
- [ ] GPU server deployment (`ENGINE=local` in `engines.py`, plus creating the missing `backend/requirements-gpu.txt` and `backend/gpu_worker/setup.py` referenced by `Dockerfile`)
- [ ] Sign-in, per-user rate limits, and HTTPS reverse proxy
