# Phase 3: First Colab mesh run

State: **Done** (verified end-to-end on Colab T4 with 60s `sample-speech-1m.mp3`)

- [x] Fix `run-colab.ps1`: change `$env:AVATAR = "12.jpg"` to `$env:AVATAR = "mesh"` so it uses the built-in FLAME mesh and skips the ~20-minute `pytorch3d` build
- [x] Update `backend/colab_test.py` so mesh-only is the default (`--avatar` optional for GAGAvatar)
- [x] Accept the FLAME license at https://flame.is.tue.mpg.de and set `FLAME_LICENSE_ACCEPTED=1`
- [x] Authenticate Colab CLI on Windows: `.venv\Scripts\colab --auth=oauth2 sessions`
- [x] Run a clip on a Colab T4 via `ColabEngine` (60s MP3 -> 1,501 frames in ~146s including cold-start setup)
- [x] Verify ARTalk runs cleanly on Colab's Python/PyTorch with `_stub_pytorch3d()` and `_read_wav` (no missing `pytorch3d` attributes or `tomllib`/codec issues)
- [x] Check generated `video.mp4` framing and CPU render time (~45s for 1,501 frames, upright centered FLAME head)
