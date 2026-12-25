# Phase 5: Backend hardening & tests

State: **Mostly done** (needs live Colab disconnect test)

- [x] Set safe default limits in `backend/app/config.py` (`max_upload_mb=20`, `max_audio_seconds=30` instead of `0`)
- [x] Log Colab `[lipsync]` progress messages and session stages in `ColabEngine`
- [x] Enable `test_colab_command_sequence` on Windows (`[sys.executable, str(cli)]`)
- [x] Add tests for `413` (`max_upload_mb`), `429` (`max_queued_jobs`), `max_audio_seconds`, short-audio `400`, and `Jobs.cleanup()`
- [ ] Test Colab disconnect / runtime reset recovery between jobs
- [x] Update `README.md` to match the MP4 + built-in FLAME mesh architecture
