# Phase 2: MP4 output

State: **Done** (verified on real 5,023-vertex FLAME mesh from Colab)

- [x] CPU mesh-to-MP4 renderer (`backend/app/video.py` using OpenCV + `imageio_ffmpeg` H.264/AAC)
- [x] Route `GET /api/jobs/{id}/video.mp4` (`backend/app/main.py`)
- [x] `assets/FLAME_with_eye.pt` placed locally (26.8 MB)
- [x] `ColabEngine._prepare()` uploads `assets/FLAME_with_eye.pt` to `/content/FLAME_with_eye.pt`
- [x] `test_upload_to_mesh` asserts `video.mp4` contains `ftyp` (`backend/tests/test_api.py`)
- [x] Verify `render_frame()` framing, orientation, and CPU render speed on a real 5,023-vertex FLAME mesh (1,501 frames rendered upright and centered in ~45s)
