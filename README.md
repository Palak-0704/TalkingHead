# Audio to 3D avatar lip sync

Upload audio, get a lip-synced 3D head MP4 video. Model: [xg-chu/ARTalk](https://github.com/xg-chu/ARTalk) using the built-in FLAME mesh.

## Run without a GPU (fake engine)
A ball-shaped placeholder head opens its "mouth" with the volume. Use it to work on the app.

Windows PowerShell, from this folder:

    python -m venv .venv
    .venv\Scripts\pip install -r backend\requirements-dev.txt
    cd backend
    ..\.venv\Scripts\python -m uvicorn app.main:create_app --factory --port 8000

Open http://127.0.0.1:8000. Tests: `..\.venv\Scripts\python -m pytest`

## Run with a Colab GPU (development)
The server uses the Colab CLI installed in `.venv` (tried setup: version 0.8.1 on Windows).
Accept the license at https://flame.is.tue.mpg.de first. In PowerShell from this folder:

    python -m venv .venv
    .venv\Scripts\python -m pip install -r backend\requirements-colab.txt
    .venv\Scripts\colab --auth=oauth2 sessions    # asks you to sign in if needed
    powershell -ExecutionPolicy Bypass -File .\run-colab.ps1

The first job installs packages and downloads about 2 GB, so it takes much longer than later jobs.

The server stops the Colab session on Ctrl+C. Check with `colab sessions`.

## Deploy on Render
The repo includes `Dockerfile` and `render.yaml` for Render:
1. Push this repo to GitHub and create a **Blueprint** (or **Web Service**) on Render.
2. In Render Environment Variables, set `FLAME_LICENSE_ACCEPTED=1` after accepting the license at https://flame.is.tue.mpg.de.
3. Copy the generated `ADMIN_TOKEN` from Render's environment tab — you'll be prompted for it when clicking Colab controls in the **Google Colab** tab.
4. Keep `--workers 1` (already configured) and a persistent disk at `/var/data` (`DATA_DIR=/var/data`).

Settings are environment variables; see `.env.example`. The `.env` file is not loaded automatically.
