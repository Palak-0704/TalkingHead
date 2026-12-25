# Starts the app on Windows with the real model on a Colab GPU (uses the Colab CLI in .venv).
# Accept the license at https://flame.is.tue.mpg.de before using this.
Set-Location "$PSScriptRoot\backend"
$env:ENGINE = "colab"
$env:AVATAR = "mesh"     # built-in FLAME mesh; set to e.g. "12.jpg" for GAGAvatar
$env:COLAB_AUTH = "oauth2"
$env:FLAME_LICENSE_ACCEPTED = "1"
& "$PSScriptRoot\.venv\Scripts\python.exe" -m uvicorn app.main:create_app --factory --port 8000
