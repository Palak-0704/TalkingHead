import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def env(name, default, cast=str):
    return field(default_factory=lambda: cast(os.environ.get(name, default)))


@dataclass
class Settings:
    engine: str = env("ENGINE", "fake")
    data_dir: Path = env("DATA_DIR", str(ROOT / "data"), Path)
    max_upload_mb: int = env("MAX_UPLOAD_MB", "20", int)  # 0 = no limit
    max_avatar_mb: int = env("MAX_AVATAR_MB", "50", int)  # 0 = no limit
    max_audio_seconds: float = env("MAX_AUDIO_SECONDS", "30", float)  # 0 = no limit
    max_queued_jobs: int = env("MAX_QUEUED_JOBS", "5", int)
    job_ttl_hours: float = env("JOB_TTL_HOURS", "24", float)
    flame_path: Path = env("FLAME_PATH", str(ROOT / "assets" / "FLAME_with_eye.pt"), Path)
    colab_session: str = env("COLAB_SESSION", "artalk")
    colab_gpu: str = env("COLAB_GPU", "T4")
    colab_auth: str = env("COLAB_AUTH", "")
    avatar: str = env("AVATAR", "mesh")  # "mesh", or a GAGAvatar id such as "12.jpg"
    style: str = env("ARTALK_STYLE", "natural_0")
    flame_license_accepted: bool = env("FLAME_LICENSE_ACCEPTED", "0", lambda v: v.strip() == "1")
    admin_token: str = env("ADMIN_TOKEN", "")
