"""Runs on the Colab GPU. The local server uploads this file and calls setup() and run()."""
import hashlib
import subprocess
import sys
import types
import urllib.request
from pathlib import Path

import numpy as np

REPO = Path("/content/ARTalk")
REPO_URL = "https://github.com/xg-chu/ARTalk"
COMMIT = "5571ab00382c8eec08c2743fe222cd549771dfc4"
FLAME_URL = "https://huggingface.co/xg-chu/GAGAvatar/resolve/main/assets/FLAME_with_eye.pt"
FLAME_SHA256 = "b87a1d3513b3df0504f1e1f93bcb85ac01abe4dadf92e75ac08046c4a68403be"
PACKAGES = ["transformers==4.45.1", "einops"]  # torch, scipy and av come with Colab

_runtime = None
_avatar = None
_custom_flame_active = False
RASTER_URL = "https://github.com/xg-chu/diff-gaussian-rasterization"
RASTER_COMMIT = "1ebbb7cfcb907a57a9bb6bf31c5d516f922d1d17"
PYTORCH3D = "git+https://github.com/facebookresearch/pytorch3d@33824be3cbc87a7dd1db0f6a9a9de9ac81b2d0ba"
LOGO_URL = ("https://raw.githubusercontent.com/xg-chu/GAGAvatar/"
            "8aa3ddfcd4416aa2434a0ef4c533fd2a6570bbb6/demos/gagavatar_logo.png")


def _say(message):
    print(f"[lipsync] {message}", flush=True)


def _stub_pytorch3d():
    """ARTalk imports pytorch3d only to render video. We return meshes, so fake it if missing."""
    try:
        import pytorch3d.renderer  # noqa: F401
        return
    except ImportError:
        pass

    def placeholder(attr):
        if attr.startswith("__"):  # Python probes modules for __file__ and friends
            raise AttributeError(attr)
        return type(attr, (), {})

    def stub(name):
        module = types.ModuleType(name)
        module.__getattr__ = placeholder
        sys.modules[name] = module
        return module

    root = stub("pytorch3d")
    for child in ("io", "structures", "renderer"):
        setattr(root, child, stub(f"pytorch3d.{child}"))


def _import_artalk():
    _stub_pytorch3d()
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))


def _install_avatar_renderer():
    """pytorch3d and the Gaussian rasterizer are compiled on Colab: slow, once per session."""
    pip = [sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation"]
    try:
        import pytorch3d.transforms  # noqa: F401  (the stub has no transforms)
    except ImportError:
        _say("building pytorch3d, this can take 20 minutes")
        subprocess.run(pip + ["iopath", PYTORCH3D], check=True)
        for name in [m for m in sys.modules if m.split(".")[0] == "pytorch3d"]:
            del sys.modules[name]  # forget the stub
    try:
        import diff_gaussian_rasterization_32d  # noqa: F401
    except ImportError:
        _say("building the Gaussian rasterizer")
        source = "/content/diff-gaussian-rasterization"
        if not Path(source).exists():
            subprocess.run(["git", "clone", "-q", RASTER_URL, source], check=True)
        subprocess.run(["git", "-C", source, "checkout", "-q", RASTER_COMMIT], check=True)
        subprocess.run(["git", "-C", source, "submodule", "update", "--init", "--recursive"], check=True)
        subprocess.run(pip + [source], check=True)


def setup(flame_license_accepted=False, avatar=False):
    if not flame_license_accepted:
        raise RuntimeError("Accept the license at https://flame.is.tue.mpg.de first.")
    _say("installing packages")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)
    if not (REPO / "artalk").exists():
        _say("downloading ARTalk code")
        git = ["git", "-C", str(REPO)]
        REPO.mkdir(parents=True, exist_ok=True)
        subprocess.run(git + ["init", "-q"], check=True)
        subprocess.run(git + ["fetch", "-q", "--depth", "1", REPO_URL, COMMIT], check=True)
        subprocess.run(git + ["checkout", "-q", "FETCH_HEAD"], check=True)
    if avatar:
        _install_avatar_renderer()
    _import_artalk()
    from artalk.assets import download_assets

    assets = REPO / "assets"
    _say("downloading model weights, about 2 GB the first time")
    download_assets(assets, names={"artalk_wav2vec", "config", "style_natural_0"})
    flame = assets / "FLAME_with_eye.pt"
    uploaded = Path("/content/FLAME_with_eye.pt")
    if uploaded.exists():  # the user's own file; the checksum below still applies
        assets.mkdir(parents=True, exist_ok=True)
        flame.write_bytes(uploaded.read_bytes())
    if not flame.exists() or hashlib.sha256(flame.read_bytes()).hexdigest() != FLAME_SHA256:
        _say("downloading the FLAME head model")
        urllib.request.urlretrieve(FLAME_URL, flame)
        if hashlib.sha256(flame.read_bytes()).hexdigest() != FLAME_SHA256:
            raise RuntimeError("FLAME_with_eye.pt failed its checksum.")
    if avatar:
        _say("downloading the avatar weights")
        download_assets(assets, names={"gagavatar_model", "tracked_avatars"})
        urllib.request.urlretrieve(LOGO_URL, assets / "GAGAvatar" / "gagavatar_logo.png")
    _say("ready")


def _read_wav(path):
    """Newer torchaudio needs extra codecs; the server already sends 16 kHz PCM."""
    import torch
    from scipy.io import wavfile

    rate, data = wavfile.read(path)
    return torch.from_numpy(data.astype(np.float32) / 32768)[None], rate


def _render_avatar(result, avatar_id, audio_path, out_path):
    """Draw the realistic head frame by frame and pipe the frames into ffmpeg."""
    global _avatar
    from artalk.flame_model import FLAMEModel
    from artalk.GAGAvatar import GAGAvatar

    device = _runtime.device
    if _avatar is None:
        _say("loading the avatar renderer")
        flame = FLAMEModel(n_shape=300, n_exp=100, scale=5.0, no_lmks=True,
                           model_path=REPO / "assets" / "FLAME_with_eye.pt")
        _avatar = GAGAvatar().to(device), flame.to(device)
    model, flame = _avatar
    if avatar_id not in model.all_gagavatar_id:
        raise ValueError(f"Unknown avatar {avatar_id!r}. Choose from {sorted(model.all_gagavatar_id)}")
    model.set_avatar_id(avatar_id)
    if hasattr(model, "upper_points"):
        del model.upper_points  # smoothing state from the previous clip
    command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "512x512", "-r", str(result.fps), "-i", "-", "-i", audio_path,
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest",
               "-movflags", "+faststart", out_path]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    for i, motion in enumerate(result.motions.to(device)):
        image = model.forward_expression(model.build_forward_batch(motion[None], flame))[0]
        process.stdin.write((image * 255).byte().permute(1, 2, 0).cpu().numpy().tobytes())
        if i % 100 == 0:
            _say(f"drawing frame {i}")
    process.stdin.close()
    if process.wait() != 0:
        raise RuntimeError("ffmpeg failed on Colab")


def _compose_custom_avatar(flame_path, head_verts):
    """Apply ARTalk's animated 5023-vertex FLAME head onto a full character .pt (hair, body, colors)."""
    import torch
    from scipy.spatial import cKDTree

    ckpt = torch.load(flame_path, map_location="cpu", weights_only=False)
    av = ckpt.get("avatar")
    if not isinstance(av, dict) or "v" not in av or "f" not in av:
        return None

    base_av = av["v"].detach().cpu().numpy().astype(np.float32)
    faces = av["f"].detach().cpu().numpy().astype(np.uint32)
    n_head = head_verts.shape[1]
    if len(base_av) < n_head or len(faces) == 0 or int(faces.max()) >= len(base_av):
        return None

    ref_head = base_av[:n_head]
    # Use rigid upper-head vertices to move hair with the head rotation/translation.
    y_cut = float(np.percentile(ref_head[:, 1], 55))
    z_cut = float(np.percentile(ref_head[:, 2], 70))
    rigid = (ref_head[:, 1] > y_cut) & (ref_head[:, 2] < z_cut)
    ref_r = ref_head[rigid]
    ref_mean = ref_r.mean(axis=0, keepdims=True)
    ref_c = ref_r - ref_mean

    part_id = av["part_id"].detach().cpu().numpy() if "part_id" in av else np.zeros(len(base_av), dtype=np.int64)
    hair_mask = part_id == 1
    subdiv_head_mask = (part_id == 0) & (np.arange(len(base_av)) >= n_head)

    # Interpolate FLAME displacement onto subdivided head vertices (3-NN inverse distance)
    nn_idx = nn_w = None
    if subdiv_head_mask.any():
        dists, nn_idx = cKDTree(ref_head).query(base_av[subdiv_head_mask], k=3)
        w = 1.0 / np.maximum(dists, 1e-6)
        nn_w = (w / w.sum(axis=1, keepdims=True)).astype(np.float32)[..., None]

    frames = len(head_verts)
    out_verts = np.repeat(base_av[None], frames, axis=0)
    out_verts[:, :n_head] = head_verts
    if nn_idx is not None:
        head_deltas = head_verts - ref_head[None]
        for i in range(frames):
            out_verts[i, subdiv_head_mask] = base_av[subdiv_head_mask] + (head_deltas[i, nn_idx] * nn_w).sum(axis=1)

    if hair_mask.any() and rigid.sum() >= 4:
        hair_base = base_av[hair_mask] - ref_mean
        for i, hv in enumerate(head_verts):
            cur_r = hv[rigid]
            cur_mean = cur_r.mean(axis=0, keepdims=True)
            u, _, vt = np.linalg.svd(ref_c.T @ (cur_r - cur_mean))
            rot = vt.T @ u.T
            if np.linalg.det(rot) < 0:
                vt[-1] *= -1
                rot = vt.T @ u.T
            out_verts[i, hair_mask] = hair_base @ rot.T + cur_mean

    colors = None
    vc_tensor = av.get("vertex_colors")
    if vc_tensor is None and isinstance(ckpt.get("appearance"), dict):
        vc_tensor = ckpt["appearance"].get("vertex_colors")
    if vc_tensor is not None:
        vc = vc_tensor.detach().cpu().numpy().astype(np.float32)
        if vc.max() <= 1.5:
            vc = vc * 255.0
        colors = np.clip(np.round(vc), 0, 255).astype(np.uint8)
        if len(colors) != len(out_verts[0]):
            colors = None
    return out_verts, faces, colors


def run(audio_path, out_path, style="natural_0", avatar="mesh", flame_path=None):
    global _runtime, _custom_flame_active
    _import_artalk()
    import shutil
    import artalk.runtime as artalk_runtime
    from artalk.assets import download_assets

    artalk_runtime.load_audio = _read_wav
    assets_flame = REPO / "assets" / "FLAME_with_eye.pt"
    default_flame = Path("/content/FLAME_with_eye_default.pt")
    if assets_flame.exists() and not default_flame.exists() and not _custom_flame_active:
        shutil.copy2(assets_flame, default_flame)

    if flame_path:
        _say("loading custom FLAME .pt model")
        shutil.copy2(flame_path, assets_flame)
        _custom_flame_active = True
        _runtime = None
    elif _custom_flame_active and default_flame.exists():
        shutil.copy2(default_flame, assets_flame)
        _custom_flame_active = False
        _runtime = None

    if _runtime is None:
        _say("loading the model")
        config = artalk_runtime.ARTalkRuntimeConfig(asset_dir=REPO / "assets")
        _runtime = artalk_runtime.ARTalkRuntime(config)
    if style != "default" and style not in _runtime.available_styles():
        download_assets(REPO / "assets", names={f"style_{style}"})
    _say("generating motion")
    # ARTalk stops at 750 frames (30 s) unless told otherwise.
    result = _runtime.generate(audio_path, style_id=style, clip_length=10**9)
    if avatar == "mesh":
        composed = _compose_custom_avatar(flame_path, result.vertices) if flame_path else None
        if composed is not None:
            verts, faces, colors = composed
            payload = {"vertices": verts.astype(np.float16), "faces": faces, "fps": result.fps}
            if colors is not None:
                payload["colors"] = colors
            np.savez_compressed(out_path, **payload)
        else:
            np.savez_compressed(out_path, vertices=result.vertices.astype(np.float16),
                                faces=result.faces, fps=result.fps)
    else:
        _render_avatar(result, avatar, audio_path, out_path)
    _say(f"done: {len(result.vertices)} frames")
