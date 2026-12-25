"""Inspect binary glTF (.glb) and PyTorch (.pt) avatar files for lip-sync compatibility."""
import io
import json
import pickletools
import struct
import zipfile

GLB_MAGIC = 0x46546C67  # "glTF"
JSON_CHUNK = 0x4E4F534A  # "JSON"

# Common blendshape names used for lip-sync across ARKit, Ready Player Me, VRoid/VRM, and Oculus visemes.
MOUTH_BLENDSHAPES = {
    "jawopen": "jawOpen",
    "mouthopen": "mouthOpen",
    "mouthfunnel": "mouthFunnel",
    "mouthpucker": "mouthPucker",
    "mouthclose": "mouthClose",
    "mouthsmileleft": "mouthSmileLeft",
    "mouthsmileright": "mouthSmileRight",
    "mouthsmile": "mouthSmile",
    "viseme_aa": "viseme_aa",
    "viseme_e": "viseme_E",
    "viseme_i": "viseme_I",
    "viseme_o": "viseme_O",
    "viseme_u": "viseme_U",
    "viseme_sil": "viseme_sil",
    "aa": "aa",
    "oh": "oh",
    "a": "a",
    "o": "o",
}
JAW_OPEN_KEYS = ("jawopen", "mouthopen", "viseme_aa", "aa", "a")
JAW_BONE_KEYS = ("jaw", "chin", "lower_jaw", "lowerjaw", "jaw_bone")
HEAD_BONE_KEYS = ("head", "neck")


class BadAvatar(ValueError):
    pass


def parse_glb_json(data: bytes) -> dict:
    """Parse the JSON chunk of a binary glTF 2.0 (.glb) file."""
    if len(data) < 20:
        raise BadAvatar("File is too small to be a valid GLB model.")
    magic, version, total_len = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC:
        raise BadAvatar("Not a valid GLB file (missing glTF header).")
    if version != 2:
        raise BadAvatar(f"Unsupported glTF version {version}; only glTF 2.0 GLB is supported.")
    if total_len > len(data):
        raise BadAvatar("GLB file is truncated.")
    chunk_len, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != JSON_CHUNK or 20 + chunk_len > len(data):
        raise BadAvatar("GLB file is missing a valid JSON chunk.")
    try:
        return json.loads(data[20:20 + chunk_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BadAvatar("GLB metadata is not valid JSON.") from exc


def _norm(name: str) -> str:
    return name.strip().lower().replace("-", "_").replace(" ", "_")


def inspect_glb(data: bytes) -> dict:
    """Check if a .glb model has the blendshapes or jaw rig required for lip-sync."""
    gltf = parse_glb_json(data)
    meshes = gltf.get("meshes") or []
    if not meshes:
        raise BadAvatar("This GLB contains no 3D meshes.")

    morph_targets: list[str] = []
    seen_morphs: set[str] = set()
    for mesh in meshes:
        names = (mesh.get("extras") or {}).get("targetNames") or []
        if not names:
            for prim in mesh.get("primitives") or []:
                names = (prim.get("extras") or {}).get("targetNames") or []
                if names:
                    break
        for name in names:
            if isinstance(name, str) and name not in seen_morphs:
                seen_morphs.add(name)
                morph_targets.append(name)

    nodes = gltf.get("nodes") or []
    skins = gltf.get("skins") or []
    joint_indices = {idx for skin in skins for idx in (skin.get("joints") or [])}
    bones: list[str] = []
    for idx in sorted(joint_indices):
        if 0 <= idx < len(nodes) and isinstance(nodes[idx].get("name"), str):
            bones.append(nodes[idx]["name"])
    # Fallback: some exports name bones on nodes even if skins are omitted
    if not bones:
        bones = [n["name"] for n in nodes if isinstance(n.get("name"), str)]

    matched_morphs = [m for m in morph_targets if _norm(m) in MOUTH_BLENDSHAPES]
    has_jaw_open = any(_norm(m) in JAW_OPEN_KEYS for m in morph_targets)
    jaw_bone = next((b for b in bones if any(k in _norm(b) for k in JAW_BONE_KEYS)), None)
    head_bone = next((b for b in bones if any(k == _norm(b) or _norm(b).endswith(f":{k}") or _norm(b).endswith(f"_{k}") for k in HEAD_BONE_KEYS)), None)

    if matched_morphs and (has_jaw_open or len(matched_morphs) >= 2):
        mode = "blendshapes"
        eligible = True
        reason = f"Lip-sync ready (blendshapes: {', '.join(matched_morphs[:5])})."
    elif jaw_bone:
        mode = "jaw_bone"
        eligible = True
        reason = f"Lip-sync ready (jaw bone: {jaw_bone})."
    else:
        mode = "unsupported"
        eligible = False
        reason = (
            "This GLB cannot be lip-synced: no mouth/jaw blendshapes (e.g. jawOpen, mouthOpen, viseme_aa) "
            "and no jaw bone found."
        )

    return {
        "eligible": eligible,
        "mode": mode,
        "reason": reason,
        "morph_targets": matched_morphs,
        "total_morph_targets": len(morph_targets),
        "has_skeleton": bool(skins),
        "jaw_bone": jaw_bone,
        "head_bone": head_bone,
    }


def inspect_pt(data: bytes) -> dict:
    """Check if a .pt file is a PyTorch archive containing a FLAME model."""
    if len(data) < 64:
        return {
            "eligible": False,
            "has_character": False,
            "reason": "This .pt file is too small or invalid. Please use a different model.",
        }
    if not zipfile.is_zipfile(io.BytesIO(data)):
        return {
            "eligible": False,
            "has_character": False,
            "reason": "This .pt file is not a standard PyTorch checkpoint. Please use a different model.",
        }
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            pkl_names = [n for n in zf.namelist() if n.endswith("data.pkl")]
            if not pkl_names:
                return {
                    "eligible": False,
                    "has_character": False,
                    "reason": "Missing checkpoint metadata (data.pkl). Please use a different model.",
                }
            raw = zf.read(pkl_names[0])
        strings = {
            arg for op, arg, _ in pickletools.genops(raw)
            if op.name in ("SHORT_BINUNICODE", "BINUNICODE") and isinstance(arg, str) and len(arg) < 60
        }
    except Exception:
        return {
            "eligible": False,
            "has_character": False,
            "reason": "Could not read this .pt file. Please use a different model.",
        }

    has_flame = "flame_model" in strings or ("v_template" in strings and "f" in strings)
    if not has_flame:
        return {
            "eligible": False,
            "has_character": False,
            "reason": "This .pt file does not contain a FLAME head model (missing flame_model / v_template). Please use a different model.",
        }
    has_character = "avatar" in strings and "vertex_colors" in strings
    reason = (
        "Valid FLAME character .pt (includes hair/body/colors)."
        if has_character else
        "Valid FLAME .pt model."
    )
    return {"eligible": True, "has_character": has_character, "reason": reason}
