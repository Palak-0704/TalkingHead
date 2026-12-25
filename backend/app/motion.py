"""Extract lip-sync blendshape weights and head rotation from generated mesh frames."""
import json
from pathlib import Path

import numpy as np


def _stabilize_and_rotation(vertices: np.ndarray) -> tuple[np.ndarray, list[list[float]]]:
    """Remove rigid head motion per frame and return (local_vertices, [pitch, yaw, roll])."""
    base = vertices[0]
    y_cut = float(np.percentile(base[:, 1], 55))
    z_cut = float(np.percentile(base[:, 2], 70))
    rigid = (base[:, 1] > y_cut) & (base[:, 2] < z_cut)
    if rigid.sum() < 4:
        return vertices.copy(), [[0.0, 0.0, 0.0] for _ in range(len(vertices))]

    ref = base[rigid]
    ref_mean = ref.mean(axis=0, keepdims=True)
    ref_c = ref - ref_mean

    local = np.empty_like(vertices)
    rotations: list[list[float]] = []
    for i, frame in enumerate(vertices):
        cur = frame[rigid]
        cur_mean = cur.mean(axis=0, keepdims=True)
        cur_c = cur - cur_mean
        u, _, vt = np.linalg.svd(ref_c.T @ cur_c)
        r = vt.T @ u.T
        if np.linalg.det(r) < 0:
            vt[-1] *= -1
            r = vt.T @ u.T
        local[i] = (frame - cur_mean) @ r + ref_mean
        pitch = float(np.arcsin(np.clip(-r[1, 2], -1.0, 1.0)))
        yaw = float(np.arctan2(r[0, 2], r[2, 2]))
        roll = float(np.arctan2(r[1, 0], r[1, 1]))
        rotations.append([round(pitch, 4), round(yaw, 4), round(roll, 4)])
    return local, rotations


def extract_motion(vertices: np.ndarray, fps: int) -> dict:
    """Derive head-stabilized mouth-open, funnel, smile curves, and head rotation."""
    if len(vertices) == 0:
        return {"fps": fps, "frames": 0, "blendshapes": {}, "headRotation": []}

    local, head_rot = _stabilize_and_rotation(vertices)
    base = local[0]
    disp = np.linalg.norm(local - base[None], axis=-1)  # [frames, V]
    activity = disp.max(axis=0)
    front = base[:, 2] > float(np.percentile(base[:, 2], 55))
    thresh = max(float(np.percentile(activity[front] if front.any() else activity, 90)), 1e-6)
    mouth_mask = (activity >= thresh) & front
    if not mouth_mask.any():
        mouth_mask = activity >= max(float(np.percentile(activity, 90)), 1e-6)
    if not mouth_mask.any():
        mouth_mask = np.ones(vertices.shape[1], dtype=bool)

    delta = local[:, mouth_mask] - base[None, mouth_mask]
    mouth_y = base[mouth_mask, 1]
    mid_y = float(np.median(mouth_y))
    upper = mouth_y > mid_y
    lower = ~upper

    if upper.any() and lower.any():
        gap_now = local[:, mouth_mask][:, upper, 1].mean(axis=1) - local[:, mouth_mask][:, lower, 1].mean(axis=1)
        gap_base = float(base[mouth_mask][upper, 1].mean() - base[mouth_mask][lower, 1].mean())
        lip_gap = np.maximum(0.0, gap_now - gap_base)
    else:
        lip_gap = np.maximum(0.0, -delta[..., 1]).mean(axis=1)

    drop = np.maximum(0.0, -delta[..., 1]).mean(axis=1)
    open_raw = 0.75 * lip_gap + 0.25 * drop
    baseline = float(np.percentile(open_raw, 8))
    open_clean = np.maximum(0.0, open_raw - baseline)
    peak_open = max(float(np.percentile(open_clean, 97)), 1e-6)
    jaw_open = np.clip(open_clean / peak_open, 0.0, 1.0)
    jaw_open[jaw_open < 0.08] = 0.0
    jaw_open = np.power(jaw_open, 0.85)

    protrude = np.maximum(0.0, delta[..., 2]).mean(axis=1)
    prot_clean = np.maximum(0.0, protrude - float(np.percentile(protrude, 10)))
    peak_prot = max(float(np.percentile(prot_clean, 97)), 1e-6)
    funnel = np.clip(0.45 * (prot_clean / peak_prot), 0.0, 0.45)
    funnel[jaw_open < 0.05] = 0.0
    smile = np.clip(0.18 * (1.0 - jaw_open) * (jaw_open > 0.1), 0.0, 0.18)

    return {
        "fps": int(fps),
        "frames": int(len(vertices)),
        "blendshapes": {
            "jawOpen": [round(float(v), 4) for v in jaw_open],
            "mouthOpen": [round(float(v), 4) for v in jaw_open],
            "viseme_aa": [round(float(v), 4) for v in jaw_open],
            "mouthFunnel": [round(float(v), 4) for v in funnel],
            "viseme_O": [round(float(v), 4) for v in funnel],
            "mouthSmileLeft": [round(float(v), 4) for v in smile],
            "mouthSmileRight": [round(float(v), 4) for v in smile],
        },
        "headRotation": head_rot,
    }


def save_motion(folder: Path, vertices: np.ndarray, fps: int, inspection: dict) -> None:
    """Save motion.json for browser Three.js rigged-avatar playback."""
    motion = extract_motion(vertices, fps)
    motion["mode"] = inspection["mode"]
    motion["jaw_bone"] = inspection.get("jaw_bone")
    motion["head_bone"] = inspection.get("head_bone")
    (folder / "motion.json").write_text(json.dumps(motion))
