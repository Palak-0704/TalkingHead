"""Draw mesh frames with a simple CPU renderer and join them with the audio into an MP4."""
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

SIZE, DRAW = 512, 1024  # draw large, then shrink to smooth the edges
BACKGROUND = (32, 24, 20)  # BGR
SKIN = np.array([170, 185, 215], dtype=np.float32)
LIGHT = np.array([0.3, 0.4, 0.87], dtype=np.float32)


def render_frame(vertices, faces, center, scale, face_bgr=None, draw=DRAW):
    """Front view: x right, y up, z towards the viewer."""
    image = np.full((draw, draw, 3), BACKGROUND, dtype=np.uint8)
    if len(faces) == 0:
        return image if draw == SIZE else cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    points = np.nan_to_num((vertices - center) * scale, copy=False)
    triangles = points[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    normals[normals[:, 2] < 0] *= -1
    shade = 0.25 + 0.75 * np.clip(normals @ (LIGHT / np.linalg.norm(LIGHT)), 0, 1)
    screen = np.empty(triangles.shape[:2] + (2,), dtype=np.int32)
    screen[..., 0] = np.round(draw / 2 + triangles[..., 0])
    screen[..., 1] = np.round(draw / 2 - triangles[..., 1])
    base_colors = face_bgr if face_bgr is not None else SKIN
    colors = (base_colors * shade[:, None]).astype(int).tolist()

    for i in np.argsort(triangles[..., 2].mean(axis=1)):  # far to near
        cv2.fillConvexPoly(image, screen[i], colors[i])
    if draw == SIZE:
        return image
    return cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def render_video(vertices, faces, fps, audio, out, colors=None):
    draw = SIZE if len(faces) > 30000 else DRAW
    low, high = vertices[0].min(axis=0), vertices[0].max(axis=0)
    center = (low + high) / 2
    scale = 0.8 * draw / max(float((high - low)[:2].max()), 1e-6)
    face_bgr = colors[faces].mean(axis=1)[:, ::-1].astype(np.float32) if colors is not None else None
    temp = out.with_name("video.tmp.mp4")
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{SIZE}x{SIZE}", "-r", str(fps),
               "-i", "-", "-i", str(audio), "-c:v", "libx264", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-movflags", "+faststart", str(temp)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for frame in vertices:
            process.stdin.write(render_frame(frame, faces, center, scale, face_bgr=face_bgr, draw=draw).tobytes())
    except OSError:
        pass  # ffmpeg stopped early; its message is reported below
    _, error = process.communicate()
    if process.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {error.decode(errors='replace')[-800:]}")
    temp.replace(out)
