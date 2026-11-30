"""Final 3D pictures and videos (anaglyph, side by side...) rendered from the splats, written to WanGP's outputs folders."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from .render import FORMAT_SUFFIX, FORMATS, StereoSettings, compose, frame_scale, output_size, render_pair, splat_depth_range, splat_from_ply, splat_from_spz, stereo_rig, view_matrix


def log(message: str) -> None:
    print(f"[Stereo 3D Studio / Export] {message}", flush=True)


def _device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _unique(path: Path) -> Path:
    candidate, index = path, 2
    while candidate.exists():
        candidate, index = path.with_name(f"{path.stem}_{index}{path.suffix}"), index + 1
    return candidate


def _formats(formats) -> list[str]:
    chosen = [fmt for fmt in (formats or []) if fmt in FORMATS]
    if not chosen:
        raise ValueError("Choose at least one 3D format.")
    return chosen


def _hex_to_rgb(color: str | None) -> tuple[float, float, float]:
    try:
        value = str(color or "#000000").lstrip("#")
        return tuple(int(value[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    except ValueError:
        return 0.0, 0.0, 0.0


def export_image(ply_path, info: dict, settings: StereoSettings, formats, out_dir, stem: str, max_height: int = 0,
                 background: str = "#000000", status=None, abort_check=None, pose: dict | None = None) -> dict:
    """Render one splat as stereo pictures (PNG), from the source camera or the viewer's (pose, see render.view_matrix).
    Returns {"files": [...], "rig": ..., "depth_range": ..., "viewer_camera": bool}."""
    formats = _formats(formats)
    status = status or (lambda text: None)
    status("Reading the splat")
    device = _device()
    splat = splat_from_ply(ply_path, info, device=device)
    near, far = info.get("depth_range") or splat_depth_range(splat)
    rig = stereo_rig(near, far, splat.fx, splat.width, settings)
    out_w, out_h = output_size(splat.width, splat.height, max_height)
    view = view_matrix(pose)
    status(f"Rendering the left and right views ({out_w}x{out_h}{', viewer camera' if view is not None else ''})")
    started = time.time()
    with torch.no_grad():
        left, right = render_pair(splat, rig, out_w, out_h, _hex_to_rgb(background), abort_check=abort_check, view=view)
    del splat
    from PIL import Image
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for fmt in formats:
        path = _unique(out_dir / f"{stem}_{FORMAT_SUFFIX[fmt]}.png")
        Image.fromarray(compose(left, right, fmt, settings)).save(path, optimize=False, compress_level=4)
        files.append(str(path))
    log(f"{len(files)} picture(s) in {time.time() - started:.1f}s, baseline {rig.baseline * 1000:.1f} mm, screen at {rig.convergence:.2f} m, zoom {rig.zoom:.3f}")
    return {"files": files, "rig": rig.as_dict(), "depth_range": [near, far], "size": [out_w, out_h], "viewer_camera": view is not None}


# ---------------------------------------------------------------------------------------------
# Videos
# ---------------------------------------------------------------------------------------------
def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg") or "ffmpeg"


class _Writer:
    """An H.264 MP4 fed frame by frame (raw RGB through a pipe to ffmpeg)."""

    def __init__(self, path: Path, width: int, height: int, fps: float, chroma: str = "420", crf: int = 16):
        self.path = path
        pixel_format = "yuv444p" if chroma == "444" else "yuv420p"
        command = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                   "-r", f"{fps:.6f}", "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
                   "-pix_fmt", pixel_format, "-movflags", "+faststart", str(path)]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write(self, frame: np.ndarray):
        try:
            self.process.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
        except BrokenPipeError:
            self.close()
            raise RuntimeError(f"ffmpeg stopped while writing {self.path.name}")

    def close(self, keep: bool = True):
        if self.process.stdin and not self.process.stdin.closed:
            self.process.stdin.close()
        error = self.process.stderr.read().decode("utf-8", "ignore") if self.process.stderr else ""
        code = self.process.wait()
        if keep and code != 0:
            raise RuntimeError(f"ffmpeg failed on {self.path.name}: {error.strip()[-400:]}")
        if not keep:
            self.path.unlink(missing_ok=True)


def mux_audio(video: Path, source, start_s: float, duration_s: float) -> bool:
    """Put the source's first audio track (from start_s, for duration_s) into the video; False when it has none."""
    if not source or not os.path.isfile(str(source)):
        return False
    temp = video.with_name(video.stem + ".audio_tmp" + video.suffix)
    command = [ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(video), "-ss", f"{max(0.0, start_s):.3f}", "-t", f"{duration_s:.3f}",
               "-i", str(source), "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
               "-movflags", "+faststart", str(temp)]
    try:
        result = subprocess.run(command, capture_output=True, timeout=600)
    except Exception as error:
        log(f"Audio not added: {error}")
        temp.unlink(missing_ok=True)
        return False
    if result.returncode != 0 or not temp.is_file():
        log(f"Audio not added: {result.stderr.decode('utf-8', 'ignore').strip()[-300:]}")
        temp.unlink(missing_ok=True)
        return False
    os.replace(temp, video)
    return True


def sequence_depth_range(sequence_dir: Path, manifest: dict, device) -> tuple[float, float]:
    """The clip's depth range: stored by the pipeline, else measured on a few frames."""
    stored = manifest.get("depth_range")
    if stored and len(stored) == 2:
        return float(stored[0]), float(stored[1])
    frames = manifest["frames"]
    picks = sorted({int(round(i)) for i in np.linspace(0, len(frames) - 1, num=min(8, len(frames)))})
    nears, fars = [], []
    for index in picks:
        splat = splat_from_spz((sequence_dir / "frames" / frames[index]).read_bytes(), manifest, device, frame_scale(manifest, index))
        near, far = splat_depth_range(splat)
        nears.append(near), fars.append(far)
    return float(np.quantile(nears, 0.2)), float(np.quantile(fars, 0.8))


def export_sequence(sequence_dir, settings: StereoSettings, formats, out_dir, stem: str, source_video=None, max_height: int = 0,
                    chroma: str = "420", background: str = "#000000", status=None, abort_check=None, pose: dict | None = None) -> dict:
    """Render every frame of a video splat sequence as stereo videos (MP4, with the source's audio when it has one), from
    each frame's camera or the viewer's camera relative to it (pose, see render.view_matrix), as the video player does."""
    formats = _formats(formats)
    status = status or (lambda text: None)
    sequence_dir = Path(sequence_dir)
    manifest = json.loads((sequence_dir / "manifest.json").read_text(encoding="utf-8"))
    device = _device()
    frames = manifest["frames"]
    width, height, fx = int(manifest["width"]), int(manifest["height"]), float(manifest["focal_px"])
    status("Measuring the depth range of the clip")
    near, far = sequence_depth_range(sequence_dir, manifest, device)
    rig = stereo_rig(near, far, fx, width, settings)
    out_w, out_h = output_size(width, height, max_height)
    fps = float(manifest["fps"])
    view = view_matrix(pose)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    writers = {}
    background_rgb = _hex_to_rgb(background)
    started = time.time()
    finished = False
    try:
        for fmt in formats:
            frame_w = out_w * 2 if fmt in ("sbs", "sbs_cross") else out_w
            writers[fmt] = _Writer(_unique(out_dir / f"{stem}_{FORMAT_SUFFIX[fmt]}.mp4"), frame_w, out_h, fps,
                                   chroma=chroma if fmt == "anaglyph" else "420")
        for index, name in enumerate(frames):
            if abort_check is not None:
                abort_check()
            if index % 4 == 0 or index == len(frames) - 1:
                status(f"Rendering the 3D video: frame {index + 1}/{len(frames)}")
            splat = splat_from_spz((sequence_dir / "frames" / name).read_bytes(), manifest, device, frame_scale(manifest, index))
            with torch.no_grad():
                left, right = render_pair(splat, rig, out_w, out_h, background_rgb, abort_check=abort_check, view=view)
            del splat
            for fmt, writer in writers.items():
                writer.write(compose(left, right, fmt, settings))
        for writer in writers.values():
            writer.close()
        finished = True
    finally:
        if not finished:
            for writer in writers.values():
                try:
                    writer.close(keep=False)
                except Exception:
                    pass
    duration = len(frames) / fps if fps else 0.0
    audio = False
    if source_video:
        status("Adding the source's sound")
        for writer in writers.values():
            audio = mux_audio(writer.path, source_video, float(manifest.get("start_s") or 0.0), duration) or audio
    files = [str(writer.path) for writer in writers.values()]
    seconds = time.time() - started
    log(f"{len(frames)} frames x {len(files)} video(s) in {seconds:.1f}s ({seconds / max(1, len(frames)):.2f}s / frame), "
        f"baseline {rig.baseline * 1000:.1f} mm, screen at {rig.convergence:.2f} m, zoom {rig.zoom:.3f}")
    return {"files": files, "rig": rig.as_dict(), "depth_range": [near, far], "size": [out_w, out_h], "audio": audio, "seconds": round(seconds, 1),
            "viewer_camera": view is not None}
