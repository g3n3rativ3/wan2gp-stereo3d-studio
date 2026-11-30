"""SHARP for videos: one 3D Gaussian Splat per frame, with SHARP's own relief.

Pipeline (each frame keeps its own camera, so the viewer's small moves stay relative to the original shot):
1. read a clip of the video (start, duration, frame step);
2. focal length of the clip: given by the user (35 mm equivalent), or estimated by Apple Depth Pro 2 (AI videos carry no
   EXIF). Depth Pro 2 is only used for that number, never for the depth: it is not loaded with a given focal length;
3. SHARP on every frame with that focal length;
4. scale steadying, without ever changing the relief of a frame (each frame is only scaled as a whole about its camera, so
   the original view is unchanged):
   - "off": SHARP as it is;
   - "smoothed": the frame-to-frame scale changes of SHARP itself (median of the per-pixel depth ratios between consecutive
     frames) are smoothed over time; slow real changes (a dolly) stay. Stored as one factor per frame in the manifest
     ("frame_scales") and applied when the frames are loaded (exports, player);
5. optional density reduction (2x2 moment-matched merge of SHARP's 768x768 Gaussian grid), compression to .spz;
6. flicker measurements and the clip's depth range (used by the stereo exports) written to the log and the manifest.
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .spz import encode_spz

DP2_URL = "https://ml-site.cdn-apple.com/models/depth-pro-2"
DP2_FOLDER = "depthpro2"
DP2_MODELS = {  # preset -> (checkpoint file, size label)
    "depthpro2-h": ("depthpro2-h-eivtm5w7m5.pt", "3.5 GB"),
    "depthpro2-l": ("depthpro2-l-tegstu7fim.pt", "1.3 GB"),
    "depthpro2-b": ("depthpro2-b-xb7m9egktw.pt", "386 MB"),
    "depthpro2-s": ("depthpro2-s-bgcc6f8bg3.pt", "97 MB"),
}
DP2_FOV_FILE = "depthpro2-fov-ew55zg4kq7.pt"
DP2_WINDOW, DP2_OVERLAP = 16, 4
MIN_TIMM = (1, 0, 27)
STABILIZE_MODES = ("off", "smoothed")
DENSITIES = ("full", "balanced", "light")
SHARP_GRID = 768  # SHARP's Gaussians: 2 layers x 768 x 768 (internal resolution 1536 / stride 2)
STATS_SIZE = 192  # depth maps compared at this size for the alignment and the flicker measurements


def log(message: str) -> None:
    print(f"[Stereo 3D Studio / Video] {message}", flush=True)


def safe_stem(value: str, fallback: str = "video") -> str:
    stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", Path(str(value or "")).stem).strip("_")
    return stem[:50] or fallback


# ---------------------------------------------------------------------------------------------
# Video reading
# ---------------------------------------------------------------------------------------------
def probe_video(path) -> dict:
    import cv2
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Unreadable video: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS) or 24.0
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    return {"fps": float(fps), "frames": count, "width": width, "height": height, "duration": count / fps if fps else 0.0}


def read_clip(path, start_s: float = 0.0, duration_s: float = 5.0, step: int = 1, max_side: int = 0, abort_check=None):
    """RGB uint8 frames of [start, start + duration), every ``step`` frames; returns (frames, fps of the clip)."""
    import cv2
    info = probe_video(path)
    fps = info["fps"]
    first = max(0, int(round(start_s * fps)))
    last = first + max(1, int(round(duration_s * fps)))
    if info["frames"]:
        last = min(last, info["frames"])
    capture = cv2.VideoCapture(str(path))
    frames = []
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, first)
        index = first
        while index < last:
            ok, frame = capture.read()
            if not ok:
                break
            if (index - first) % step == 0:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if max_side and max(frame.shape[:2]) > max_side:
                    scale = max_side / max(frame.shape[:2])
                    frame = cv2.resize(frame, (round(frame.shape[1] * scale / 2) * 2, round(frame.shape[0] * scale / 2) * 2), interpolation=cv2.INTER_AREA)
                frames.append(frame)
                if abort_check is not None and len(frames) % 16 == 0:
                    abort_check()
            index += 1
    finally:
        capture.release()
    if not frames:
        raise ValueError("No frame could be read from this part of the video.")
    return frames, fps / step


# ---------------------------------------------------------------------------------------------
# Depth Pro 2
# ---------------------------------------------------------------------------------------------
def _locate(relpath):
    from shared.utils import files_locator as fl
    return fl.locate_file(relpath, error_if_none=False)


def dp2_files(preset: str) -> list[str]:
    return [f"{DP2_FOLDER}/{DP2_MODELS[preset][0]}", f"{DP2_FOLDER}/{DP2_FOV_FILE}"]


def dp2_ready(preset: str) -> bool:
    return all(_locate(path) for path in dp2_files(preset))


def check_timm():
    import timm
    version = tuple(int(part) for part in re.findall(r"\d+", timm.__version__)[:3])
    if version < MIN_TIMM:
        raise RuntimeError(f"Depth Pro 2 needs timm >= {'.'.join(map(str, MIN_TIMM))} (installed: {timm.__version__}). "
                           f"In WanGP's Python environment run: pip install \"timm>={'.'.join(map(str, MIN_TIMM))}\"")


def ensure_dp2(preset: str, status=None) -> tuple[str, str]:
    """(model checkpoint, FOV checkpoint) in <checkpoints>/depthpro2/, downloaded from Apple's server if missing."""
    from shared.utils import files_locator as fl
    from shared.utils.download import download_url
    paths = []
    for relpath in dp2_files(preset):
        found = _locate(relpath)
        if not found:
            name = Path(relpath).name
            target_dir = Path(fl.get_download_location()) / DP2_FOLDER
            target_dir.mkdir(parents=True, exist_ok=True)
            if status is not None:
                status(f"Downloading Depth Pro 2 ({name}, first use only)")
            log(f"Downloading {DP2_URL}/{name} into {target_dir}")
            download_url(f"{DP2_URL}/{name}", str(target_dir / name))
            found = str(target_dir / name)
        paths.append(found)
    return paths[0], paths[1]


class DepthPro2Engine:
    """Depth Pro 2 with its focal-length estimator: lazy load, GPU <-> RAM moves, video inference."""

    def __init__(self):
        self.lock = threading.RLock()
        self.model = None
        self.preset = None

    @property
    def on_gpu(self) -> bool:
        if self.model is None:
            return False
        parameter = next(self.model.parameters(), None)
        return parameter is not None and parameter.device.type == "cuda"

    def weights_bytes(self) -> int:
        return 0 if self.model is None else sum(p.numel() * p.element_size() for p in self.model.parameters())

    def offload(self):
        with self.lock:
            if self.model is not None and self.on_gpu:
                self.model.to("cpu")
                torch.cuda.empty_cache()

    def release(self):
        with self.lock:
            if self.model is None:
                return
            self.model = self.preset = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            log("Depth Pro 2 released")

    def load(self, preset: str, status=None):
        with self.lock:
            if self.model is not None and self.preset == preset:
                return self.model
            self.release()
            check_timm()
            checkpoint, fov_checkpoint = ensure_dp2(preset, status)
            if status is not None:
                status("Loading Depth Pro 2")
            started = time.time()
            from .depth_pro_2 import PRESETS, DepthPro2
            from .depth_pro_2.model import load_checkpoint
            cfg = PRESETS[preset]
            device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
            # built on the device as upstream does (initialising H+'s 0.9 B parameters is fast on a GPU); the RoPE
            # periods are computed buffers that the checkpoint does not hold
            with torch.device(device):
                model = DepthPro2(backbone_preset=cfg.backbone_preset, reassembled_blocks=cfg.reassembled_blocks,
                                  cross_frame_blocks=cfg.cross_frame_blocks, dims_reassemble=cfg.dims_reassemble,
                                  dim_decoder=cfg.dim_decoder, fov=True, precision=torch.float32)
            state = dict(load_checkpoint(checkpoint))
            state.update({f"fov.{key}": value for key, value in load_checkpoint(fov_checkpoint).items()})
            model.load_state_dict(state, strict=True)
            del state
            model.eval().requires_grad_(False)
            self.model, self.preset = model, preset
            log(f"Depth Pro 2 ({preset}) ready in {time.time() - started:.1f}s")
            return model

    @torch.no_grad()
    def estimate_focal(self, frames: list, preset: str, status=None, abort_check=None) -> float:
        """The clip's focal length in pixels, estimated by Depth Pro 2 over the whole clip (its depths are not kept)."""
        from .depth_pro_2.model import to_normalized_tensor
        with self.lock:
            model = self.load(preset, status)
            device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
            model.to(device)
            model.precision = torch.bfloat16 if device.type == "cuda" else torch.float32
            if model.fov is not None:
                model.fov.precision = model.precision
            if status is not None:
                status(f"Depth Pro 2 on {len(frames)} frames")
            started = time.time()
            tensors = (to_normalized_tensor(frame, device) for frame in frames)
            f_px = None
            for index, prediction in enumerate(model.infer_video(tensors, window=DP2_WINDOW, overlap=DP2_OVERLAP)):
                depth = prediction["depth"]
                if depth is None:
                    raise RuntimeError("Depth Pro 2 returned no metric depth")
                f_px = float(prediction["focallength_px"])
                del depth, prediction
                if abort_check is not None:
                    abort_check()
                if status is not None and index % 8 == 0:
                    status(f"Depth Pro 2: frame {index + 1}/{len(frames)}")
            log(f"Depth Pro 2: {len(frames)} frames in {time.time() - started:.1f}s, focal {f_px:.1f} px")
            return f_px


# ---------------------------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------------------------
def zbuffer(means: torch.Tensor, opacities: torch.Tensor, f_px: float, width: int, height: int, size: tuple[int, int]) -> torch.Tensor:
    """Nearest depth per cell of a (h, w) grid over the image, from the Gaussians in front of the camera (inf where empty)."""
    out_h, out_w = size
    z = means[:, 2]
    keep = (z > 1e-3) & (opacities > 0.3)
    z, x, y = z[keep], means[keep, 0], means[keep, 1]
    u = (f_px * x / z + width / 2) * (out_w / width)
    v = (f_px * y / z + height / 2) * (out_h / height)
    inside = (u >= 0) & (u < out_w) & (v >= 0) & (v < out_h)
    cell = v[inside].long() * out_w + u[inside].long()
    depth = torch.full((out_h * out_w,), float("inf"), device=means.device)
    depth.scatter_reduce_(0, cell, z[inside].float(), reduce="amin")
    return depth.view(out_h, out_w)


def resize_depth(depth: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Area-resample a depth map in inverse depth (so far / infinite pixels do not dominate)."""
    inverse = torch.where(torch.isfinite(depth) & (depth > 0), 1.0 / depth.clamp_min(1e-6), torch.zeros_like(depth))
    small = F.interpolate(inverse[None, None], size=size, mode="area")[0, 0]
    return torch.where(small > 1e-6, 1.0 / small.clamp_min(1e-6), torch.full_like(small, float("inf")))


def _valid(*maps) -> torch.Tensor:
    mask = torch.ones_like(maps[0], dtype=torch.bool)
    for depth in maps:
        mask &= torch.isfinite(depth) & (depth > 1e-3)
    return mask


def smoothed_scales(depth_maps: list, fps: float, seconds: float = 0.25, limit: float = 0.3) -> list:
    """Per-frame factors that remove the fast scale jitter of SHARP's depth while keeping its slow, real changes.

    The log-scale trajectory is the running sum of the median per-pixel log depth ratio between consecutive frames (robust
    to things entering or leaving the frame); its Gaussian-smoothed version (zero phase, sigma = `seconds`) is the target."""
    count = len(depth_maps)
    if count < 3:
        return [1.0] * count
    steps = [0.0]
    for previous, current in zip(depth_maps[:-1], depth_maps[1:]):
        mask = _valid(previous, current)
        if mask.sum() >= 64:
            far = torch.quantile(previous[mask], 0.98)
            near = mask & (previous <= far)
            mask = near if near.sum() >= 64 else mask
            steps.append(float((torch.log(current[mask]) - torch.log(previous[mask])).median()))
        else:
            steps.append(0.0)
    trajectory = np.cumsum(steps)
    sigma = max(1.0, seconds * float(fps or 24))
    radius = int(math.ceil(3 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    target = np.convolve(np.pad(trajectory, radius, mode="edge"), kernel, mode="valid")
    correction = np.clip(target - trajectory, math.log(1 - limit), math.log(1 + limit))
    return [round(float(math.exp(value)), 5) for value in correction]


def merge_2x2(means, covariances, colors, opacities):
    """Moment-matched merge of 2x2 neighbours of a (H, W) grid of Gaussians (H, W even): 4x fewer Gaussians."""
    h, w = means.shape[:2]

    def group(t):
        return t.reshape(h // 2, 2, w // 2, 2, *t.shape[2:]).transpose(1, 2).reshape(h // 2, w // 2, 4, *t.shape[2:])

    m, c, col, a = group(means), group(covariances), group(colors), group(opacities)
    weight = a.clamp_min(1e-4)
    total = weight.sum(2, keepdim=True)
    mean = (weight[..., None] * m).sum(2) / total
    diff = m - mean[:, :, None]
    cov = (weight[..., None, None] * (c + diff[..., :, None] * diff[..., None, :])).sum(2) / total[..., None]
    color = (weight[..., None] * col).sum(2) / total
    return mean, cov, color, a.mean(2)


def flat_gaussians(gaussians):
    """SHARP Gaussians (batch of one) -> flat float tensors on their device, still in SHARP's (layer, row, column) order."""
    return (gaussians.mean_vectors[0].float(), gaussians.singular_values[0].float(), gaussians.quaternions[0].float(),
            gaussians.colors[0].float(), gaussians.opacities[0].float().reshape(-1))


def reduce_gaussians(means, scales, quats, colors, opacities, density: str):
    """Density reduction, invisible-Gaussian pruning and display colours: (means, scales, quats wxyz, sRGB, opacities)."""
    from ..sharp import color_space as cs_utils
    from ..sharp.gaussians import compose_covariance_matrices, decompose_covariance_matrices
    count = means.shape[0]
    layers = count // (SHARP_GRID * SHARP_GRID)
    if density != "full" and layers * SHARP_GRID * SHARP_GRID == count:
        grid = (layers, SHARP_GRID, SHARP_GRID)
        means_g, colors_g, opac_g = means.view(*grid, 3), colors.view(*grid, 3), opacities.view(*grid)
        cov_g = compose_covariance_matrices(quats, scales).view(*grid, 3, 3)
        out_means, out_scales, out_quats, out_colors, out_opac = [], [], [], [], []
        for layer in range(layers):
            if density == "light" or layer > 0:  # balanced: the back layer (only seen in disocclusions) is merged
                mean, cov, color, alpha = merge_2x2(means_g[layer], cov_g[layer], colors_g[layer], opac_g[layer])
                quat, scale = decompose_covariance_matrices(cov.reshape(-1, 3, 3))
                out_means.append(mean.reshape(-1, 3)), out_scales.append(scale.reshape(-1, 3)), out_quats.append(quat.reshape(-1, 4))
                out_colors.append(color.reshape(-1, 3)), out_opac.append(alpha.reshape(-1))
            else:
                start, end = layer * SHARP_GRID * SHARP_GRID, (layer + 1) * SHARP_GRID * SHARP_GRID
                out_means.append(means[start:end]), out_scales.append(scales[start:end]), out_quats.append(quats[start:end])
                out_colors.append(colors[start:end]), out_opac.append(opacities[start:end])
        means, scales, quats = torch.cat(out_means), torch.cat(out_scales), torch.cat(out_quats)
        colors, opacities = torch.cat(out_colors), torch.cat(out_opac)
    keep = opacities > (1.5 / 255.0)  # invisible once quantized
    colors = cs_utils.linearRGB2sRGB(colors.clamp(0, 1))  # SHARP predicts linear RGB; viewers expect display colours
    return means[keep], scales[keep], quats[keep], colors[keep], opacities[keep]


def flicker(depth_maps: list, grays: list) -> float:
    """Mean |change of log depth| between consecutive frames on pixels that look still (in %); lower = steadier."""
    values = []
    for t in range(1, len(depth_maps)):
        a, b = depth_maps[t - 1], depth_maps[t]
        mask = _valid(a, b) & ((grays[t] - grays[t - 1]).abs() < 0.015)
        if mask.sum() < 100:
            continue
        far = torch.quantile(torch.minimum(a[mask], b[mask]), 0.98)
        mask &= (a <= far) & (b <= far)
        values.append(float((torch.log(b[mask]) - torch.log(a[mask])).abs().mean()))
    return round(100.0 * float(np.mean(values)), 3) if values else None  # None: not enough still pixels / frames


def clip_depth_range(depth_maps: list) -> list | None:
    """[near, far] of the whole clip for the stereo exports: per frame the 2 % / 98 % quantiles of the visible depth, then
    the 20th percentile of the nears and the 80th of the fars (one baseline and screen distance for the whole clip: no breathing)."""
    nears, fars = [], []
    for depth in depth_maps:
        values = depth[torch.isfinite(depth) & (depth > 1e-3)].float()
        if values.numel() < 32:
            continue
        near, far = torch.quantile(values, torch.tensor([0.02, 0.98]))
        nears.append(float(near)), fars.append(float(far))
    if not nears:
        return None
    near, far = float(np.quantile(nears, 0.2)), float(np.quantile(fars, 0.8))
    return [near, max(far, near * 1.02)]


def _stats_size(width: int, height: int) -> tuple[int, int]:
    scale = STATS_SIZE / max(width, height)
    return max(8, round(height * scale)), max(8, round(width * scale))


def _gray(frame: np.ndarray, size) -> torch.Tensor:
    tensor = torch.from_numpy(frame).float().permute(2, 0, 1)[None] / 255.0
    small = F.interpolate(tensor, size=size, mode="area")[0]
    return (0.299 * small[0] + 0.587 * small[1] + 0.114 * small[2])


# ---------------------------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------------------------
class VideoSplatPipeline:
    def __init__(self, sharp_engine, dp2_engine: DepthPro2Engine):
        self.sharp = sharp_engine
        self.dp2 = dp2_engine

    def run(self, video_path, output_dir, start_s=0.0, duration_s=5.0, step=1, dp2_preset="depthpro2-h", stabilize="off",
            density="balanced", precision="fp16", focal_mm: float | None = None, status=None, abort_check=None) -> dict:
        """focal_mm: the clip's 35 mm equivalent focal length; None: estimated by Depth Pro 2."""
        from ..sharp_engine import focal_mm_to_px
        if stabilize not in STABILIZE_MODES:
            stabilize = "off"
        status = status or (lambda text: None)
        output_dir = Path(output_dir)
        frames_dir = output_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        started = time.time()
        status("Reading the video")
        frames, fps = read_clip(video_path, start_s, duration_s, step, abort_check=abort_check)
        height, width = frames[0].shape[:2]
        size = _stats_size(width, height)
        grays = [_gray(frame, size) for frame in frames]
        log(f"{len(frames)} frames of {width}x{height} at {fps:g} fps, scale: {stabilize}")
        metrics = {}

        # 1. focal length
        if focal_mm is None:
            dp2_f_px = self.dp2.estimate_focal(frames, dp2_preset, status, abort_check)
            self.dp2.release()  # 3.5 GB less in RAM / VRAM for SHARP; reloading it takes a few seconds
        if focal_mm is None:
            f_px = dp2_f_px
            focal_mm = round(f_px / math.hypot(width, height) * math.hypot(36.0, 24.0), 2)
            focal_source = "depth_pro_2"
        else:
            focal_mm = float(focal_mm)
            f_px = focal_mm_to_px(width, height, focal_mm)
            focal_source = "manual"
        log(f"Focal length {focal_mm:g} mm ({f_px:.1f} px, {focal_source.replace('_', ' ')})")

        # 2. SHARP per frame
        raw_maps, final_maps, factors, counts = [], [], [], []
        # .spz compression overlaps SHARP on a GPU; on the CPU (RAM-bound) frames are written one after the other
        pool = ThreadPoolExecutor(max_workers=2 if torch.cuda.is_available() else 1)
        pending = []
        sizes_bytes = 0
        try:
            for index, frame in enumerate(frames):
                if abort_check is not None:
                    abort_check()
                status(f"SHARP: frame {index + 1}/{len(frames)}")
                gaussians = self.sharp.predict_gaussians(frame, f_px, precision, None, abort_check, use_cache=False)
                means, scales, quats, colors, opacities = flat_gaussians(gaussians)
                del gaussians
                raw = zbuffer(means, opacities, f_px, width, height, size)
                raw_maps.append(raw.cpu())
                means, scales, quats, colors, opacities = reduce_gaussians(means, scales, quats, colors, opacities, density)
                final_maps.append(zbuffer(means, opacities, f_px, width, height, size).cpu())
                counts.append(int(means.shape[0]))
                arrays = [t.cpu().numpy() for t in (means, scales, quats, colors, opacities)]
                del means, scales, quats, colors, opacities
                path = frames_dir / f"frame_{index:04d}.spz"
                pending.append(pool.submit(self._write_frame, path, arrays))
                while len(pending) > (3 if torch.cuda.is_available() else 0):
                    sizes_bytes += pending.pop(0).result()
            for job in pending:
                sizes_bytes += job.result()
        finally:
            pool.shutdown(wait=True)

        frame_scales = None
        if stabilize == "smoothed":
            frame_scales = smoothed_scales(raw_maps, fps)
            final_maps = [depth * scale for depth, scale in zip(final_maps, frame_scales)]
            factors = frame_scales
        metrics["sharp_flicker"] = flicker(raw_maps, grays)
        metrics["result_flicker"] = flicker(final_maps, grays)
        if factors:
            metrics["scale_min"], metrics["scale_max"] = round(min(factors), 3), round(max(factors), 3)
        finite = [float(m[torch.isfinite(m)].median()) for m in final_maps if torch.isfinite(m).any()]
        median_depth = float(np.median(finite)) if finite else 3.0
        depth_range = clip_depth_range(final_maps)
        manifest = {
            "format": "stereo3d-studio-sequence", "version": 2, "kind": "sequence",
            "source": Path(str(video_path)).name, "source_path": str(Path(str(video_path)).resolve()), "start_s": start_s,
            "duration_s": round(len(frames) / fps, 3) if fps else duration_s, "fps": fps, "frame_step": step,
            "width": width, "height": height, "focal_px": f_px, "focal_length_mm": focal_mm, "focal_source": focal_source,
            "intrinsic": [[f_px, 0.0, width / 2], [0.0, f_px, height / 2], [0.0, 0.0, 1.0]],
            "median_depth": median_depth, "depth_range": depth_range, "frames": [f"frame_{i:04d}.spz" for i in range(len(frames))],
            "gaussians_per_frame": int(np.mean(counts)) if counts else 0, "size_mb": round(sizes_bytes / 2 ** 20, 1),
            "settings": {"depth_model": dp2_preset if focal_source == "depth_pro_2" else None,
                         "stabilize": stabilize, "density": density, "precision": precision},
            "metrics": metrics, "seconds": round(time.time() - started, 1),
        }
        if frame_scales is not None:
            manifest["frame_scales"] = frame_scales
        (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        pct = lambda value: "n/a" if value is None else f"{value:.2f} %"
        log(f"Done in {manifest['seconds']}s: {len(frames)} frames, {manifest['gaussians_per_frame']:,} Gaussians/frame, {manifest['size_mb']} MB")
        log(f"Depth flicker between frames: raw SHARP {pct(metrics['sharp_flicker'])} -> result {pct(metrics['result_flicker'])}"
            + (f" (scale factors {metrics['scale_min']}..{metrics['scale_max']})" if factors else ""))
        return manifest

    @staticmethod
    def _write_frame(path: Path, arrays) -> int:
        data = encode_spz(*arrays, compress_level=4)
        temp = path.with_suffix(".tmp")
        temp.write_bytes(data)
        os.replace(temp, path)
        return len(data)
