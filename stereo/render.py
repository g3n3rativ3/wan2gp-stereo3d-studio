"""Stereo pairs of a 3D Gaussian Splat seen from its source camera (SHARP splats: OpenCV camera frame, x right, y down, z forward).

The stereo rig is the one used by stereographers for flat screens (and the same one the browser viewers show):

* two **parallel** cameras, ``b / 2`` to the left and to the right of the source camera (no toe-in, so no vertical
  disparity / keystone, which is especially visible through anaglyph glasses);
* a **zero-parallax plane** (the "screen") at the distance ``Zc``: obtained by shifting each eye's principal point
  (off-axis frustum, i.e. horizontal image translation). Things nearer than the screen come out of it, farther ones go
  behind it;
* the baseline ``b`` is chosen from a **depth budget**: the total parallax between the nearest and the farthest part of the
  scene, in % of the image width (about 2-4 % is comfortable on a monitor through anaglyph glasses). The parallax of a
  point at the depth ``Z`` is ``fx * b * (1/Zc - 1/Z)`` pixels (positive: behind the screen);
* the shifted frames uncover a thin band at the image edges (nothing was seen there): the views are zoomed in slightly to
  hide it ("fill the edges").

Rasterisation: gsplat's CUDA rasteriser when it is installed (fast), else WanGP's pure PyTorch splat renderer
(``shared.mesh3d.render.splat_preview``). Colours are blended in linear RGB and encoded to sRGB, as SHARP's own renderer does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .anaglyph import anaglyph, linear_to_srgb, srgb_to_linear

SH_C0 = 0.28209479177387814
FORMATS = ("anaglyph", "sbs", "sbs_half", "sbs_cross", "mono")
FORMAT_LABELS = {
    "anaglyph": "Anaglyph red / cyan",
    "sbs": "Side by side, full width (VR headsets, parallel viewing)",
    "sbs_half": "Side by side, half width (3D TVs / projectors)",
    "sbs_cross": "Side by side, cross-eyed",
    "mono": "Mono (2D: a normal picture / video, from the camera)",
}
FORMAT_SUFFIX = {"anaglyph": "anaglyph", "sbs": "sbs", "sbs_half": "hsbs", "sbs_cross": "crosseyed", "mono": "2d"}
# the viewers' Display modes -> the format a viewer's "Save Final" button saves
DISPLAY_FORMAT = {"anaglyph": "anaglyph", "sbs": "sbs", "sbs_cross": "sbs_cross", "mono": "mono"}
STATS_SIZE = 192


def log(message: str) -> None:
    print(f"[Stereo 3D Studio / Render] {message}", flush=True)


@dataclass
class StereoSettings:
    """Shared by the exports and the viewers (the viewers send theirs to the plugin, see web_app.ResultStore)."""
    strength: float = 3.0        # depth budget: parallax range between the nearest and farthest content, % of the image width
    screen: float = 25.0         # zero-parallax plane: 0 = nearest content on the screen (all behind), 100 = farthest (all in front)
    method: str = "dubois"       # anaglyph method (stereo.anaglyph.METHODS)
    swap: bool = False           # cyan lens on the left eye
    fill_edges: bool = True      # zoom in slightly to hide the bands uncovered at the edges

    @classmethod
    def from_dict(cls, data: dict | None) -> "StereoSettings":
        data = data or {}
        settings = cls()
        try:
            settings.strength = float(min(10.0, max(0.0, float(data.get("strength", settings.strength)))))
            settings.screen = float(min(100.0, max(0.0, float(data.get("screen", settings.screen)))))
        except (TypeError, ValueError):
            pass
        method = data.get("method", settings.method)
        from .anaglyph import METHODS
        settings.method = method if method in METHODS else "dubois"
        settings.swap = bool(data.get("swap", settings.swap))
        settings.fill_edges = bool(data.get("fill_edges", settings.fill_edges))
        return settings

    def as_dict(self) -> dict:
        return {"strength": self.strength, "screen": self.screen, "method": self.method, "swap": self.swap, "fill_edges": self.fill_edges}


@dataclass
class Splat:
    """Gaussians in the source camera's OpenCV frame, with that camera (pixels of the source picture)."""
    means: torch.Tensor          # (N, 3)
    scales: torch.Tensor         # (N, 3) linear standard deviations
    quats: torch.Tensor          # (N, 4) w x y z
    colors: torch.Tensor         # (N, 3) LINEAR RGB
    opacities: torch.Tensor      # (N,)
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    extra: dict = field(default_factory=dict)

    def to(self, device) -> "Splat":
        moved = {name: getattr(self, name).to(device) for name in ("means", "scales", "quats", "colors", "opacities")}
        return Splat(**moved, width=self.width, height=self.height, fx=self.fx, fy=self.fy, cx=self.cx, cy=self.cy, extra=self.extra)


# ---------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------
def _camera_from_info(info: dict, means: torch.Tensor):
    """(width, height, fx, fy, cx, cy) from a sidecar / manifest, or guessed from the splat's extent (camera at the origin)."""
    intrinsic = info.get("intrinsic") or info.get("intrinsics")
    width, height = info.get("image_width") or info.get("width"), info.get("image_height") or info.get("height")
    if intrinsic:
        fx, fy, cx, cy = float(intrinsic[0][0]), float(intrinsic[1][1]), float(intrinsic[0][2]), float(intrinsic[1][2])
        width = int(width or round(2 * cx))
        height = int(height or round(2 * cy))
        return width, height, fx, fy, cx, cy
    # no camera recorded (a splat made elsewhere): the frustum that holds 98 % of the splats in front of the origin
    sample = means[means[:, 2] > 1e-3][:: max(1, len(means) // 200000)].float()
    if len(sample) < 16:
        raise ValueError("This splat has no camera and nothing in front of the origin: it cannot be seen as a stereo picture.")
    ax = float(torch.quantile((sample[:, 0] / sample[:, 2]).abs(), 0.98))
    ay = float(torch.quantile((sample[:, 1] / sample[:, 2]).abs(), 0.98))
    width = 1536
    height = max(64, int(round(width * ay / max(ax, 1e-6) / 2)) * 2)
    fx = (width / 2) / max(ax, 1e-6)
    return width, height, fx, fx, width / 2, height / 2


def splat_from_ply(path, info: dict | None = None, device="cpu") -> Splat:
    """A splat PLY (INRIA 3DGS layout; SHARP stores display sRGB colours in f_dc) and its sidecar camera."""
    try:
        from shared.mesh3d.splats import ply_to_splats
    except ImportError as error:  # pragma: no cover - very old WanGP
        raise RuntimeError("This WanGP version cannot read splat PLY files (shared.mesh3d is missing): update WanGP.") from error
    data = ply_to_splats(str(path), device="cpu")
    srgb = (0.5 + SH_C0 * data["sh_dc"].float()).clamp(0, 1)
    width, height, fx, fy, cx, cy = _camera_from_info(info or {}, data["means"])
    splat = Splat(means=data["means"].float(), scales=data["scales"].float(), quats=data["rotations"].float(), colors=srgb_to_linear(srgb),
                  opacities=data["opacities"].float().reshape(-1), width=width, height=height, fx=fx, fy=fy, cx=cx, cy=cy)
    return splat.to(device)


def frame_scale(manifest: dict, index: int) -> float:
    """The scale factor of a sequence frame ("smoothed" scale mode), 1 when there is none."""
    scales = manifest.get("frame_scales") or []
    try:
        return float(scales[index]) if index < len(scales) else 1.0
    except (TypeError, ValueError):
        return 1.0


def splat_from_spz(data: bytes, manifest: dict, device="cpu", scale: float = 1.0) -> Splat:
    """One frame of a video sequence (.spz, display sRGB colours) with the sequence's camera, scaled about the camera by
    `scale` (see frame_scale; the picture seen from the camera is unchanged)."""
    import numpy as np
    from ..video.spz import decode_spz
    frame = decode_spz(data)
    tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)
    width, height, f = int(manifest["width"]), int(manifest["height"]), float(manifest["focal_px"])
    return Splat(means=tensor(frame["means"]) * scale, scales=tensor(frame["scales"]) * scale, quats=tensor(frame["quats"]),
                 colors=srgb_to_linear(tensor(frame["colors"]).clamp(0, 1)), opacities=tensor(frame["opacities"]).reshape(-1),
                 width=width, height=height, fx=f, fy=f, cx=width / 2, cy=height / 2)


# ---------------------------------------------------------------------------------------------
# Depth range and stereo rig
# ---------------------------------------------------------------------------------------------
def visible_depth(means: torch.Tensor, opacities: torch.Tensor, fx: float, fy: float, cx: float, cy: float, width: int, height: int,
                  size: int = STATS_SIZE) -> torch.Tensor:
    """Nearest depth per cell of a small grid over the picture (the visible surface), inf where empty."""
    scale = size / max(width, height)
    out_w, out_h = max(8, round(width * scale)), max(8, round(height * scale))
    z = means[:, 2]
    keep = (z > 1e-3) & (opacities.reshape(-1) > 0.3)
    z, x, y = z[keep].float(), means[keep, 0].float(), means[keep, 1].float()
    u = (fx * x / z + cx) * (out_w / width)
    v = (fy * y / z + cy) * (out_h / height)
    inside = (u >= 0) & (u < out_w) & (v >= 0) & (v < out_h)
    cell = v[inside].long() * out_w + u[inside].long()
    depth = torch.full((out_h * out_w,), float("inf"), device=means.device)
    depth.scatter_reduce_(0, cell, z[inside], reduce="amin")
    return depth.view(out_h, out_w)


def depth_range_of(depth_map: torch.Tensor) -> tuple[float, float] | None:
    """(near, far) of a visible-depth map: its 2 % and 98 % quantiles."""
    values = depth_map[torch.isfinite(depth_map) & (depth_map > 1e-3)].float()
    if values.numel() < 32:
        return None
    near, far = (float(v) for v in torch.quantile(values, torch.tensor([0.02, 0.98], device=values.device)))
    return near, max(far, near * 1.02)


def splat_depth_range(splat: Splat) -> tuple[float, float]:
    depth = visible_depth(splat.means, splat.opacities, splat.fx, splat.fy, splat.cx, splat.cy, splat.width, splat.height)
    found = depth_range_of(depth)
    if found is None:
        z = splat.means[:, 2][splat.means[:, 2] > 1e-3]
        if z.numel() == 0:
            return 1.0, 10.0
        found = (float(z.min()), float(z.max()) * 1.02)
    return found


@dataclass
class Rig:
    baseline: float      # distance between the eyes, scene units (SHARP: about metres)
    convergence: float   # distance of the zero-parallax plane
    shift_px: float      # principal-point shift of each eye, source pixels (left eye: -shift, right eye: +shift)
    zoom: float          # >= 1, zoom about the picture centre that hides the uncovered edges

    def as_dict(self) -> dict:
        return {"baseline": self.baseline, "convergence": self.convergence, "shift_px": self.shift_px, "zoom": self.zoom}


def stereo_rig(near: float, far: float, fx: float, width: int, settings: StereoSettings) -> Rig:
    """Baseline, screen distance and edge zoom for a depth range and the settings (same formulas as the viewers)."""
    near = max(float(near), 1e-4)
    far = max(float(far), near * 1.02)
    inv_near, inv_far = 1.0 / near, 1.0 / far
    budget = max(0.0, settings.strength) / 100.0
    baseline = budget * width / (fx * max(inv_near - inv_far, 1e-9))
    t = max(0.0, min(1.0, settings.screen / 100.0))
    inv_c = (1 - t) * inv_near + t * inv_far
    shift = fx * baseline * inv_c / 2
    zoom = 1.0
    if settings.fill_edges and baseline > 0:
        # largest image shift of an eye relative to the source picture: (fx b / 2) |1/Z - 1/Zc| over the scene's depths,
        # counting what lies beyond the far quantile (up to infinity: 1/Z = 0)
        exposure = fx * baseline / 2 * max(inv_near - inv_c, inv_c, 0.0)
        exposure = min(exposure, width * 0.2)
        zoom = width / max(width - 2 * exposure, 1.0)
    return Rig(baseline=baseline, convergence=1.0 / max(inv_c, 1e-9), shift_px=shift, zoom=zoom)


def view_matrix(pose: dict | None):
    """The world-to-camera matrix (4x4 float tensor, OpenCV axes, the splat's coordinates) of a camera sent by a viewer:
    {"view": 16 numbers column-major, "convention": "gsplat" (picture viewer: already OpenCV) or "three" (video player:
    three.js camera of a scene turned by a half turn about x)}. None when there is none or it is unusable."""
    if not isinstance(pose, dict):
        return None
    try:
        values = [float(v) for v in pose.get("view") or []]
    except (TypeError, ValueError):
        return None
    if len(values) != 16 or not all(math.isfinite(v) for v in values):
        return None
    matrix = torch.tensor(values, dtype=torch.float32).reshape(4, 4).T  # column-major -> rows
    if pose.get("convention") == "three":
        flip = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0]))
        matrix = flip @ matrix @ flip
    rotation = matrix[:3, :3]
    if abs(float(torch.det(rotation)) - 1.0) > 0.05 or float((matrix[3] - torch.tensor([0, 0, 0, 1.0])).abs().max()) > 1e-4:
        return None
    if float((matrix - torch.eye(4)).abs().max()) < 1e-6:
        return None  # the source camera
    return matrix


def output_size(width: int, height: int, max_height: int = 0) -> tuple[int, int]:
    """Even output size (video codecs), at most max_height pixels high (0: the source size)."""
    scale = min(1.0, max_height / height) if max_height and height > max_height else 1.0
    out_w, out_h = max(2, int(round(width * scale / 2)) * 2), max(2, int(round(height * scale / 2)) * 2)
    return out_w, out_h


# ---------------------------------------------------------------------------------------------
# Rasterisation
# ---------------------------------------------------------------------------------------------
_GSPLAT = None


def _gsplat():
    global _GSPLAT
    if _GSPLAT is None:
        try:
            from gsplat import rasterization
            _GSPLAT = rasterization
        except Exception:
            _GSPLAT = False
    return _GSPLAT or None


def rasterize(splat: Splat, eye_x: float, fx: float, fy: float, cx: float, cy: float, width: int, height: int,
              backend: str = "auto", view: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Linear RGB (H, W, 3) and coverage (H, W) of the splat seen with the given pinhole intrinsics (output pixels) from a
    camera translated by eye_x along its own x axis. view: the camera's world-to-camera matrix (4x4, OpenCV axes, the
    splat's coordinates); None: the source camera."""
    device = splat.means.device
    world_to_camera = torch.eye(4, device=device) if view is None else torch.as_tensor(view, dtype=torch.float32, device=device).clone()
    world_to_camera[0, 3] -= eye_x
    gsplat = _gsplat() if backend in ("auto", "gsplat") and device.type == "cuda" else None
    if gsplat is not None:
        try:
            viewmat = world_to_camera
            K = torch.tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], device=device)
            colors, alphas, _ = gsplat(splat.means, F.normalize(splat.quats, dim=-1), splat.scales, splat.opacities, splat.colors,
                                       viewmat[None], K[None], width, height, near_plane=1e-3, render_mode="RGB")
            alpha = alphas[0, ..., 0]
            return (colors[0] / alpha.clamp_min(1e-6)[..., None]).clamp(0, 1), alpha
        except Exception as error:  # an incompatible gsplat build: fall back to PyTorch for good
            global _GSPLAT
            _GSPLAT = False
            log(f"gsplat failed ({error}); using WanGP's PyTorch splat renderer")
    try:
        from shared.mesh3d.render import splat_preview
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("This WanGP version has no splat renderer (shared.mesh3d.render): update WanGP, or install gsplat.") from error
    # OpenCV pinhole -> OpenGL view / projection as splat_preview expects them (pixel centres at integer coordinates)
    view = torch.diag(torch.tensor([1.0, -1.0, -1.0, 1.0], device=device)) @ world_to_camera
    near, far = 1e-3, 1e4
    projection = torch.tensor([[2 * fx / width, 0, 1 - 2 * cx / width, 0],
                               [0, 2 * fy / height, 2 * cy / height - 1, 0],
                               [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)],
                               [0, 0, -1.0, 0]], device=device)
    splats = {"means": splat.means, "scales": splat.scales, "rotations": splat.quats, "opacities": splat.opacities,
              "sh_dc": (splat.colors - 0.5) / SH_C0, "sh_rest": None}
    budget = (1 << 22) if device.type == "cuda" else (1 << 21)
    image = splat_preview(splats, (height, width), cameras=(view[None], projection[None]), fragment_budget=budget,
                          max_radius=max(8, min(height, width) // 6))
    image = (image + 1) / 2
    return image[:3].permute(1, 2, 0), image[3]


def render_pair(splat: Splat, rig: Rig, out_w: int, out_h: int, background=(0.0, 0.0, 0.0), backend: str = "auto",
                abort_check=None, view=None) -> tuple[torch.Tensor, torch.Tensor]:
    """The left and right views, display sRGB (H, W, 3) in 0..1 on the splat's device. view: the viewer's camera
    (world-to-camera 4x4, OpenCV axes), None: the source camera; the eyes are b / 2 to each side of it."""
    scale_x, scale_y = out_w / splat.width, out_h / splat.height
    k = rig.zoom
    fx, fy = splat.fx * k * scale_x, splat.fy * k * scale_y
    back = srgb_to_linear(torch.tensor(background, dtype=torch.float32, device=splat.means.device))
    views = []
    for sign in (-1.0, 1.0):  # left eye, then right eye
        if abort_check is not None:
            abort_check()
        cx_eye = splat.cx + sign * rig.shift_px
        cx = (splat.width / 2 + k * (cx_eye - splat.width / 2)) * scale_x
        cy = (splat.height / 2 + k * (splat.cy - splat.height / 2)) * scale_y
        rgb, alpha = rasterize(splat, sign * rig.baseline / 2, fx, fy, cx, cy, out_w, out_h, backend, view)
        linear = rgb * alpha[..., None] + back * (1 - alpha[..., None])
        views.append(linear_to_srgb(linear))
    return views[0], views[1]


def render_mono(splat: Splat, out_w: int, out_h: int, background=(0.0, 0.0, 0.0), backend: str = "auto", view=None) -> torch.Tensor:
    """The plain (2D) view from the camera itself, display sRGB (H, W, 3) in 0..1: no eye offset, screen shift or edge zoom."""
    scale_x, scale_y = out_w / splat.width, out_h / splat.height
    back = srgb_to_linear(torch.tensor(background, dtype=torch.float32, device=splat.means.device))
    rgb, alpha = rasterize(splat, 0.0, splat.fx * scale_x, splat.fy * scale_y, splat.cx * scale_x, splat.cy * scale_y, out_w, out_h, backend, view)
    return linear_to_srgb(rgb * alpha[..., None] + back * (1 - alpha[..., None]))


def render_formats(splat: Splat, rig: Rig, formats, out_w: int, out_h: int, settings: StereoSettings, background=(0.0, 0.0, 0.0),
                   abort_check=None, view=None) -> dict:
    """{format: picture (H, W', 3) uint8 numpy} for the requested formats; each view is rendered once."""
    pictures = {}
    stereo = [fmt for fmt in formats if fmt != "mono"]
    if stereo:
        left, right = render_pair(splat, rig, out_w, out_h, background, abort_check=abort_check, view=view)
        for fmt in stereo:
            pictures[fmt] = compose(left, right, fmt, settings)
        del left, right
    if "mono" in formats:
        if abort_check is not None:
            abort_check()
        center = render_mono(splat, out_w, out_h, background, view=view)
        pictures["mono"] = (center.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()
    return pictures


def compose(left: torch.Tensor, right: torch.Tensor, fmt: str, settings: StereoSettings):
    """A final picture (H, W', 3) uint8 numpy array in the requested stereo format."""
    if fmt == "anaglyph":
        image = anaglyph(left, right, settings.method, settings.swap)
    elif fmt == "sbs":
        image = torch.cat([left, right], 1)
    elif fmt == "sbs_cross":
        image = torch.cat([right, left], 1)
    elif fmt == "sbs_half":
        h, w = left.shape[:2]
        half = lambda view: F.interpolate(view.permute(2, 0, 1)[None], size=(h, max(1, w // 2)), mode="area")[0].permute(1, 2, 0)
        image = torch.cat([half(left), half(right)], 1)
    else:
        raise ValueError(f"Unknown stereo format {fmt!r}")
    return (image.clamp(0, 1) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()
