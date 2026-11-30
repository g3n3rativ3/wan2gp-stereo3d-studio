"""Red / cyan anaglyphs from a stereo pair (red filter over the left eye, cyan over the right eye).

Methods (the browser viewers use the same matrices, see web/viewer_gaussian.html and web/video_player.html):

* ``dubois`` (default): Eric Dubois' least-squares projection ("Conversion of a Stereo Pair to Anaglyph with the
  Least-Squares Projection Method", 2009, red / cyan glasses). The two views are linearised (sRGB curve), each one is
  projected with its 3x3 matrix, both terms are clipped to [0, 1], added, and the sum is encoded back to sRGB. It gives
  the best colours with the least ghosting for common red / cyan glasses.
* ``half_color``: red = luminance of the left view, green / blue = right view. Less retinal rivalry than full colour on
  saturated reds, colours mostly kept.
* ``optimized``: red = 0.7 green + 0.3 blue of the left view (no red at all from the left view: no rivalry on reds),
  green / blue = right view.
* ``color``: red of the left view, green / blue of the right view (brightest colours, most ghosting / rivalry).
* ``gray``: grey left view in red, grey right view in green and blue (no colour, least ghosting).
"""

from __future__ import annotations

import torch

METHODS = ("dubois", "half_color", "optimized", "color", "gray")
METHOD_LABELS = {
    "dubois": "Dubois (best colours, least ghosting)",
    "half_color": "Half colour",
    "optimized": "Optimized (no red in the left eye)",
    "color": "Full colour",
    "gray": "Grey",
}

# Dubois 2009, red / cyan, rows = output R, G, B; columns = input R, G, B (linear RGB)
DUBOIS_LEFT = ((0.437, 0.449, 0.164), (-0.062, -0.062, -0.024), (-0.048, -0.050, -0.017))
DUBOIS_RIGHT = ((-0.011, -0.032, -0.007), (0.377, 0.761, 0.009), (-0.026, -0.093, 1.234))
_LUMA = (0.299, 0.587, 0.114)  # Rec. 601 weights on the display (sRGB) values, as the classic anaglyph recipes


def srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0, 1)
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp_min(1e-12) ** (1 / 2.4) - 0.055)


def _matrix(rows, like: torch.Tensor) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.float32, device=like.device)


def anaglyph(left: torch.Tensor, right: torch.Tensor, method: str = "dubois", swap: bool = False) -> torch.Tensor:
    """Red / cyan anaglyph of two display (sRGB) images [..., 3] in 0..1 (float); returns sRGB [..., 3] in 0..1.

    swap: cyan filter over the left eye (red over the right eye) instead of the usual red-left glasses."""
    if method not in METHODS:
        raise ValueError(f"Unknown anaglyph method {method!r} (one of {', '.join(METHODS)})")
    if swap:
        left, right = right, left
    left, right = left.float().clamp(0, 1), right.float().clamp(0, 1)
    if method == "dubois":
        lin_l, lin_r = srgb_to_linear(left), srgb_to_linear(right)
        term_l = (lin_l @ _matrix(DUBOIS_LEFT, left).T).clamp(0, 1)
        term_r = (lin_r @ _matrix(DUBOIS_RIGHT, right).T).clamp(0, 1)
        return linear_to_srgb(term_l + term_r)
    luma = _matrix(_LUMA, left)
    if method == "gray":
        gray_l, gray_r = left @ luma, right @ luma
        return torch.stack([gray_l, gray_r, gray_r], -1)
    if method == "half_color":
        red = left @ luma
    elif method == "optimized":
        red = 0.7 * left[..., 1] + 0.3 * left[..., 2]
    else:  # color
        red = left[..., 0]
    return torch.stack([red, right[..., 1], right[..., 2]], -1).clamp(0, 1)
