"""Write 3D Gaussian Splats as .spz (Niantic's compressed splat format, version 2): about 10x smaller than .ply.

Layout (then gzip-compressed): a 16-byte header (magic "NGSP", version, number of points, SH degree, fractional
bits, flags, reserved) followed by the attribute planes: positions (3 x 24-bit fixed point), alphas (uint8),
colours (3 x uint8 SH DC), scales (3 x uint8 log scale), rotations (3 x uint8, x y z of a unit quaternion with w >= 0).
"""

from __future__ import annotations

import gzip
import struct

import numpy as np

SPZ_MAGIC = 0x5053474E
SPZ_VERSION = 2
SH_C0 = 0.28209479177387814
COLOR_SCALE = 0.15
FRACTIONAL_BITS = 12  # 1/4096 m resolution, +-2048 m range


def _to_u8(values: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def encode_spz(means, scales, quats_wxyz, colors_rgb, opacities, compress_level: int = 6) -> bytes:
    """means (N,3) metres, scales (N,3) linear standard deviations, quats (N,4) w x y z, colours (N,3) display RGB in [0,1],
    opacities (N,) in [0,1]."""
    means = np.asarray(means, dtype=np.float64)
    count = int(means.shape[0])
    fixed = np.rint(means * (1 << FRACTIONAL_BITS)).astype(np.int64)
    limit = (1 << 23) - 1
    fixed = np.clip(fixed, -limit, limit) & 0xFFFFFF
    positions = np.stack([(fixed >> shift) & 0xFF for shift in (0, 8, 16)], axis=-1).astype(np.uint8)  # (N,3,3) little endian
    alphas = _to_u8(np.asarray(opacities, dtype=np.float64).reshape(count) * 255.0)
    sh_dc = (np.asarray(colors_rgb, dtype=np.float64) - 0.5) / SH_C0
    colors = _to_u8(sh_dc * (COLOR_SCALE * 255.0) + 0.5 * 255.0)
    log_scales = np.log(np.maximum(np.asarray(scales, dtype=np.float64), 1e-12))
    scale_bytes = _to_u8((log_scales + 10.0) * 16.0)
    quats = np.asarray(quats_wxyz, dtype=np.float64)
    quats = quats / np.maximum(np.linalg.norm(quats, axis=-1, keepdims=True), 1e-12)
    quats = np.where(quats[:, :1] < 0, -quats, quats)
    rotations = _to_u8(quats[:, 1:4] * 127.5 + 127.5)
    header = struct.pack("<IIIBBBB", SPZ_MAGIC, SPZ_VERSION, count, 0, FRACTIONAL_BITS, 0, 0)
    payload = b"".join([header, positions.tobytes(), alphas.tobytes(), colors.tobytes(), scale_bytes.tobytes(), rotations.tobytes()])
    return gzip.compress(payload, compresslevel=compress_level, mtime=0)


def decode_spz(data: bytes) -> dict:
    """Inverse of encode_spz (tests and tools)."""
    raw = gzip.decompress(data)
    magic, version, count, sh_degree, fractional_bits, _flags, _reserved = struct.unpack("<IIIBBBB", raw[:16])
    if magic != SPZ_MAGIC or version != SPZ_VERSION or sh_degree != 0:
        raise ValueError("Unsupported .spz file")
    offset = 16
    pos = np.frombuffer(raw, np.uint8, count * 9, offset).reshape(count, 3, 3).astype(np.int64)
    offset += count * 9
    fixed = pos[..., 0] | (pos[..., 1] << 8) | (pos[..., 2] << 16)
    fixed = np.where(fixed & 0x800000, fixed - (1 << 24), fixed)
    means = fixed / float(1 << fractional_bits)
    alphas = np.frombuffer(raw, np.uint8, count, offset) / 255.0
    offset += count
    colors = (np.frombuffer(raw, np.uint8, count * 3, offset).reshape(count, 3) / 255.0 - 0.5) / COLOR_SCALE * SH_C0 + 0.5
    offset += count * 3
    scales = np.exp(np.frombuffer(raw, np.uint8, count * 3, offset).reshape(count, 3) / 16.0 - 10.0)
    offset += count * 3
    xyz = np.frombuffer(raw, np.uint8, count * 3, offset).reshape(count, 3) / 127.5 - 1.0
    w = np.sqrt(np.maximum(0.0, 1.0 - (xyz ** 2).sum(-1, keepdims=True)))
    return {"means": means, "opacities": alphas, "colors": colors, "scales": scales, "quats": np.concatenate([w, xyz], -1)}
