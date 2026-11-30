"""SHARP checkpoint management and single-image inference for WanGP.

Adapted from ComfyUI-SHARP-Gaussian-Stereo (sharp_model.py and sharp_inference.py, themselves
adapted from ComfyUI-Sharp, GPL-3.0). ComfyUI's model patcher and folder_paths are replaced by:

* WanGP's checkpoint locator and downloader: the checkpoint is looked up in every configured
  checkpoints folder (Configuration > Checkpoints Paths, "ckpts" by default) and, when it is
  missing, downloaded from Hugging Face into "<first checkpoints folder>/sharp/".
* a plain PyTorch module moved between the GPU and the RAM, so that WanGP can take the VRAM back.
"""

from __future__ import annotations

import gc
import hashlib
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SHARP_REPO_ID = "apple/Sharp"
SHARP_FILENAME = "sharp_2572gikvuh.pt"
SHARP_FOLDER = "sharp"
CHECKPOINT_RELPATH = f"{SHARP_FOLDER}/{SHARP_FILENAME}"
INTERNAL_SHAPE = (1536, 1536)
PRECISIONS = ("fp16", "bf16", "fp32", "auto")
DEFAULT_FOCAL_MM = 30.0

_DTYPE_NAMES = {torch.float16: "fp16", torch.bfloat16: "bf16", torch.float32: "fp32"}


def log(message: str) -> None:
    print(f"[Stereo 3D Studio / SHARP] {message}", flush=True)


def download_def() -> dict:
    """WanGP download definition of the checkpoint: apple/Sharp/sharp_2572gikvuh.pt -> <checkpoints>/sharp/."""
    return {"repoId": SHARP_REPO_ID, "sourceFolderList": [""], "fileList": [[SHARP_FILENAME]], "targetFolderList": [SHARP_FOLDER]}


def locate_checkpoint() -> str | None:
    from shared.utils import files_locator as fl
    return fl.locate_file(CHECKPOINT_RELPATH, error_if_none=False)


def ensure_checkpoint(status=None) -> str:
    """Path of the checkpoint, downloaded first when no checkpoints folder holds it."""
    path = locate_checkpoint()
    if path:
        return path
    from shared.utils import files_locator as fl
    from shared.utils.download import process_files_def
    target = os.path.abspath(fl.get_smart_download_location(SHARP_FILENAME, SHARP_FOLDER))
    log(f"Downloading {SHARP_FILENAME} (about 2.7 GB) from huggingface.co/{SHARP_REPO_ID} to {target}")
    if status is not None:
        status("Downloading the SHARP checkpoint (about 2.7 GB)")
    process_files_def(**download_def())
    path = locate_checkpoint()
    if not path:
        raise RuntimeError(f"The SHARP checkpoint could not be found after its download (expected {target}).")
    log(f"Checkpoint ready: {path}")
    return path


def default_device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def resolve_dtype(precision: str, device: torch.device) -> torch.dtype:
    precision = (precision or "fp16").lower()
    if precision not in PRECISIONS:
        raise ValueError(f"Unsupported SHARP precision: {precision}")
    if device.type != "cuda":
        return torch.float32  # half precision on the CPU is slow and poorly supported
    bf16_ok = torch.cuda.is_bf16_supported()
    if precision == "fp32":
        return torch.float32
    if precision == "bf16":
        return torch.bfloat16 if bf16_ok else torch.float16
    if precision == "auto":
        return torch.bfloat16 if bf16_ok else torch.float16
    return torch.float16


def focal_mm_to_px(width: float, height: float, f_mm: float) -> float:
    """35 mm equivalent focal length to pixels (diagonal of a 36 x 24 mm frame)."""
    return float(f_mm * np.sqrt(width ** 2 + height ** 2) / np.sqrt(36 ** 2 + 24 ** 2))


def exif_focal_35mm(image) -> float | None:
    """The 35 mm equivalent focal length recorded by the camera, when the picture has one."""
    try:
        exif = image.getexif()
        value = exif.get_ifd(0x8769).get(41989) or exif.get(41989)  # FocalLengthIn35mmFilm
        value = float(value)
        return value if 5.0 <= value <= 1000.0 else None
    except Exception:
        return None


def load_rgb(path_or_image):
    """An RGB PIL image (EXIF orientation applied) and the EXIF 35 mm focal length, if any."""
    from PIL import Image, ImageOps
    image = path_or_image if isinstance(path_or_image, Image.Image) else Image.open(path_or_image)
    focal = exif_focal_35mm(image)
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (0, 0, 0))
        background.paste(rgba, mask=rgba.split()[-1])
        image = background
    return image.convert("RGB"), focal


class _MonodepthCache:
    def __init__(self):
        self.key = None
        self.monodepth_output = None
        self.image_resized = None

    def clear(self):
        self.key = self.monodepth_output = self.image_resized = None


def _monodepth_to(output, device):
    from .sharp.model import MonodepthOutput
    return MonodepthOutput(
        disparity=output.disparity.to(device),
        encoder_features=[value.to(device) for value in output.encoder_features],
        decoder_features=output.decoder_features.to(device),
        output_features=[value.to(device) for value in output.output_features],
        intermediate_features=[value.to(device) for value in output.intermediate_features],
    )


class SharpEngine:
    """Owns the SHARP predictor: lazy loading, precision changes, GPU <-> RAM moves and inference."""

    def __init__(self):
        self.lock = threading.RLock()
        self.predictor = None
        self.dtype = None
        self.checkpoint = None
        self._cache = _MonodepthCache()

    # ----- model lifetime -------------------------------------------------------------------
    @property
    def loaded(self) -> bool:
        return self.predictor is not None

    @property
    def on_gpu(self) -> bool:
        if self.predictor is None:
            return False
        parameter = next(self.predictor.parameters(), None)
        return parameter is not None and parameter.device.type == "cuda"

    def offload(self) -> None:
        """Move the predictor to the RAM (WanGP takes the VRAM back); the next run moves it back."""
        with self.lock:
            if self.predictor is not None and self.on_gpu:
                self.predictor.to("cpu")
                log("Model moved to RAM")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def release(self) -> None:
        """Forget the predictor and the cached encoding (RAM and VRAM)."""
        with self.lock:
            if self.predictor is None and self._cache.key is None:
                return
            self.predictor = None
            self.dtype = None
            self._cache.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            log("Model released")

    def weights_bytes(self) -> int:
        if self.predictor is None:
            return 0
        return sum(parameter.numel() * parameter.element_size() for parameter in self.predictor.parameters())

    def vram_needed(self) -> int:
        """Rough peak VRAM of a run: weights + the activations estimate of the SHARP encoder."""
        if self.predictor is None:
            return 0
        try:
            activations = int(self.predictor.memory_required([1, 3, *INTERNAL_SHAPE]))
        except Exception:
            activations = 7 << 30
        return self.weights_bytes() + activations

    @staticmethod
    def _read_state_dict(path: str) -> dict:
        try:
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except Exception:
            state = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        elif isinstance(state, dict) and len(state) == 1:
            only = next(iter(state.values()))
            if isinstance(only, dict):
                state = only
        if not isinstance(state, dict):
            raise RuntimeError(f"Unexpected SHARP checkpoint content in {path}")
        return state

    def load(self, precision: str = "fp16", device: torch.device | None = None, status=None):
        """The predictor in the requested precision (in RAM or VRAM, wherever it already is)."""
        device = device or default_device()
        dtype = resolve_dtype(precision, device)
        with self.lock:
            if self.predictor is not None and self.dtype == dtype:
                return self.predictor
            path = ensure_checkpoint(status)
            self.release()
            if status is not None:
                status(f"Loading SHARP ({_DTYPE_NAMES[dtype]})")
            from . import compat
            from .sharp import PredictorParams, create_predictor

            started = time.time()
            log(f"Loading checkpoint {path} ({_DTYPE_NAMES[dtype]})")
            state_dict = self._read_state_dict(path)
            # The official checkpoint stores FP32 tensors; with assign=True they would keep that dtype.
            for key, tensor in list(state_dict.items()):
                if torch.is_tensor(tensor) and tensor.is_floating_point() and tensor.dtype != dtype:
                    state_dict[key] = tensor.to(dtype=dtype)
            with torch.device("meta"):
                predictor = create_predictor(PredictorParams(), dtype=dtype, device=None, operations=compat.ops)
            result = predictor.load_state_dict(state_dict, strict=False, assign=True)
            del state_dict
            if result.unexpected_keys:
                log(f"Ignored {len(result.unexpected_keys)} unexpected checkpoint tensors")
            # Buffers that the checkpoint does not hold are created on the CPU, as the ComfyUI node does.
            for name, buffer in list(predictor.named_buffers()):
                if buffer.device.type == "meta":
                    parent = predictor
                    *parents, leaf = name.split(".")
                    for part in parents:
                        parent = getattr(parent, part)
                    parent._buffers[leaf] = torch.zeros_like(buffer, device="cpu")
            missing = [name for name, parameter in predictor.named_parameters() if parameter.device.type == "meta"]
            if missing:
                raise RuntimeError(f"The SHARP checkpoint misses {len(missing)} weights (first: {missing[0]}); delete {path} so that it is downloaded again.")
            predictor.eval().requires_grad_(False)
            self.predictor, self.dtype, self.checkpoint = predictor, dtype, path
            log(f"SHARP ready in {time.time() - started:.1f}s ({self.weights_bytes() / 2 ** 30:.2f} GB of weights)")
            return predictor

    # ----- inference --------------------------------------------------------------------------
    @torch.no_grad()
    def predict_gaussians(self, image, f_px: float, precision: str = "fp16", status=None, abort_check=None, use_cache: bool = True):
        """Run SHARP on one RGB image (PIL or HxWx3 uint8) with a focal length in pixels.

        Returns the Gaussians (``Gaussians3D``, batch of one, OpenCV camera space, on the compute device)."""
        from . import compat
        from .sharp.gaussians import unproject_gaussians

        image_np = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image, dtype=np.uint8)
        if image_np.ndim != 3 or image_np.shape[2] != 3:
            raise ValueError("SHARP expects one RGB image")
        height, width = image_np.shape[:2]
        device = default_device()
        with self.lock:
            compat.set_abort_check(abort_check)
            try:
                predictor = self.load(precision, device, status=status)
                if abort_check is not None:
                    abort_check()
                if not self.on_gpu and device.type == "cuda":
                    if status is not None:
                        status("Moving SHARP to the GPU")
                    predictor.to(device)
                model_dtype = self.dtype
                key = (hashlib.sha256(image_np.tobytes()).hexdigest()[:24], image_np.shape, model_dtype)
                started = time.time()
                if use_cache and self._cache.key == key:
                    monodepth_output = _monodepth_to(self._cache.monodepth_output, device)
                    image_resized = self._cache.image_resized.to(device)
                    log("Reusing the encoding of the same image")
                else:
                    self._cache.clear()
                    if status is not None:
                        status("Estimating depth and encoding the image")
                    image_tensor = torch.from_numpy(image_np.copy()).float().to(device).permute(2, 0, 1) / 255.0
                    image_resized = F.interpolate(image_tensor[None], size=INTERNAL_SHAPE, mode="bilinear", align_corners=True).to(dtype=model_dtype)
                    del image_tensor
                    monodepth_output, _ = predictor.encode(image_resized)
                    if use_cache:  # single pictures: a new focal length re-runs the decoder only
                        self._cache.key = key
                        self._cache.monodepth_output = _monodepth_to(monodepth_output, "cpu")
                        self._cache.image_resized = image_resized.cpu()
                    compat.model_management.soft_empty_cache()
                    if use_cache:
                        log(f"Encoded in {time.time() - started:.1f}s")
                if abort_check is not None:
                    abort_check()
                if status is not None:
                    status("Predicting the 3D Gaussians")
                started = time.time()
                disparity_factor = torch.tensor([f_px / width], dtype=image_resized.dtype, device=device)
                gaussians_ndc = predictor.decode(monodepth_output, image_resized, disparity_factor)
                del monodepth_output
                intrinsics = torch.tensor([[f_px, 0, width / 2, 0], [0, f_px, height / 2, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=torch.float32, device=device)
                intrinsics[0] *= INTERNAL_SHAPE[0] / width
                intrinsics[1] *= INTERNAL_SHAPE[1] / height
                gaussians = unproject_gaussians(gaussians_ndc, torch.eye(4, device=device), intrinsics, INTERNAL_SHAPE)
                del gaussians_ndc
                if use_cache:
                    log(f"Decoded in {time.time() - started:.1f}s")
                return gaussians
            finally:
                compat.set_abort_check(None)

    def predict(self, image, output_path: str | os.PathLike, focal_length_mm: float = DEFAULT_FOCAL_MM, precision: str = "fp16",
                status=None, abort_check=None) -> dict:
        """Run SHARP on one RGB image (PIL or HxWx3 uint8) and write a 3D Gaussian Splat PLY.

        Returns the PLY metadata (camera intrinsics/extrinsics, size, number of Gaussians)."""
        from . import compat
        from .sharp.gaussians import save_ply

        image_np = np.asarray(image.convert("RGB") if hasattr(image, "convert") else image, dtype=np.uint8)
        height, width = image_np.shape[:2]
        focal_length_mm = float(focal_length_mm) if focal_length_mm and focal_length_mm > 0 else DEFAULT_FOCAL_MM
        f_px = focal_mm_to_px(width, height, focal_length_mm)
        with self.lock:
            try:
                gaussians = self.predict_gaussians(image_np, f_px, precision, status, abort_check)
                if status is not None:
                    status("Writing the PLY")
                output_path = Path(output_path)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                _, metadata = save_ply(gaussians, f_px, (height, width), output_path)
                try:  # depth range of the visible surface, for the stereo rig of the exports and the viewer
                    from .stereo.render import depth_range_of, visible_depth
                    depth = visible_depth(gaussians.mean_vectors[0], gaussians.opacities[0].reshape(-1), f_px, f_px, width / 2, height / 2, width, height)
                    found = depth_range_of(depth)
                    if found is not None:
                        metadata["depth_range"] = [round(found[0], 5), round(found[1], 5)]
                except Exception as error:
                    log(f"Depth range not measured: {error}")
                del gaussians
                metadata["focal_length_mm"] = focal_length_mm
                metadata["precision"] = _DTYPE_NAMES[self.dtype]
                log(f"Saved {output_path} ({metadata['num_gaussians']:,} Gaussians)")
                return metadata
            finally:
                compat.model_management.soft_empty_cache()


class OffloadHandle:
    """Duck-typed stand-in for an mmgp offload object, for WanGP's offload registry: the toolbar's
    "Unload Models" and paused generations call unload_all(); releasing the extensions calls release()."""

    def __init__(self, engine: SharpEngine):
        self.engine = engine

    def unload_all(self):
        self.engine.offload()

    def release(self):
        self.engine.release()
