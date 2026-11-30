"""Stereo 3D Studio: 3D pictures and videos for red / cyan anaglyph glasses (and side-by-side viewers) in WanGP.

* Picture: one image -> a 3D Gaussian Splat (Apple SHARP, port of https://github.com/Well-Made/ComfyUI-SHARP-Gaussian-Stereo)
  -> a stereo pair rendered from it -> anaglyph / side-by-side pictures.
* Video: a clip -> one SHARP splat per frame (focal length estimated by Apple Depth Pro 2 or given, optional scale
  steadying) -> anaglyph / side-by-side videos (with the source's sound).
* Stereo viewers (picture and video) with free camera moves, showing the same rig as the exports.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

import gradio as gr

from shared.gradio.progress import WangpProgress
from shared.utils.plugins import WAN2GPPlugin
from shared.utils.process_locks import acquire_GPU_ressources, release_GPU_ressources

from .sharp_engine import CHECKPOINT_RELPATH, DEFAULT_FOCAL_MM, OffloadHandle, SharpEngine, download_def, load_rgb, locate_checkpoint, log
from .stereo.anaglyph import METHOD_LABELS, METHODS
from .stereo.export import export_image, export_sequence
from .stereo.render import DISPLAY_FORMAT, FORMAT_LABELS, FORMATS, StereoSettings
from .video.video_engine import DepthPro2Engine, VideoSplatPipeline, dp2_files, dp2_ready
from .web_app import ResultStore, create_app, safe_stem

PlugIn_Name = "Stereo 3D Studio"
PlugIn_Id = "Stereo3DStudio"
WEB_PATH = "/stereo3d-studio"
OFFLOAD_SHARP = "Stereo 3D Studio - SHARP"
OFFLOAD_DP2 = "Stereo 3D Studio - Depth Pro 2"
SPLAT_SUBFOLDER = "stereo3d_studio"
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
_VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
_SHARP_DEFAULT_NEED = 17 << 29   # about 8.5 GB in FP16 before SHARP is loaded

PRECISION_CHOICES = [("FP16 (recommended)", "fp16"), ("BF16", "bf16"), ("FP32 (more VRAM)", "fp32"), ("Auto", "auto")]
DP2_CHOICES = [("Depth Pro 2 H+ (best, 3.5 GB)", "depthpro2-h"), ("Depth Pro 2 L (1.3 GB)", "depthpro2-l"),
               ("Depth Pro 2 B (386 MB)", "depthpro2-b"), ("Depth Pro 2 S (97 MB)", "depthpro2-s")]
STABILIZE_CHOICES = [("Off: SHARP as it is", "off"), ("SHARP Smoothed: steadies the overall scale over time", "smoothed")]
FOCAL_CHOICES = [("Estimate with Depth Pro 2", "auto"), ("Manual", "manual")]
DENSITY_CHOICES = [("Full (1.2 M Gaussians / frame)", "full"), ("Balanced (about 740 k)", "balanced"), ("Light (about 300 k)", "light")]
STEP_CHOICES = [("Every frame", 1), ("Every 2nd frame", 2), ("Every 3rd frame", 3)]
FORMAT_CHOICES = [(FORMAT_LABELS[key], key) for key in FORMATS]
HEIGHT_CHOICES = [("Source size", 0), ("2160 p", 2160), ("1440 p", 1440), ("1080 p", 1080), ("720 p", 720)]
CHROMA_CHOICES = [("Compatible (4:2:0, plays everywhere)", "420"), ("Sharpest anaglyph colours (4:4:4, VLC / mpv / PC players)", "444")]

ICON = """<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">
<path d="M2 9.5h20"/><path d="M3 9.5l1.2 6.2a2 2 0 0 0 2 1.6h2.6a2 2 0 0 0 1.9-1.4L12 12l1.3 3.9a2 2 0 0 0 1.9 1.4h2.6a2 2 0 0 0 2-1.6L21 9.5"/>
<path d="M2 9.5L4.5 5"/><path d="M22 9.5L19.5 5"/></svg>"""

# Runs in the WanGP page: shows a new splat (picture) or sequence (video) in the viewer iframe, which keeps its 3D settings.
CUSTOM_JS = r"""
window.wangpStereo3DShow = function (payload) {
    let data = payload;
    try { if (typeof payload === 'string') data = payload ? JSON.parse(payload) : null; } catch (error) { data = null; }
    if (!data || !data.url) return;
    const root = window.gradioApp ? window.gradioApp() : document;
    const frame = root.querySelector('#stereo3d-studio-viewer iframe');
    if (!frame) return;
    const base = frame.dataset.src.split('?')[0];
    if (data.kind === 'sequence') {  // a video: the sequence player
        frame.src = base + 'video?embedded=1&seq=' + encodeURIComponent(data.name) + '&t=' + Date.now();
        return;
    }
    const src = frame.getAttribute('src') || '';
    if (!src || src.includes('/video?')) {  // not opened yet, or showing a video: open the picture viewer on this splat
        frame.src = base + '?embedded=1&ply=' + encodeURIComponent(data.filename);
        return;
    }
    frame.contentWindow?.postMessage({type: 'LOAD_MESH_URL', url: data.url, filename: data.filename, depthRange: data.depth_range,
        extrinsics: data.extrinsics, intrinsics: data.intrinsics, timestamp: Date.now()}, window.location.origin);
};
"""

VIEWER_HTML = f"""<div class="wangp-addon-web-view" id="stereo3d-studio-viewer">
  <iframe data-src=".{WEB_PATH}/?embedded=1" title="Stereo 3D Studio viewer" allow="fullscreen; clipboard-write"
          style="width:100%;height:calc(100vh - 170px);min-height:560px;border:0;border-radius:6px;background:#1a1a1a"></iframe>
</div>"""

PICTURE_HELP_MD = """**Tips**
- Sharp, photo-like pictures with clear depth cues work best. SHARP rebuilds the scene for *small* viewpoint changes, which is exactly what a stereo pair needs.
- The focal length (35 mm equivalent) changes the reconstructed depth. Photos that carry it in their EXIF data use it automatically; for AI pictures 24-35 mm is usually right.
- The first run downloads the SHARP checkpoint (about 2.7 GB) into WanGP's checkpoints folder (`<checkpoints>/sharp/`).

<small>SHARP weights © Apple, under the [Apple Machine Learning Research Model License](https://huggingface.co/apple/Sharp) (research use only, no commercial use).</small>"""

VIDEO_HELP_MD = """**How it works**
- **SHARP** turns every frame into a 3D splat, with its own relief. It needs the clip's **focal length**: AI videos carry no EXIF, so **Depth Pro 2** (Apple) estimates it from the whole clip, or you give it (*Manual*, 35 mm equivalent; then Depth Pro 2 is not loaded at all). A shorter focal length gives a deeper scene.
- **Scale**: SHARP's scale may vary a little from frame to frame, which makes the 3D "breathe". The relief of a frame is never changed, only its overall size:
  - *Off*: SHARP as it is.
  - *SHARP Smoothed*: smooths SHARP's frame-to-frame scale changes over about a quarter of a second, and keeps the slow, real changes (a camera moving in).
- The final 3D video is rendered from these splats: a left and a right camera per frame, then the anaglyph / side-by-side picture. The source's sound is put back.
- **Density**: *Balanced* merges SHARP's hidden back layer 2x2 (only seen in the gaps the stereo opens); *Light* is softer and 4x lighter. The player keeps every frame in the GPU (about 16 bytes per Gaussian): about 12 MB per frame in *Balanced*, so a 20 s clip at 24 fps (480 frames) needs about 6 GB of the browser's GPU memory, and about 2.5 GB in *Light* or with *Every 2nd frame*. The exports are not limited by this: they render one frame at a time.
- Areas hidden behind the subjects are guessed frame by frame: with a strong 3D they can shimmer at the edges of the subjects.
- Depth Pro 2 never changes the depth: it only estimates the focal length, and is only downloaded when it does so: from Apple's server into `<checkpoints>/depthpro2/` (H+ 3.5 GB + 94 MB focal estimator). It needs timm 1.0.27 or newer.

<small>Depth Pro 2 and SHARP weights © Apple, Apple Machine Learning Research Model License (research use only, no commercial use).</small>"""

OUTPUT_HELP_MD = """**3D settings**: the **3D strength**, **screen plane** and **anaglyph colours** are set in the viewer on the right (look at it with your glasses on): the exports use the same values.
- *3D strength* is the depth budget, in % of the picture width: 2-4 % is comfortable on a monitor. Higher is stronger, but more tiring and with more ghosting.
- *Screen plane* 0 % puts the nearest object on the screen and everything behind it (most comfortable); higher values make the scene come out of the screen.
- *Dubois* colours give the least ghosting with red / cyan glasses (red filter on the left eye). *Half colour* / *Optimized* avoid the shimmer of saturated reds; *Grey* has no colour and the least ghosting.

**Two steps**: *Build the 3D Scene* makes the splat (the 3D scene, an intermediate file kept in the plugin's folder) and opens it in the viewer. *Save the Final Picture / Video* renders the anaglyph / side-by-side files into WanGP's outputs. *Also Save the Final... Right After Building* does the second step automatically, from the original camera.

**Saving after adjusting the view**: move the camera in the viewer (orbit, pan, mouse wheel), tune the 3D, then click **Save Final Picture / Save Final Video** in the viewer: it saves in the viewer's *Display* mode (anaglyph, side by side, cross-eyed, or *Mono*: a normal 2D picture / video from that camera). The panel's *Save the Final Picture / Video* buttons save the formats ticked in *Final Formats* instead. The whole picture, or every frame of the video, is rendered again at full quality from the viewer's camera, with the source's sound. *Screenshot* in the viewer only saves what is on screen, at the viewer's size (one frame for videos). The viewer's splat size slider is a display aid and is not saved. The picture's focal length is used when SHARP builds the scene: change it, then click *Build the 3D Scene* again.

**Files** go to WanGP's outputs folders (pictures: PNG; videos: MP4 with the source's sound). Side-by-side files are for VR headsets, 3D TVs (half width) or free viewing.
Anaglyph videos: *Compatible* (4:2:0) plays everywhere but halves the colour resolution, which adds a little colour fringing through the glasses; *4:4:4* keeps every colour pixel (play it with VLC or mpv)."""


def _hex(value) -> str:
    return value if isinstance(value, str) and value.startswith("#") and len(value) == 7 else "#000000"


class Stereo3DStudioPlugin(WAN2GPPlugin):
    def __init__(self):
        super().__init__()
        self.name = PlugIn_Name
        self.version = "1.6.0"
        self.description = "3D pictures and videos for red / cyan anaglyph glasses (and side-by-side viewers), from Apple SHARP splats, with a stereo preview."
        self.sharp = SharpEngine()
        self.dp2 = DepthPro2Engine()
        self.results = ResultStore(self.splat_folder, self.images_folder)
        self._offload_registered = set()

    # ----- WanGP hooks ------------------------------------------------------------------------
    def setup_ui(self):
        self.request_global("server_config")
        self.request_global("release_model")
        self.request_global("is_generation_in_progress")
        self.request_component("state")
        self.add_tab(tab_id=PlugIn_Id, label=PlugIn_Name, component_constructor=self.create_ui, icon=ICON)
        self.register_web_app(WEB_PATH, self.create_web_app)
        self.add_custom_js(CUSTOM_JS)
        self.register_deepy_toolbox(
            "3D pictures and videos for red / cyan anaglyph glasses (or side-by-side 3D viewers) with Stereo 3D Studio (Apple SHARP splats).",
            guide="image_to_3d turns one picture into a 3D picture (anaglyph red / cyan by default, or side by side). "
                  "video_to_3d turns a video clip (up to 20 s) into a 3D video, with the source's sound. "
                  "Both use the 3D strength / screen plane / anaglyph colours set in the Stereo 3D Studio viewer unless given.")
        common = {
            "formats": {"type": "array", "items": {"enum": list(FORMATS)},
                        "description": "anaglyph (red / cyan glasses, default), sbs (side by side, VR / parallel), sbs_half (3D TVs), sbs_cross (cross-eyed)."},
            "strength": {"description": "3D strength: depth budget in % of the width (2-4 comfortable); default: the viewer's.", "minimum": 0, "maximum": 10},
            "screen": {"description": "Screen plane, 0 (everything behind the screen) to 100 (everything in front); default: the viewer's.", "minimum": 0, "maximum": 100},
            "method": {"enum": list(METHODS), "description": "Anaglyph colours (dubois by default)."},
        }
        self.register_deepy_action(
            self.image_to_3d, summary="Make a 3D picture (anaglyph red / cyan or side by side) from one image.",
            paths={"image": "read"},
            routing="Turning a picture or photo into a 3D / stereoscopic / anaglyph (red-cyan) picture",
            parameters={
                "image": {"description": "A Gallery media id or an authorized path of the source image."},
                "focal_length_mm": {"description": "35 mm equivalent focal length; omitted: the EXIF value when the photo has one, else 30.", "minimum": 5, "maximum": 500},
                **common,
            },
            example={"plugin": "wan2gp_stereo3d_studio", "action": "image_to_3d", "arguments": {"image": "@outputs/photo.png"}})
        self.register_deepy_action(
            self.video_to_3d, summary="Make a 3D video (anaglyph red / cyan or side by side) from a video clip, with its sound.",
            paths={"video": "read"},
            routing="Turning a video into a 3D / stereoscopic / anaglyph (red-cyan) video",
            parameters={
                "video": {"description": "A Gallery media id or an authorized path of the source video."},
                "start_s": {"description": "Start of the clip in seconds (0 by default).", "minimum": 0},
                "duration_s": {"description": "Length of the clip in seconds, 1 to 20 (5 by default).", "minimum": 1, "maximum": 20},
                "focal_length_mm": {"description": "35 mm equivalent focal length of the clip; omitted: estimated by Depth Pro 2.", "minimum": 5, "maximum": 500},
                "scale": {"enum": ["off", "smoothed"],
                          "description": "Scale steadying: off (SHARP as it is, default), smoothed (smooths SHARP's scale over time)."},
                **common,
            },
            example={"plugin": "wan2gp_stereo3d_studio", "action": "video_to_3d", "arguments": {"video": "@outputs/clip.mp4", "duration_s": 5}})

    def query_checkpoint_inventory(self):
        return [
            {"name": "SHARP (Apple)", "download_defs": [download_def()], "files": [CHECKPOINT_RELPATH]},
        ] + [
            {"name": f"Depth Pro 2 {label.split(' (')[0].replace('Depth Pro 2 ', '')} (Apple, video depth)", "files": dp2_files(key)[:1]}
            for label, key in DP2_CHOICES
        ] + [
            {"name": "Depth Pro 2 focal-length estimator (shared by all sizes)", "files": dp2_files("depthpro2-h")[1:]}
        ]

    # ----- paths ------------------------------------------------------------------------------
    def _config(self) -> dict:
        return getattr(self, "server_config", None) or {}

    def splat_folder(self) -> str:
        """The intermediate splats (PLY pictures, video sequences): <3D outputs>/stereo3d_studio."""
        config = self._config()
        root = config.get("mesh_save_path") or config.get("save_path") or "outputs"
        return os.path.join(root, SPLAT_SUBFOLDER)

    def images_folder(self) -> str:
        config = self._config()
        return config.get("image_save_path") or config.get("save_path") or "outputs"

    def videos_folder(self) -> str:
        return self._config().get("save_path") or "outputs"

    def create_web_app(self):
        return create_app(self.results)

    # ----- GPU / VRAM -------------------------------------------------------------------------
    def _register_offload(self):
        try:
            from shared.utils import offload_registry
        except Exception as error:
            log(f"Could not register with WanGP's model unloading: {error}")
            return
        for name, handle, release in ((OFFLOAD_SHARP, OffloadHandle(self.sharp), self.sharp.release),
                                      (OFFLOAD_DP2, OffloadHandle(self.dp2), self.dp2.release)):
            if name in self._offload_registered:
                continue
            try:
                offload_registry.register_offloadobj(name, handle, release_fn=release)
                self._offload_registered.add(name)
            except Exception as error:
                log(f"Could not register {name} with WanGP's model unloading: {error}")

    def _make_room(self, status, need: int, own_name: str):
        """Free the VRAM others keep when the model would not fit (other models first, then the idle main model)."""
        import torch
        if not torch.cuda.is_available():
            return
        from . import compat
        if compat.model_management.get_free_memory() >= need:
            return
        try:
            from shared.utils import offload_registry
            others = [name for name in offload_registry.registered_names() if name != own_name]
            if others:
                offload_registry.unload_vram(others)
        except Exception as error:
            log(f"Could not unload the other extensions: {error}")
        if compat.model_management.get_free_memory() >= need:
            return
        busy = getattr(self, "is_generation_in_progress", None)
        release = getattr(self, "release_model", None)
        if callable(release) and not (callable(busy) and busy()):
            status("Unloading the main WanGP model to free VRAM")
            from shared.utils.model_unload import model_unload_guard
            with model_unload_guard():
                release()
            torch.cuda.empty_cache()
            log("Main WanGP model unloaded to make room for Stereo 3D Studio")

    def _with_gpu(self, state, engine, own_name: str, default_need: int, work, status, ui=False, gen=None):
        """Run work() while holding WanGP's GPU lock (a running generation pauses meanwhile)."""
        self._register_offload()
        acquire_GPU_ressources(state, PlugIn_Id, PlugIn_Name, gr=gr if ui else None)
        try:
            if engine is not None:
                need = engine.vram_needed() if hasattr(engine, "vram_needed") else 0
                need = need or default_need
                if engine.on_gpu:
                    need -= engine.weights_bytes()
                self._make_room(status, need, own_name)
            if gen is not None:
                from shared.utils.download_progress import download_operation
                scope = download_operation(gen)  # downloads report to this progress bar / Stop button
            else:
                scope = nullcontext()
            with scope:
                return work()
        finally:
            # The model stays in VRAM for quick reruns until WanGP needs it back.
            keep = engine is not None and engine.on_gpu
            release_GPU_ressources(state, PlugIn_Id, keep_resident=keep, process_name=PlugIn_Name,
                                   release_vram_callback=engine.offload if keep else None)

    def generate(self, state, image, output_path, focal_length_mm, precision, status, abort_check=None, ui=False, gen=None) -> dict:
        """SHARP: one picture -> splat."""
        return self._with_gpu(state, self.sharp, OFFLOAD_SHARP, _SHARP_DEFAULT_NEED,
                              lambda: self.sharp.predict(image, output_path, focal_length_mm=focal_length_mm, precision=precision, status=status, abort_check=abort_check),
                              status, ui=ui, gen=gen)

    def make_video(self, state, video_path, output_dir, start_s, duration_s, step, dp2_preset, stabilize, density,
                   status, abort_check=None, ui=False, gen=None, focal_mm=None) -> dict:
        """SHARP on every frame of a clip: a sequence of .spz splats. focal_mm None: estimated by Depth Pro 2."""
        pipeline = VideoSplatPipeline(self.sharp, self.dp2)

        def work():
            if focal_mm is None:
                self.sharp.offload()  # Depth Pro 2 runs first, SHARP after it
            return pipeline.run(video_path, output_dir, start_s=start_s, duration_s=duration_s, step=step, dp2_preset=dp2_preset,
                                stabilize=stabilize, density=density, focal_mm=focal_mm, status=status, abort_check=abort_check)
        return self._with_gpu(state, self.sharp, OFFLOAD_SHARP, _SHARP_DEFAULT_NEED, work, status, ui=ui, gen=gen)

    # ----- stereo exports ---------------------------------------------------------------------
    def _settings(self, strength=None, screen=None, method=None) -> StereoSettings:
        settings = self.results.stereo_settings()
        if strength is not None:
            settings.strength = float(min(10.0, max(0.0, float(strength))))
        if screen is not None:
            settings.screen = float(min(100.0, max(0.0, float(screen))))
        if method in METHODS:
            settings.method = method
        return settings

    @staticmethod
    def _export_stem(source: str, fallback: str) -> str:
        stem = safe_stem(source, fallback)
        for prefix in ("sharp_", "video_"):  # names of the intermediate splats: <prefix><date>_<name>
            if stem.startswith(prefix) and len(stem) > len(prefix) + 20:
                stem = stem[len(prefix) + 20:] or stem
        return f"stereo3d_{time.strftime('%Y-%m-%d_%H-%M-%S')}_{stem}"

    def export_picture(self, state, result: dict, formats, settings: StereoSettings, max_height: int, status, abort_check=None,
                       ui=False, gen=None, out_dir=None, pose=None) -> dict:
        if not result:
            raise ValueError("No picture scene yet: build one in the Picture tab (or open a splat) first.")
        info = self.results.sidecar(result["filename"])
        if result.get("depth_range"):
            info["depth_range"] = result["depth_range"]
        stem = self._export_stem(result.get("source") or result["filename"], "picture")
        return self._with_gpu(state, None, OFFLOAD_SHARP, 0,
                              lambda: export_image(result["path"], info, settings, formats, out_dir or self.images_folder(), stem, max_height,
                                                   status=status, abort_check=abort_check, pose=pose),
                              status, ui=ui, gen=gen)

    def export_video(self, state, manifest: dict, formats, settings: StereoSettings, max_height: int, chroma: str, status, abort_check=None,
                     ui=False, gen=None, out_dir=None, pose=None) -> dict:
        if not manifest:
            raise ValueError("No video scene yet: build one in the Video tab first.")
        source = manifest.get("source_path")
        source = source if source and os.path.isfile(source) else None
        stem = self._export_stem(manifest.get("source") or manifest["name"], "video")
        return self._with_gpu(state, None, OFFLOAD_SHARP, 0,
                              lambda: export_sequence(manifest["path"], settings, formats, out_dir or self.videos_folder(), stem, source_video=source,
                                                      max_height=max_height, chroma=chroma, status=status, abort_check=abort_check, pose=pose),
                              status, ui=ui, gen=gen)

    # ----- Deepy ------------------------------------------------------------------------------
    @staticmethod
    def _deepy_callbacks(ctx):
        def status(text):
            ctx.progress(None, None, text, force=True)

        def abort_check():
            if ctx.cancelled():
                raise InterruptedError("Stopped")
        return status, abort_check

    @staticmethod
    def _deepy_out_dir(ctx, folder: str) -> str:
        probe = Path(folder) / "stereo3d_probe.png"
        return folder if ctx.can_write(probe) else str(Path(ctx.outputs_dir))

    def image_to_3d(self, ctx, image: str, formats: list | None = None, strength: float | None = None, screen: float | None = None,
                    method: str | None = None, focal_length_mm: float | None = None) -> dict:
        """Make a 3D picture (anaglyph / side by side PNG) from one image; returns the files."""
        source = Path(image)  # WanGP has already turned Gallery ids and @aliases into checked absolute paths
        if not source.is_file():
            return {"status": "error", "error": f"Image not found: {image}"}
        try:
            picture, exif_focal = load_rgb(source)
        except Exception as error:
            return {"status": "error", "error": f"Unreadable image {source.name}: {error}"}
        focal = float(focal_length_mm) if focal_length_mm else (exif_focal or DEFAULT_FOCAL_MM)
        status, abort_check = self._deepy_callbacks(ctx)
        target = self.results.new_path(source.name)
        try:
            metadata = self.generate(ctx.state, picture, target, focal, "fp16", status, abort_check)
            result = self.results.register(target, metadata, source=source.name)
            exported = self.export_picture(ctx.state, result, formats or ["anaglyph"], self._settings(strength, screen, method), 0, status, abort_check,
                                           out_dir=self._deepy_out_dir(ctx, self.images_folder()))
        except InterruptedError:
            return {"status": "stopped"}
        except ValueError as error:
            return {"status": "error", "error": str(error)}
        return {"status": "done", "output_file": exported["files"][0], "generated_files": exported["files"], "splat": str(target),
                "focal_length_mm": focal, "viewer": f"Open the {PlugIn_Name} tab to see it in 3D and move the camera."}

    def video_to_3d(self, ctx, video: str, start_s: float = 0.0, duration_s: float = 5.0, formats: list | None = None, strength: float | None = None,
                    screen: float | None = None, method: str | None = None, focal_length_mm: float | None = None, scale: str = "off") -> dict:
        """Make a 3D video (anaglyph / side by side MP4, with the source's sound) from a clip; returns the files."""
        source = Path(video)
        if not source.is_file():
            return {"status": "error", "error": f"Video not found: {video}"}
        status, abort_check = self._deepy_callbacks(ctx)
        target = self.results.new_sequence_dir(source.name)
        try:
            self.make_video(ctx.state, str(source), target, float(start_s or 0), float(min(20.0, max(1.0, duration_s or 5))), 1, "depthpro2-h",
                            scale if scale in ("off", "smoothed") else "off", "balanced", status, abort_check,
                            focal_mm=float(focal_length_mm) if focal_length_mm else None)
            manifest = self.results.register_sequence(target)
            exported = self.export_video(ctx.state, manifest, formats or ["anaglyph"], self._settings(strength, screen, method), 0, "420", status,
                                         abort_check, out_dir=self._deepy_out_dir(ctx, self.videos_folder()))
        except InterruptedError:
            import shutil
            shutil.rmtree(target, ignore_errors=True)
            return {"status": "stopped"}
        except (ValueError, RuntimeError) as error:
            import shutil
            shutil.rmtree(target, ignore_errors=True)
            return {"status": "error", "error": str(error)}
        return {"status": "done", "output_file": exported["files"][0], "generated_files": exported["files"], "frames": len(manifest["frames"]),
                "audio": exported.get("audio", False), "viewer": f"Open the {PlugIn_Name} tab to play it in 3D."}

    # ----- UI ---------------------------------------------------------------------------------
    def _gallery_media(self, state, kind: str, suffixes: set):
        try:
            picked = self.deepy.selected()
            if picked and picked.get("kind") == kind and os.path.isfile(picked.get("path", "")):
                return picked["path"]
        except Exception:
            pass
        gen = (state or {}).get("gen", {}) if isinstance(state, dict) else {}
        files = list(gen.get("file_list") or [])
        selected = gen.get("selected")
        order = ([selected] if isinstance(selected, int) and 0 <= selected < len(files) else []) + list(range(len(files) - 1, -1, -1))
        for index in order:
            path = files[index]
            if isinstance(path, str) and Path(path).suffix.lower() in suffixes and os.path.isfile(path):
                return path
        return None

    @staticmethod
    def _sequence_summary(manifest: dict) -> str:
        metrics = manifest.get("metrics") or {}
        parts = [f"**{manifest['name']}**", f"{len(manifest['frames'])} frames at {manifest['fps']:g} fps",
                 f"{manifest['gaussians_per_frame']:,} Gaussians/frame", f"{manifest['size_mb']} MB", f"{manifest['seconds']:g} s"]
        if manifest.get("focal_length_mm"):
            source = "estimated by Depth Pro 2" if manifest.get("focal_source") == "depth_pro_2" else "manual"
            parts.append(f"focal {manifest['focal_length_mm']:g} mm ({source})")

        def pct(key):
            value = metrics.get(key)
            return "n/a" if value is None or value != value else f"{value:.2f} %"
        line = f"  \nDepth flicker between frames: SHARP {pct('sharp_flicker')}"
        if (manifest.get("settings") or {}).get("stabilize", "off") != "off":
            line += f" → steadied {pct('result_flicker')}"
            if metrics.get("scale_min") is not None:
                line += f" (scale ×{metrics['scale_min']:g} to ×{metrics['scale_max']:g})"
        return " · ".join(parts) + line

    @staticmethod
    def _summary(result: dict, extra: str = "") -> str:
        parts = [f"**{result['filename']}**", f"{result['size_mb']} MB"]
        if result.get("num_gaussians"):
            parts.append(f"{result['num_gaussians']:,} Gaussians")
        if result.get("focal_length_mm"):
            parts.append(f"focal {result['focal_length_mm']:g} mm")
        if result.get("camera_guessed"):
            parts.append("camera guessed (splat made elsewhere)")
        return " · ".join(parts) + (f"  \n{extra}" if extra else "")

    @staticmethod
    def _export_summary(exported: dict, settings: StereoSettings) -> str:
        rig = exported["rig"]
        names = ", ".join(f"`{Path(path).name}`" for path in exported["files"])
        width, height = exported["size"]
        line = (f"3D strength {settings.strength:g} %, screen plane {settings.screen:g} %, {METHOD_LABELS[settings.method].split(' (')[0]} colours · "
                f"eyes {rig['baseline'] * 1000:.0f} mm apart, screen at {rig['convergence']:.2f} m · {width}×{height}")
        line += " · viewer's camera" if exported.get("viewer_camera") else " · original camera"
        if "audio" in exported:
            line += " · with sound" if exported["audio"] else " · no sound in the source"
        return f"Saved in WanGP's outputs: {names}  \n<small>{line}</small>"

    @staticmethod
    def _payload(result: dict) -> str:
        return json.dumps({key: value for key, value in result.items() if key not in ("path", "source_path")})

    def create_ui(self):
        latest = self.results.latest()
        sharp_note = "" if locate_checkpoint() else "  \n<small>The SHARP checkpoint (about 2.7 GB) will be downloaded on the first run.</small>"
        video_note = "" if dp2_ready("depthpro2-h") else "  \n<small>Depth Pro 2 (focal length estimate) is downloaded from Apple the first time it is used.</small>"

        def stopped(error):
            return isinstance(error, InterruptedError) or type(error).__name__ in ("MediaProcessingAborted", "DownloadCancelled")

        def run_picture(state, image_path, focal_length_mm, use_exif, precision, formats, auto_export, max_height, progress=WangpProgress()):
            if not image_path:
                raise gr.Error("Add a source image first.")
            picture, exif_focal = load_rgb(image_path)
            focal = exif_focal if (use_exif and exif_focal) else float(focal_length_mm or DEFAULT_FOCAL_MM)
            target = self.results.new_path(Path(image_path).name)
            try:
                metadata = self.generate(state, picture, target, focal, precision, progress.status, progress.check_cancelled, ui=True, gen=progress.gen)
            except Exception as error:
                if stopped(error):
                    gr.Info("SHARP was stopped.")
                    return gr.update(), gr.update(), gr.update(), gr.update()
                raise
            result = self.results.register(target, metadata, source=Path(image_path).name)
            note = f"Focal length {focal:g} mm read from the photo's EXIF data." if (use_exif and exif_focal) else ""
            files, export_note = gr.update(), "3D scene ready in the viewer. The final picture is not saved yet: **Save Final Picture**."
            if auto_export and formats:
                settings = self.results.stereo_settings()
                try:
                    exported = self.export_picture(state, result, formats, settings, int(max_height or 0), progress.status, progress.check_cancelled,
                                                   ui=True, gen=progress.gen)
                    files, export_note = exported["files"], self._export_summary(exported, settings)
                except Exception as error:
                    if not stopped(error):
                        raise
            return files, self._summary(result, "  \n".join(part for part in (note, export_note) if part)), self._payload(result), str(target)

        def run_video(state, video_path, start_s, duration_s, step, focal_mode, focal_value, preset, stabilize, density, formats, auto_export,
                      max_height, chroma, progress=WangpProgress()):
            if not video_path:
                raise gr.Error("Add a source video first.")
            video_path = video_path if isinstance(video_path, str) else getattr(video_path, "name", "")
            target = self.results.new_sequence_dir(Path(video_path).name)
            try:
                focal_mm = float(focal_value or DEFAULT_FOCAL_MM) if focal_mode == "manual" else None
                self.make_video(state, video_path, target, float(start_s or 0), float(duration_s or 5), int(step or 1), preset or "depthpro2-h",
                                stabilize or "off", density or "balanced", progress.status, progress.check_cancelled, ui=True, gen=progress.gen,
                                focal_mm=focal_mm)
            except Exception as error:
                import shutil
                shutil.rmtree(target, ignore_errors=True)
                if stopped(error):
                    gr.Info("Building the video scene was stopped.")
                    return gr.update(), gr.update(), gr.update(), gr.update()
                if isinstance(error, (ValueError, RuntimeError)):
                    raise gr.Error(str(error))
                raise
            manifest = self.results.register_sequence(target)
            payload_data = {"kind": "sequence", "name": manifest["name"], "url": manifest["url"]}
            files, export_note = gr.update(), "3D scene ready in the viewer. The final video is not saved yet: **Save Final Video**."
            if auto_export and formats:
                settings = self.results.stereo_settings()
                try:
                    exported = self.export_video(state, manifest, formats, settings, int(max_height or 0), chroma or "420", progress.status,
                                                 progress.check_cancelled, ui=True, gen=progress.gen)
                    files, export_note = exported["files"], self._export_summary(exported, settings)
                except Exception as error:
                    if not stopped(error):
                        raise
            summary = self._sequence_summary(manifest) + (f"  \n{export_note}" if export_note else "")
            return files, summary, json.dumps(payload_data), str(target / "manifest.json")

        def export_current_picture(state, formats, max_height, use_view, progress=WangpProgress()):
            if self.results.is_ejected("scene"):
                raise gr.Error("No picture scene in the viewer (ejected): build one, or click Show the Last Picture Scene in the Viewer.")
            settings = self.results.stereo_settings()
            name = self.results.viewed("scene")  # the picture the viewer shows, else the last one made
            result = (self.results.describe(name) if name else None) or self.results.latest()
            pose = self.results.view_of("scene", result["filename"]) if (use_view and result) else None
            try:
                exported = self.export_picture(state, result, formats, settings, int(max_height or 0), progress.status,
                                               progress.check_cancelled, ui=True, gen=progress.gen, pose=pose)
            except ValueError as error:
                raise gr.Error(str(error))
            except Exception as error:
                if stopped(error):
                    gr.Info("The export was stopped.")
                    return gr.update(), gr.update()
                raise
            return exported["files"], self._export_summary(exported, settings)

        def export_current_video(state, formats, max_height, chroma, use_view, progress=WangpProgress()):
            if self.results.is_ejected("sequence"):
                raise gr.Error("No video scene in the viewer (ejected): build one, or click Show the Last Video Scene in the Viewer.")
            settings = self.results.stereo_settings()
            name = self.results.viewed("sequence")  # the video the player shows, else the last one made
            manifest = (self.results.describe_sequence(name) if name else None) or self.results.latest_sequence()
            pose = self.results.view_of("sequence", manifest["name"]) if (use_view and manifest) else None
            try:
                exported = self.export_video(state, manifest, formats, settings, int(max_height or 0), chroma or "420",
                                             progress.status, progress.check_cancelled, ui=True, gen=progress.gen, pose=pose)
            except (ValueError, RuntimeError) as error:
                raise gr.Error(str(error))
            except Exception as error:
                if stopped(error):
                    gr.Info("The export was stopped.")
                    return gr.update(), gr.update()
                raise
            return exported["files"], self._export_summary(exported, settings)

        def show_last_picture():
            self.results.unejected("scene")
            result = self.results.latest()
            if result is None:
                gr.Info("No picture scene yet.")
                return gr.update()
            return self._payload(result)

        def show_last_video():
            self.results.unejected("sequence")
            manifest = self.results.latest_sequence()
            if manifest is None:
                gr.Info("No video scene yet.")
                return gr.update()
            return json.dumps({"kind": "sequence", "name": manifest["name"], "url": manifest["url"]})

        def picture_from_gallery(state):
            path = self._gallery_media(state, "image", _IMAGE_SUFFIXES)
            if path is None:
                gr.Info("No image found in the WanGP gallery: select or generate one first.")
                return gr.update()
            return path

        def video_from_gallery(state):
            path = self._gallery_media(state, "video", _VIDEO_SUFFIXES)
            if path is None:
                gr.Info("No video found in the WanGP gallery: select or generate one first.")
                return gr.update()
            return path

        def open_ply(file):
            if not file:
                return gr.update(), gr.update(), gr.update()
            path = file if isinstance(file, str) else getattr(file, "name", "")
            try:
                result = self.results.import_ply(path)
            except ValueError as error:
                raise gr.Error(str(error))
            return self._summary(result), self._payload(result), result["path"]

        with gr.Row(equal_height=False):
            with gr.Column(scale=1, min_width=340):
                gr.Markdown(f"### {PlugIn_Name}\n**1.** Build the **3D scene** (preview it in the viewer, move the camera, tune the 3D) · "
                            "**2.** Save the **final picture / video** (anaglyph or side by side) in WanGP's outputs.")
                with gr.Tabs():
                    with gr.Tab("Picture"):
                        gr.Markdown(f"One picture → a 3D scene (Apple SHARP).{sharp_note}")
                        image = gr.Image(label="Source image", type="filepath", sources=["upload", "clipboard"], height=260)
                        with gr.Row():
                            picture_gallery_btn = gr.Button("Use the Image Selected in the WanGP Gallery", size="sm")
                            show_picture_btn = gr.Button("Show the Last Picture Scene in the Viewer", size="sm")
                        focal = gr.Slider(5, 200, value=DEFAULT_FOCAL_MM, step=0.5, label="Focal Length (mm, 35 mm equivalent)",
                                          info="Changes the reconstructed depth. Re-running with another value on the same image is fast.")
                        use_exif = gr.Checkbox(value=True, label="Use the Photo's EXIF Focal Length When Available")
                        precision = gr.Dropdown(PRECISION_CHOICES, value="fp16", label="Precision")
                        picture_btn = gr.Button("Build the 3D Scene", variant="primary")
                        with gr.Accordion("Help", open=False):
                            gr.Markdown(PICTURE_HELP_MD)
                    with gr.Tab("Video"):
                        gr.Markdown(f"A video → a 3D scene per frame (Apple SHARP).{video_note}")
                        video = gr.Video(label="Source video", sources=["upload"], height=230)
                        with gr.Row():
                            video_gallery_btn = gr.Button("Use the Video Selected in the WanGP Gallery", size="sm")
                            show_video_btn = gr.Button("Show the Last Video Scene in the Viewer", size="sm")
                        with gr.Row():
                            video_start = gr.Number(value=0, minimum=0, label="Start (s)", precision=2)
                            video_duration = gr.Slider(1, 20, value=5, step=0.5, label="Duration (s)",
                                                       info="Long clips at full density need a lot of memory in the viewer: see Help.")
                        video_step = gr.Dropdown(STEP_CHOICES, value=1, label="Frames")
                        with gr.Row():
                            video_focal_mode = gr.Radio(FOCAL_CHOICES, value="auto", label="Focal Length")
                            video_focal = gr.Slider(5, 200, value=DEFAULT_FOCAL_MM, step=0.5, label="Focal Length (mm, 35 mm equivalent)", visible=False)
                        video_stabilize = gr.Radio(STABILIZE_CHOICES, value="off", label="Scale")
                        dp2_model = gr.Dropdown(DP2_CHOICES, value="depthpro2-h", label="Depth Pro 2 Model (focal length estimate)")
                        video_density = gr.Radio(DENSITY_CHOICES, value="balanced", label="Density")
                        video_btn = gr.Button("Build the 3D Video Scene", variant="primary")
                        with gr.Accordion("Help", open=False):
                            gr.Markdown(VIDEO_HELP_MD)
                with gr.Accordion("Final Picture / Video (saved in WanGP's outputs)", open=True):
                    formats = gr.CheckboxGroup(FORMAT_CHOICES, value=["anaglyph"], label="Final Formats (buttons below and automatic save)",
                                              info="The viewer's Save Final buttons save in the viewer's Display mode instead.")
                    auto_export = gr.Checkbox(value=True, label="Also Save the Final Picture / Video Right After Building the 3D Scene (original camera)")
                    with gr.Row():
                        max_height = gr.Dropdown(HEIGHT_CHOICES, value=0, label="Final Size")
                        chroma = gr.Dropdown(CHROMA_CHOICES, value="420", label="Final Anaglyph Video Quality")
                    with gr.Row():
                        export_picture_btn = gr.Button("Save the Final Picture", variant="primary", elem_id="stereo3d-save-picture")
                        export_video_btn = gr.Button("Save the Final Video", variant="primary", elem_id="stereo3d-save-video")
                    use_view = gr.Checkbox(value=True, label="From the Viewer's Camera (position, angle, distance)")
                    # clicked by the viewers' "Save Final Picture / Video" buttons: the viewer's Display mode and camera
                    gr.HTML("<style>.stereo3d-hidden{display:none !important;}</style>", padding=False)
                    with gr.Row(elem_classes="stereo3d-hidden"):
                        viewer_picture_btn = gr.Button("Save the viewer's picture", elem_id="stereo3d-viewer-save-picture")
                        viewer_video_btn = gr.Button("Save the viewer's video", elem_id="stereo3d-viewer-save-video")
                    gr.Markdown("<small>Renders the scene shown in the viewer again at full quality, in the formats ticked above, with the viewer's "
                                "3D settings (strength, screen plane, colours) and, when ticked, its camera. <b>Save Final Picture / Video</b> in the viewer "
                                "does the same in the viewer's Display mode (anaglyph, side by side, cross-eyed, or mono: a normal picture / video).</small>")
                    with gr.Accordion("Help", open=False):
                        gr.Markdown(OUTPUT_HELP_MD)
                progress_box = WangpProgress.component(stop=True)
                info = gr.Markdown(self._summary(latest) if latest else "")
                outputs = gr.File(label="Final Pictures / Videos Saved (WanGP's outputs folder)", file_count="multiple", interactive=False)
                with gr.Accordion("3D Scene Files (splats: intermediate, kept in the plugin's folder)", open=False):
                    splat_file = gr.File(label="Current 3D Scene (.ply) or Video Scene Manifest", value=latest["path"] if latest else None, interactive=False)
                    ply_upload = gr.File(label="Open a 3D Scene (Splat .ply)", file_types=[".ply"], type="filepath")
                payload = gr.Textbox(visible=False, elem_id="stereo3d-studio-payload")
            with gr.Column(scale=3, min_width=480):
                gr.HTML(VIEWER_HTML, padding=False)

        show_js = "(payload) => { window.wangpStereo3DShow && window.wangpStereo3DShow(payload); }"
        buttons = [picture_btn, video_btn, export_picture_btn, export_video_btn]
        picture_gallery_btn.click(picture_from_gallery, inputs=[self.state], outputs=[image], show_progress="hidden")
        video_gallery_btn.click(video_from_gallery, inputs=[self.state], outputs=[video], show_progress="hidden")
        show_picture_btn.click(show_last_picture, outputs=[payload], show_progress="hidden").then(fn=None, inputs=[payload], outputs=None, js=show_js)
        show_video_btn.click(show_last_video, outputs=[payload], show_progress="hidden").then(fn=None, inputs=[payload], outputs=None, js=show_js)
        WangpProgress.bind(picture_btn.click, run_picture, inputs=[self.state, image, focal, use_exif, precision, formats, auto_export, max_height],
                           outputs=[outputs, info, payload, splat_file], component=progress_box, hide=buttons
                           ).then(fn=None, inputs=[payload], outputs=None, js=show_js)
        video_focal_mode.change(lambda mode: gr.update(visible=mode == "manual"), inputs=[video_focal_mode], outputs=[video_focal], show_progress="hidden")
        WangpProgress.bind(video_btn.click, run_video, inputs=[self.state, video, video_start, video_duration, video_step, video_focal_mode, video_focal,
                                                               dp2_model, video_stabilize, video_density, formats, auto_export, max_height, chroma],
                           outputs=[outputs, info, payload, splat_file], component=progress_box, hide=buttons
                           ).then(fn=None, inputs=[payload], outputs=None, js=show_js)
        def viewer_format():
            return DISPLAY_FORMAT.get(self.results.settings().get("display"), "anaglyph")

        def viewer_save_picture(state, max_height, progress=WangpProgress()):
            return export_current_picture(state, [viewer_format()], max_height, True, progress)

        def viewer_save_video(state, max_height, chroma, progress=WangpProgress()):
            return export_current_video(state, [viewer_format()], max_height, chroma, True, progress)

        WangpProgress.bind(viewer_picture_btn.click, viewer_save_picture, inputs=[self.state, max_height], outputs=[outputs, info],
                           component=progress_box, hide=buttons)
        WangpProgress.bind(viewer_video_btn.click, viewer_save_video, inputs=[self.state, max_height, chroma], outputs=[outputs, info],
                           component=progress_box, hide=buttons)
        WangpProgress.bind(export_picture_btn.click, export_current_picture, inputs=[self.state, formats, max_height, use_view], outputs=[outputs, info],
                           component=progress_box, hide=buttons)
        WangpProgress.bind(export_video_btn.click, export_current_video, inputs=[self.state, formats, max_height, chroma, use_view], outputs=[outputs, info],
                           component=progress_box, hide=buttons)
        ply_upload.upload(open_ply, inputs=[ply_upload], outputs=[info, payload, splat_file]).then(fn=None, inputs=[payload], outputs=None, js=show_js)
