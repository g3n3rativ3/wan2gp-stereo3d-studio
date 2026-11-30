"""Web side of Stereo 3D Studio: the generated splats (pictures and video sequences), the stereo viewers and their settings.

The viewers (web/viewer_gaussian.html, a gsplat.js page, and web/video_player.html, a Spark page) are served by a small
FastAPI app that WanGP mounts behind its own authentication. It only serves the files of the plugin's splat folder, each PLY
described by a JSON sidecar holding the camera to open it with and the depth range used by the stereo rig.

The 3D settings (strength, screen plane, anaglyph method...) belong to the viewers, where they are tuned with the glasses
on; the viewers send them here so that the exports made from the WanGP panel (or by Deepy) look like the preview.
"""

from __future__ import annotations

import base64
import json
import re
import shutil
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

from .stereo.render import StereoSettings

WEB_DIR = Path(__file__).resolve().parent / "web"
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\- ]{0,200}\.ply$")
_SEQUENCE = re.compile(r"^video_[A-Za-z0-9_\-]{1,120}$")
_FRAME = re.compile(r"^frame_\d{4,6}\.spz$")
_SPARK_FILES = {"three.module.js", "three.core.js", "spark.module.min.js", "OrbitControls.js", "Pass.js"}
_DISPLAYS = ("mono", "anaglyph", "sbs", "sbs_cross")
_MAX_SCREENSHOT_BYTES = 128 << 20
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
SETTINGS_FILE = "stereo_settings.json"


def spark_dir() -> Path | None:
    """WanGP's vendored Spark + three.js (shared/gradio/vendor/spark)."""
    try:
        import shared
        folder = Path(shared.__file__).resolve().parent / "gradio" / "vendor" / "spark"
    except Exception:
        return None
    return folder if folder.is_dir() else None


def safe_stem(value: str, fallback: str = "image") -> str:
    stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", Path(str(value or "")).stem).strip("_")
    return stem[:60] or fallback


def is_splat_ply(path) -> bool:
    try:
        from shared.mesh3d.splats import is_splat_ply as wangp_is_splat_ply
        return wangp_is_splat_ply(str(path))
    except ImportError:
        with open(path, "rb") as handle:
            header = handle.read(4096).decode("latin-1", "ignore")
        return header.startswith("ply") and all(name in header for name in ("f_dc_0", "opacity", "scale_0", "rot_0"))


class ResultStore:
    """The splats of the plugin's folder, the last one made or opened, and the viewers' 3D settings."""

    def __init__(self, folder_getter, export_folder_getter=None):
        self._folder_getter = folder_getter
        self._export_folder_getter = export_folder_getter or folder_getter
        self._latest = None
        self._latest_sequence = None
        self._settings = None
        self._views = {}      # (kind, name) -> the viewer's camera for that splat / sequence
        self._viewed = {}     # kind -> the name the viewer shows
        self._ejected = set() # kinds whose viewer was emptied with Eject (not reloaded on its own until a new scene is shown)
        self._lock = threading.Lock()

    @property
    def folder(self) -> Path:
        return Path(self._folder_getter()).expanduser().resolve()

    # ----- 3D settings shared by the viewers and the exports -----
    def settings(self) -> dict:
        with self._lock:
            if self._settings is None:
                data = {}
                try:
                    data = json.loads((self.folder / SETTINGS_FILE).read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    pass
                self._settings = self._clean_settings(data)
            return dict(self._settings)

    def stereo_settings(self) -> StereoSettings:
        return StereoSettings.from_dict(self.settings())

    @staticmethod
    def _clean_settings(data: dict) -> dict:
        clean = StereoSettings.from_dict(data).as_dict()
        display = data.get("display") if isinstance(data, dict) else None
        clean["display"] = display if display in _DISPLAYS else "anaglyph"
        return clean

    def update_settings(self, data: dict) -> dict:
        current = self.settings()
        current.update({key: value for key, value in (data or {}).items() if key in ("strength", "screen", "method", "swap", "fill_edges", "display")})
        clean = self._clean_settings(current)
        with self._lock:
            self._settings = clean
            try:
                self.folder.mkdir(parents=True, exist_ok=True)
                (self.folder / SETTINGS_FILE).write_text(json.dumps(clean, indent=1), encoding="utf-8")
            except OSError as error:
                print(f"[Stereo 3D Studio] Could not save the 3D settings: {error}")
        return dict(clean)

    # ----- the viewers' camera, per splat / sequence (used by the exports) -----
    def set_view(self, kind: str, name: str, pose: dict | None) -> bool:
        """Record what a viewer shows: kind "scene" (a PLY) or "sequence", its name and its camera
        ({"view": 16 numbers, "convention": "gsplat" | "three"}; None or omitted: the original camera)."""
        if kind == "scene":
            known = self.path_of(name) is not None
        elif kind == "sequence":
            known = self.sequence_dir(name) is not None
        else:
            known = False
        if not known:
            return False
        if pose is not None:
            from .stereo.render import view_matrix
            values = pose.get("view") if isinstance(pose, dict) else None
            if not (isinstance(values, list) and len(values) == 16):
                return False
            pose = {"view": values, "convention": "three" if pose.get("convention") == "three" else "gsplat"}
            if view_matrix(pose) is None:
                pose = None  # the original camera (or an unusable matrix)
        with self._lock:
            self._viewed[kind] = name
            self._views[(kind, name)] = pose
            self._ejected.discard(kind)
        return True

    def eject(self, kind: str) -> bool:
        """The viewer of this kind ("scene" or "sequence") was emptied: nothing is shown until a scene is shown again."""
        if kind not in ("scene", "sequence"):
            return False
        with self._lock:
            self._viewed.pop(kind, None)
            self._ejected.add(kind)
        return True

    def unejected(self, kind: str) -> None:
        """A scene of this kind is about to be shown again (Show the Last... buttons)."""
        with self._lock:
            self._ejected.discard(kind)

    def is_ejected(self, kind: str) -> bool:
        with self._lock:
            return kind in self._ejected

    def view_of(self, kind: str, name: str) -> dict | None:
        with self._lock:
            return self._views.get((kind, name))

    def viewed(self, kind: str) -> str | None:
        with self._lock:
            return self._viewed.get(kind)

    # ----- single splats: <folder>/<name>.ply + <name>.json -----
    def new_path(self, source_name: str, suffix: str = ".ply", prefix: str = "sharp") -> Path:
        folder = self.folder
        folder.mkdir(parents=True, exist_ok=True)
        base = f"{prefix}_{time.strftime('%Y-%m-%d_%H-%M-%S')}_{safe_stem(source_name)}"
        path, index = folder / f"{base}{suffix}", 2
        while path.exists():
            path, index = folder / f"{base}_{index}{suffix}", index + 1
        return path

    def path_of(self, name: str) -> Path | None:
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            return None
        folder = self.folder
        path = (folder / name).resolve()
        return path if path.parent == folder and path.is_file() else None

    def register(self, ply_path: Path, metadata: dict | None = None, source: str = "") -> dict:
        ply_path = Path(ply_path).resolve()
        if ply_path.parent != self.folder:
            raise ValueError("Only splats of the plugin's folder can be shown")
        metadata = dict(metadata or {})
        sidecar = {
            "filename": ply_path.name,
            "source": source,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            **{key: metadata[key] for key in ("num_gaussians", "image_width", "image_height", "focal_length_px", "focal_length_mm", "precision",
                                                "intrinsic", "extrinsic", "disparity_range", "depth_range") if key in metadata},
        }
        ply_path.with_suffix(".json").write_text(json.dumps(sidecar, indent=1), encoding="utf-8")
        with self._lock:
            self._latest = ply_path.name
            self._ejected.discard("scene")
        return self.describe(ply_path.name)

    def import_ply(self, path) -> dict:
        """Copy a splat PLY chosen by the user into the plugin's folder and make it the current one."""
        path = Path(path)
        if path.suffix.lower() != ".ply" or not path.is_file():
            raise ValueError("Choose a .ply file")
        if not is_splat_ply(path):
            raise ValueError("This PLY is not a 3D Gaussian Splat (it lacks the f_dc / opacity / scale / rot properties)")
        if path.resolve().parent == self.folder:
            target = path.resolve()
        else:
            target = self.new_path(path.stem)
            shutil.copyfile(path, target)
            sidecar = path.with_suffix(".json")
            if sidecar.is_file():
                try:
                    data = json.loads(sidecar.read_text(encoding="utf-8"))
                    data["filename"] = target.name
                    target.with_suffix(".json").write_text(json.dumps(data, indent=1), encoding="utf-8")
                except (OSError, ValueError):
                    pass
        with self._lock:
            self._latest = target.name
            self._ejected.discard("scene")
        return self.describe(target.name)

    def sidecar(self, name: str) -> dict:
        path = self.path_of(name)
        if path is None:
            return {}
        try:
            return json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _ensure_depth_range(self, path: Path, info: dict) -> dict:
        """Splats made before the stereo exports (or imported): measure their depth range once and keep it in the sidecar."""
        if info.get("depth_range"):
            return info
        try:
            from .stereo.render import splat_depth_range, splat_from_ply
            splat = splat_from_ply(path, info)
            info["depth_range"] = list(splat_depth_range(splat))
            if not info.get("intrinsic"):
                info.update(intrinsic=[[splat.fx, 0, splat.cx], [0, splat.fy, splat.cy], [0, 0, 1]], image_width=splat.width,
                            image_height=splat.height, camera_guessed=True)
            info.setdefault("filename", path.name)
            path.with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        except Exception as error:
            print(f"[Stereo 3D Studio] Depth range of {path.name} unavailable: {error}")
        return info

    def describe(self, name: str) -> dict | None:
        path = self.path_of(name)
        if path is None:
            return None
        info = self._ensure_depth_range(path, self.sidecar(name))
        stat = path.stat()
        return {
            "id": f"{path.name}:{stat.st_mtime_ns}",
            "kind": "scene",
            "filename": path.name,
            "path": str(path),
            "url": f"ply/{path.name}?v={stat.st_mtime_ns}",
            "size_mb": round(stat.st_size / 2 ** 20, 2),
            "num_gaussians": info.get("num_gaussians"),
            "focal_length_mm": info.get("focal_length_mm"),
            "source": info.get("source", ""),
            "intrinsics": info.get("intrinsic"),
            "extrinsics": info.get("extrinsic"),
            "depth_range": info.get("depth_range"),
            "camera_guessed": bool(info.get("camera_guessed")),
        }

    def latest(self) -> dict | None:
        with self._lock:
            name = self._latest
        if name and self.path_of(name):
            return self.describe(name)
        folder = self.folder
        if not folder.is_dir():
            return None
        candidates = sorted((path for path in folder.glob("*.ply") if _NAME.fullmatch(path.name)), key=lambda path: path.stat().st_mtime, reverse=True)
        return self.describe(candidates[0].name) if candidates else None

    # ----- video sequences: <folder>/video_<date>_<name>/{manifest.json, frames/frame_0000.spz...} -----
    def new_sequence_dir(self, source_name: str) -> Path:
        folder = self.folder
        base = f"video_{time.strftime('%Y-%m-%d_%H-%M-%S')}_{safe_stem(source_name, 'video')}"
        path, index = folder / base, 2
        while path.exists():
            path, index = folder / f"{base}_{index}", index + 1
        path.mkdir(parents=True)
        return path

    def sequence_dir(self, name: str) -> Path | None:
        if not isinstance(name, str) or not _SEQUENCE.fullmatch(name):
            return None
        folder = self.folder
        path = (folder / name).resolve()
        return path if path.parent == folder and (path / "manifest.json").is_file() else None

    def describe_sequence(self, name: str) -> dict | None:
        path = self.sequence_dir(name)
        if path is None:
            return None
        try:
            manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not manifest.get("depth_range"):  # sequences made before the stereo exports: measure it once, as the exports do
            try:
                from .stereo.export import sequence_depth_range
                manifest["depth_range"] = list(sequence_depth_range(path, manifest, "cpu"))
                (path / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
            except Exception as error:
                print(f"[Stereo 3D Studio] Depth range of {name} unavailable: {error}")
        manifest.update(name=name, url=f"seq/{name}/frames/", kind="sequence", filename=name, path=str(path))
        return manifest

    def register_sequence(self, path: Path) -> dict:
        with self._lock:
            self._latest_sequence = Path(path).name
            self._ejected.discard("sequence")
        return self.describe_sequence(Path(path).name)

    def latest_sequence(self) -> dict | None:
        name = self._latest_sequence
        if name and self.sequence_dir(name):
            return self.describe_sequence(name)
        folder = self.folder
        if not folder.is_dir():
            return None
        candidates = sorted((p for p in folder.glob("video_*") if (p / "manifest.json").is_file() and _SEQUENCE.fullmatch(p.name)),
                            key=lambda p: (p / "manifest.json").stat().st_mtime, reverse=True)
        return self.describe_sequence(candidates[0].name) if candidates else None

    def frame_path(self, name: str, frame: str) -> Path | None:
        folder = self.sequence_dir(name)
        if folder is None or not _FRAME.fullmatch(frame or ""):
            return None
        path = folder / "frames" / frame
        return path if path.is_file() else None

    # ----- views saved from the viewers: WanGP's image outputs folder -----
    def save_screenshot(self, data_url: str, display: str, source: str = "") -> Path:
        if not isinstance(data_url, str) or not data_url.startswith("data:image/png;base64,"):
            raise ValueError("Expected a PNG data URL")
        encoded = data_url.split(",", 1)[1]
        if len(encoded) > _MAX_SCREENSHOT_BYTES * 4 // 3 + 4:
            raise ValueError("Screenshot too large")
        data = base64.b64decode(encoded, validate=True)
        if not data.startswith(_PNG_SIGNATURE):
            raise ValueError("Not a PNG image")
        stem = re.sub(r"^(?:sharp|video)_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_", "", safe_stem(source, "view"))
        suffix = {"anaglyph": "anaglyph_view", "sbs": "sbs_view", "sbs_cross": "crosseyed_view"}.get(display, "view")
        folder = Path(self._export_folder_getter()).expanduser().resolve()
        folder.mkdir(parents=True, exist_ok=True)
        base = f"stereo3d_{time.strftime('%Y-%m-%d_%H-%M-%S')}_{stem}_{suffix}"
        path, index = folder / f"{base}.png", 2
        while path.exists():
            path, index = folder / f"{base}_{index}.png", index + 1
        path.write_bytes(data)
        return path


def create_app(store: ResultStore, on_screenshot=None):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    no_cache = {"Cache-Control": "no-cache"}

    @app.get("/", response_class=HTMLResponse)
    def index():
        return HTMLResponse((WEB_DIR / "viewer_gaussian.html").read_text(encoding="utf-8"), headers=no_cache)

    @app.get("/favicon.ico")
    def favicon():
        return Response(status_code=204)

    @app.get("/js/{name}")
    def script(name: str):
        if name not in ("gsplat-bundle.js", "stereo-compositor.js"):
            raise HTTPException(404, "Unknown script")
        return FileResponse(WEB_DIR / "js" / name, media_type="text/javascript", headers=no_cache)

    @app.get("/video", response_class=HTMLResponse)
    def video_player():
        return HTMLResponse((WEB_DIR / "video_player.html").read_text(encoding="utf-8"), headers=no_cache)

    @app.get("/vendor/spark/{name}")
    def spark_file(name: str):
        folder = spark_dir()
        if folder is None or name not in _SPARK_FILES or not (folder / name).is_file():
            raise HTTPException(404, "Spark is not available in this WanGP version")
        return FileResponse(folder / name, media_type="text/javascript", headers={"Cache-Control": "private, max-age=86400"})

    def _public(data: dict) -> dict:
        return {key: value for key, value in data.items() if key not in ("path", "source_path")}

    @app.get("/api/settings")
    def get_settings():
        return JSONResponse(store.settings(), headers={"Cache-Control": "no-store"})

    @app.post("/api/settings")
    async def post_settings(request: Request):
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
        except ValueError as error:
            raise HTTPException(400, str(error))
        return JSONResponse(store.update_settings(body), headers={"Cache-Control": "no-store"})

    @app.post("/api/view")
    async def post_view(request: Request):
        try:
            body = await request.json()
            ok = isinstance(body, dict) and store.set_view(str(body.get("kind")), str(body.get("name")), body.get("pose"))
        except ValueError as error:
            raise HTTPException(400, str(error))
        if not ok:
            raise HTTPException(400, "Unknown splat or unusable camera")
        return JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})

    @app.post("/api/eject")
    async def eject(request: Request):
        try:
            body = await request.json()
        except ValueError as error:
            raise HTTPException(400, str(error))
        if not (isinstance(body, dict) and store.eject(str(body.get("kind")))):
            raise HTTPException(400, "kind must be scene or sequence")
        return JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})

    @app.get("/api/sequences/latest")
    def latest_sequence():
        if store.is_ejected("sequence"):
            raise HTTPException(404, "Ejected")
        manifest = store.latest_sequence()
        if manifest is None:
            raise HTTPException(404, "No video splat yet")
        return JSONResponse(_public(manifest), headers={"Cache-Control": "no-store"})

    @app.get("/api/sequence/{name}")
    def sequence(name: str):
        manifest = store.describe_sequence(name)
        if manifest is None:
            raise HTTPException(404, "Unknown sequence")
        return JSONResponse(_public(manifest), headers={"Cache-Control": "no-store"})

    @app.get("/seq/{name}/frames/{frame}")
    def sequence_frame(name: str, frame: str):
        path = store.frame_path(name, frame)
        if path is None:
            raise HTTPException(404, "Unknown frame")
        return FileResponse(path, media_type="application/octet-stream", headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/api/latest")
    def latest():
        if store.is_ejected("scene"):
            raise HTTPException(404, "Ejected")
        result = store.latest()
        if result is None:
            raise HTTPException(404, "No splat yet")
        return JSONResponse(_public(result), headers={"Cache-Control": "no-store"})

    @app.get("/api/result/{name}")
    def result(name: str):
        described = store.describe(name)
        if described is None:
            raise HTTPException(404, "Unknown splat")
        return JSONResponse(_public(described), headers={"Cache-Control": "no-store"})

    @app.get("/ply/{name}")
    def ply(name: str):
        path = store.path_of(name)
        if path is None:
            raise HTTPException(404, "Unknown splat")
        return FileResponse(path, media_type="application/octet-stream", headers={"Cache-Control": "private, max-age=3600"})

    @app.post("/api/screenshot")
    async def screenshot(request: Request):
        try:
            body = await request.json()
            path = store.save_screenshot(body.get("image"), str(body.get("display") or "mono"), str(body.get("source") or ""))
        except (ValueError, TypeError, AttributeError) as error:
            raise HTTPException(400, str(error))
        if on_screenshot is not None:
            try:
                on_screenshot(path)
            except Exception as error:
                print(f"[Stereo 3D Studio] Screenshot hook failed: {error}")
        return {"name": path.name, "path": str(path)}

    return app
