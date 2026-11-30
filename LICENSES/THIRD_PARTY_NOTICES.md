# Third-party notices and provenance

## ComfyUI-Sharp integration

Selected loader and inference logic is adapted from `PozzettiAndrea/ComfyUI-Sharp`, commit `92c0015af61b71e6fd88301cfb336e7034f19796`, under GPL-3.0. The complete upstream license text is retained in `COMFYUI-SHARP-GPL-3.0.txt`. Modified integration files are identified in their module docstrings.

## Apple SHARP architecture

The files under `gaussian_stereo/sharp/` originate from the vendored SHARP implementation in ComfyUI-Sharp and retain Apple copyright headers. Apple Software License: `APPLE-SOFTWARE-LICENSE.txt`. Original Apple repository: https://github.com/apple-aiml-research/ml-sharp

The model checkpoint is not included. If downloaded, it is subject to `APPLE-MODEL-LICENSE.txt` and the attribution statement in that agreement.

## Gaussian viewer

`web/gaussian_preview.js` and `web/viewer_gaussian.html` are based on the Gaussian preview implementation from `PozzettiAndrea/comfy-3d-viewers` (GPL-3.0-or-later), with substantial modifications for stereo rendering, camera controls, and the current UI. Upstream: https://github.com/PozzettiAndrea/comfy-3d-viewers

## gsplat.js

`web/js/gsplat-bundle.js` bundles `gsplat.js` 1.2.9, originally published by Dylan Ebert and distributed under the MIT License. Upstream source: https://github.com/dylanebert/gsplat.js. The bundled file is retained from the project's previously approved viewer build. Its bundle does not contain a complete standalone copy of the package's license text; the upstream MIT license should be consulted at the source repository.

## Other dependencies

The runtime model code uses ComfyUI-provided PyTorch operations, attention and model-management facilities. It does not vendor ComfyUI or PyTorch. The browser bundle and upstream projects may include additional third-party components; consult their upstream package manifests and license notices for the complete transitive dependency inventory.

## WanGP port (formerly wan2gp-sharp-stereo, then wan2gp-splat-studio, now wan2gp-stereo3d-studio)

This folder is a WanGP plugin port of `Well-Made/ComfyUI-SHARP-Gaussian-Stereo`, distributed under the same GPL-3.0 license (`../LICENSE`). Changes made for WanGP:

- `sharp/` (formerly `gaussian_stereo/sharp/`): the ComfyUI imports of `model.py` are replaced by `../compat.py`, which provides the same layer, attention and memory helpers with plain PyTorch. The network is unchanged.
- `sharp_engine.py` replaces `sharp_model.py` and `sharp_inference.py`: WanGP's checkpoint locator and downloader instead of ComfyUI's `folder_paths` and `hf_hub_download`, and a plain PyTorch module moved between VRAM and RAM instead of a ComfyUI `ModelPatcher`.
- `plugin.py` and `web_app.py` replace `nodes.py` and `web/gaussian_preview.js`: a WanGP tab and a small FastAPI app that serves the viewer and the generated splats.
- `web/viewer_gaussian.html`: loads the last splat when opened, saves views through the plugin API, shows status messages and pauses while its WanGP tab is hidden. In Stereo 3D Studio its stereo part was rewritten: parallel eye cameras whose baseline comes from the shared 3D settings, composited by `web/js/stereo-compositor.js` (anaglyph / side by side, screen-plane shift); the toe-in mode, the relative baseline slider and the perceived-depth slider were removed.

## Stereo 3D Studio

Splat Studio became Stereo 3D Studio, focused on 3D pictures and videos for red / cyan anaglyph glasses and side-by-side viewers. The Character tool (LHM++ avatars) and all its vendored code, priors and licences were removed. Added: `stereo/` (stereo rig, rendering of the eye views with WanGP's PyTorch splat renderer or gsplat, Dubois / half-colour / optimized / colour / grey anaglyphs, PNG and MP4 exports with the source's audio) and `web/js/stereo-compositor.js` (the same rig and anaglyph matrices in the viewers, and the 3D settings shared with the exports). The video pipeline keeps SHARP's own relief: the Depth Pro 2 guided and smooth per-region depth corrections, the experimental per-pixel correction and the Depth Anything 3 comparison were removed. Depth Pro 2 is now only used for the focal-length estimate (or a manual focal length), and a SHARP-only temporal scale smoothing was added. The clip's depth range is recorded for the exports.

## Video tool (Depth Pro 2)

`video/depth_pro_2/` holds the inference code of Depth Pro 2 (Apple, https://github.com/apple-aiml-research/ml-depth-pro-2): `model.py`, `streaming.py` and `network/` are unchanged; `utils.py` keeps only `default_device` (the image / video readers of the command line tool, which need PyAV and pillow-heif, are not used). Apple's software license and acknowledgements are in `DEPTHPRO2-SOFTWARE-LICENSE.txt` and `DEPTHPRO2-ACKNOWLEDGEMENTS.txt`. The weights are not included; they are downloaded from Apple's server and are licensed for research purposes only (`DEPTHPRO2-MODEL-LICENSE.txt`).

`video/video_engine.py` (pipeline, depth alignment, 2x2 Gaussian merging, flicker measurement, clip depth range), `video/spz.py` (.spz writer / reader) and `web/video_player.html` (player built on WanGP's vendored Spark and three.js, both MIT, with the stereo compositor) are written for this plugin. `sharp_engine.py` gained `predict_gaussians`, the in-memory half of the former `predict`.
