# Upstream source inventory

| Component | Upstream | Version / revision | License / attribution |
|---|---|---|---|
| Source of this WanGP port | https://github.com/Well-Made/ComfyUI-SHARP-Gaussian-Stereo | main branch archive, November 2026 | GPL-3.0; WanGP changes listed in `LICENSES/THIRD_PARTY_NOTICES.md` |
| SHARP model architecture | https://github.com/PozzettiAndrea/ComfyUI-Sharp | commit `92c0015af61b71e6fd88301cfb336e7034f19796`; Apple-authored vendored model files | Apple Software License; Apple copyright notices retained |
| SHARP model loader and inference integration | https://github.com/PozzettiAndrea/ComfyUI-Sharp | commit `92c0015af61b71e6fd88301cfb336e7034f19796` | GPL-3.0; adapted files identify provenance in module docstrings |
| Original SHARP research code | https://github.com/apple-aiml-research/ml-sharp | upstream repository | Apple Software License; Apple acknowledgements retained |
| Gaussian preview widget and viewer | https://github.com/PozzettiAndrea/comfy-3d-viewers | upstream project version reported as `0.2.58` in prior source inspection | GPL-3.0-or-later; modified viewer files |
| gsplat renderer bundle | https://github.com/dylanebert/gsplat.js | package `gsplat` 1.2.9 | MIT; copyright Dylan Ebert (2023) |

The SHARP checkpoint `sharp_2572gikvuh.pt` is intentionally not included. WanGP's downloader fetches it from `https://huggingface.co/apple/Sharp` into `<first checkpoints folder>/sharp/`, or reuses it from any configured checkpoints folder that already holds `sharp/sharp_2572gikvuh.pt`. Its separate Apple Machine Learning Research Model License is included for reference.

## Video tool

| Component | Upstream | Version / revision | License / attribution |
|---|---|---|---|
| Depth Pro 2 inference code (`video/depth_pro_2/`: model.py, streaming.py, network/ unchanged; utils.py reduced to `default_device`) | https://github.com/apple-aiml-research/ml-depth-pro-2 | commit `aa389cbb0b74341664ed663a0966c859905cd6c0` (2026-11-19) | Apple software license (`LICENSES/DEPTHPRO2-SOFTWARE-LICENSE.txt`), acknowledgements (`LICENSES/DEPTHPRO2-ACKNOWLEDGEMENTS.txt`) |
| Depth Pro 2 weights | https://ml-site.cdn-apple.com/models/depth-pro-2/ (`depthpro2-{h,l,b,s}-*.pt`, `depthpro2-fov-ew55zg4kq7.pt`) | downloaded, not included | Apple Machine Learning Research Model license, research purposes only (`LICENSES/DEPTHPRO2-MODEL-LICENSE.txt`) |
| Spark splat renderer and three.js (video player) | WanGP's vendored copy (`shared/gradio/vendor/spark/`), served from there | WanGP's version | MIT (World Labs; three.js authors) |
| `.spz` format (writer in `video/spz.py`) | format of https://github.com/nianticlabs/spz (version 2) | written for this port | the writer is part of the plugin (GPL-3.0) |

## Stereo exports and anaglyphs

| Component | Upstream | Version / revision | License / attribution |
|---|---|---|---|
| Stereo rig, splat rendering of the eye views, exports (`stereo/render.py`, `stereo/export.py`), viewer compositor (`web/js/stereo-compositor.js`) | written for this plugin; the rig (parallel off-axis eyes, baseline and zero-parallax distance) follows the approach of https://github.com/jerg-git/ComfyUI-SHARP-VR-Video, no code copied | — | GPL-3.0 (plugin license) |
| Dubois least-squares anaglyph matrices (`stereo/anaglyph.py`, compositor shader) | E. Dubois, "Conversion of a Stereo Pair to Anaglyph with the Least-Squares Projection Method", March 2009, https://www.site.uottawa.ca/~edubois/anaglyph/ | red / cyan matrices of that note | published coefficients, cited |
| Pure PyTorch splat rasteriser | WanGP's `shared.mesh3d.render.splat_preview` (called, not copied) | WanGP's version | WanGP Community License |
| gsplat CUDA rasteriser (optional, used when installed) | https://github.com/nerfstudio-project/gsplat (called, not vendored) | any 1.x | Apache-2.0 |
