# Stereo 3D Studio for WanGP

A [WanGP](https://github.com/deepbeepmeep/Wan2GP) app plugin that turns **pictures and videos into real 3D** for **red / cyan anaglyph glasses** (red filter on the left eye), or into side-by-side stereo for VR headsets, 3D TVs and free viewing.

Each picture (or video frame) becomes a **3D Gaussian Splat** with Apple [SHARP](https://github.com/apple/ml-sharp); a left and a right camera then render it, which gives true parallax with the hidden areas filled in, not a simple pixel shift. The result is previewed live in a stereo viewer (with camera moves) and saved in WanGP's outputs folders.

| Tool | Input | Output | Models |
|---|---|---|---|
| **Picture** | one image | anaglyph / side-by-side PNG | Apple SHARP (port of [ComfyUI-SHARP-Gaussian-Stereo](https://github.com/Well-Made/ComfyUI-SHARP-Gaussian-Stereo)) |
| **Video** | a clip (up to 20 s) | anaglyph / side-by-side MP4, with the source's sound | SHARP on every frame; focal length estimated by Apple [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) or given by hand |

## How the 3D is made

- **Stereo rig** (the same in the exports and the viewers): two **parallel** cameras, plus a **screen plane** (zero parallax) set by shifting each view horizontally (an off-axis frustum). There is no toe-in, which would add vertical disparity; through anaglyph glasses that is very visible and tiring.
- **3D strength** is a **depth budget**: the parallax between the nearest and the farthest part of the scene, in % of the picture width (2-4 % is comfortable on a monitor). The distance between the eyes follows from it and from the scene's depth range, which is measured on the splat. Videos use one depth range for the whole clip, so the 3D does not "breathe".
- **Screen plane**: 0 % puts the nearest object on the screen and everything behind it (most comfortable); higher values make the scene come out of the screen.
- The shifted views uncover a thin band at the edges, so the pictures are zoomed in by a few % to hide it.
- **Anaglyph colours**:
  - **Dubois** (default): least-squares projection, computed in linear RGB with Dubois' red / cyan matrices. It gives the best colours with the least ghosting.
  - **Half colour** and **Optimized**: less retinal rivalry on saturated reds.
  - **Full colour**.
  - **Grey**: no colour, the least ghosting.
- **Videos**: every frame keeps **SHARP's own relief**. The only optional correction is the overall **scale** of each frame (the whole scene is scaled about the camera, so the picture and its proportions are unchanged), against the 3D "breathing":
  - *Off* (default): SHARP as it is.
  - *SHARP Smoothed*: SHARP's frame-to-frame scale changes are smoothed over about 0.25 s; slow, real changes stay.

  Depth Pro 2 never changes the depth: it is only used to estimate the focal length, and is never loaded with a manual focal length.
- **Rendering**: WanGP's pure PyTorch splat renderer, with no extra package. When [gsplat](https://github.com/nerfstudio-project/gsplat) is installed in WanGP's environment, its CUDA rasteriser is used instead (much faster for videos). Colours are blended in linear RGB, as SHARP's own renderer does.

## Using it

Two steps: **build the 3D scene** (a splat, kept in the plugin's folder, previewed in the viewer), then **save the final picture / video** (anaglyph or side by side) in WanGP's outputs.

1. **Picture** tab: add an image (or take the one selected in the WanGP gallery), then click **Build the 3D Scene**. **Video** tab: add a clip, choose the start and the duration, then click **Build the 3D Video Scene**.
2. The result opens in the **viewer** on the right. Put on your glasses and tune it:
   - **Display**: anaglyph, side by side parallel / cross-eyed, or mono.
   - **3D strength** and **Screen plane**.
   - **Colours** (anaglyph method) and **Cyan on the left** (for glasses with the cyan filter on the left eye).

   Orbit, pan and zoom with the mouse. **Screenshot** saves what is on screen, at the viewer's size. **Eject** unloads the scene and leaves the viewer empty (it is not reloaded on its own, and the panel's Save buttons refuse to export it); **Show the Last ... Scene in the Viewer** brings it back.
3. **Final Picture / Video**: click **Save Final Picture / Save Final Video** in the viewer: it saves in the viewer's **Display** mode (anaglyph, side by side, cross-eyed, or *Mono*: a normal 2D picture / video from that camera). The panel's **Save the Final Picture / Video** buttons (and the automatic save) use the formats ticked in *Final Formats* instead: anaglyph, side by side full width, half width for 3D TVs, cross-eyed, mono, several at once if you like. The size and the video quality are set in the panel. The scene shown in the viewer is rendered again at full quality, every frame for a video, with the viewer's 3D settings and, with *From the Viewer's Camera* ticked (the default), its camera. SHARP does not run again. With *Also Save the Final Picture / Video Right After Building the 3D Scene* ticked (the default), this is also done automatically after step 1, from the original camera.

Files:
- Final pictures / videos go to WanGP's outputs folders: pictures to the *image* outputs folder, videos to the main one. They are named `stereo3d_<date>_<name>_anaglyph.png / _sbs / _hsbs / _crosseyed / _2d`.
- The 3D scenes (splats, intermediate files) stay in `<3D outputs>/stereo3d_studio/`:
  - pictures: `sharp_<date>_<name>.ply`, plus a `.json` sidecar with the camera and the depth range;
  - videos: `video_<date>_<name>/` (`manifest.json` and `frames/*.spz`).

**Anaglyph video quality**: *Compatible* (H.264 4:2:0) plays everywhere, but halves the colour resolution, which adds a little colour fringing through the glasses. *4:4:4* keeps every colour pixel; play it with VLC or mpv.

**Deepy / agents**: toolbox `wan2gp_stereo3d_studio` with two actions:
- `image_to_3d`: one image → 3D picture;
- `video_to_3d`: one clip → 3D video with sound.

Both take optional `formats`, `strength`, `screen` and `method`; by default they use the viewer's settings.

## Installation

1. Remove the former **Splat Studio** plugin if you installed it (Apps & PlugIn Manager, or delete `plugins/wan2gp-splat-studio/`). Its PLY splats can be opened here (*Splats → Open an Existing Splat*), and the SHARP and Depth Pro 2 checkpoints are reused.
2. Copy this folder as `plugins/wan2gp-stereo3d-studio/` in your WanGP install, and enable it in **Apps & PlugIn Manager** (Alt+P) under **Available Locally**.
3. Restart WanGP. A **Stereo 3D Studio** app appears in the app bar (also in full screen at `http://<wangp>/stereo3d-studio`).

No extra Python package is needed. Depth Pro 2 needs `timm` 1.0.27 or newer; the plugin says so if WanGP's is older. Optional, for faster video exports: `pip install gsplat` in WanGP's environment.

## Requirements

- A CUDA GPU (NVIDIA, or AMD with ROCm). About 8 GB of VRAM for SHARP in FP16; Depth Pro 2, when used, runs before SHARP and is released afterwards. Everything also runs on the CPU, slowly.
- Disk: 2.7 GB (SHARP) + 3.6 GB (Depth Pro 2 H+, videos with an estimated focal length only).
- A WebGL2 browser for the viewers.

## Tips

- Sharp, photo-like pictures with clear depth work best. SHARP rebuilds the scene for small viewpoint changes, which is what a stereo pair needs.
- Keep the 3D strength moderate (2-4 %). Ghosting through anaglyph glasses grows with the parallax.
- Very saturated red or cyan objects shimmer through anaglyph glasses (retinal rivalry). Try *Half colour* or *Optimized* for such pictures.
- Videos: areas hidden behind moving subjects are guessed frame by frame, and can shimmer at their outlines with a strong 3D.

## Licenses

**The model weights this plugin downloads are for non-commercial / research use only.**

- Plugin code: **GPL-3.0**, inherited from ComfyUI-SHARP-Gaussian-Stereo (see `LICENSE`).
- SHARP architecture files in `sharp/`: Apple Software License. SHARP weights: [Apple Machine Learning Research Model License](LICENSES/APPLE-MODEL-LICENSE.txt), research use only.
- Depth Pro 2: inference code vendored in `video/depth_pro_2/` under Apple's software license; the weights are for research purposes only.
- The viewers use gsplat.js (MIT), plus WanGP's own copy of Spark and three.js (MIT).

Full provenance and the list of changes: `UPSTREAM_SOURCES.md` and `LICENSES/THIRD_PARTY_NOTICES.md`.
