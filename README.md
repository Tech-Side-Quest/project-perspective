<div align="center">

<img src="docs/assets/banner.svg" alt="PERSPECTIVE. Tech Side Quest EP.004. Can we change the camera after taking a single photograph? V1 Original, V2 Refined, V3 Max Quality, V4 Studio." width="100%">

# PROJECT PERSPECTIVE

**Tech Side Quest · Experiment 004**

**Can we change the camera after taking a single photograph?**<br>
A local playground for single-photo 3D reconstruction and novel-view synthesis: depth estimation, mesh reconstruction, diffusion inpainting and 3D Gaussian Splatting, all on your own Mac.

[Quick start](#quick-start) · [How it works](#how-it-works) · [Four versions](#four-versions-one-question) · [Models](#models) · [Sizes and benchmarks](#model-sizes-and-benchmarks) · [Limitations](#limitations) · [Docs](docs/)

</div>

> [!NOTE]
> This is an independent community project. It is **not** affiliated with or endorsed by Apple, Stability AI, Runway, the Depth Anything authors, the LaMa authors or any other model provider. Model weights are **not** included: the setup scripts download them from their official sources, and each keeps its own licence.

> [!IMPORTANT]
> **Every new view is an estimate.** One photo does not contain the hidden side of anything. PERSPECTIVE predicts depth, moves a virtual camera, and fills what the photo never saw with plausible pixels. It does not recover the truth, and it marks the invented regions on screen and in exports.
>
> **V4 uses Apple's SHARP checkpoint, which is licensed for non-commercial research use only.** `./scripts/setup_v4.sh` shows the licence and asks you to accept it before downloading. V4 is optional; V1–V3 do not need it.

## Overview

You give PERSPECTIVE one photograph. It estimates how far away each pixel is, rebuilds the scene as 3D geometry, and lets you move the camera: a little left, a little higher, a small orbit. Every pixel the original camera could see is reprojected. Every pixel it could not see is flagged and then filled.

The project grew in four versions. Each one is still in the app, so you can switch between them on the same photo and camera and compare the results:

| Version | Representation | How hidden regions are filled | Extra setup |
|---|---|---|---|
| **V1 · Original** | Depth Anything V2 → textured triangle mesh | LaMa inpainting (ONNX, CPU) | none |
| **V2 · Refined** (default) | Same mesh, edge-aware depth upsampling and distortion-aware masks | LaMa, with crop chaining | none |
| **V3 · Max Quality** | V2 geometry | Mask-constrained Stable Diffusion inpainting (SD 1.5 / SDXL), presets, mask editor | `./scripts/setup_v3.sh`, about 9.1 GB of weights |
| **V4 · Studio** | Apple SHARP → 1.18 million 3D Gaussians | None needed for small moves; the scene is a 3D representation | `./scripts/setup_v4.sh`, 2.8 GB checkpoint, research-only licence |

| Layer | What it is | Licence | In this repo? |
|---|---|---|---|
| **App** | FastAPI backend, geometry, workers, Vite + TypeScript + Three.js dashboard | MIT (this project) | ✅ |
| **Depth Anything V2 Small** (ONNX) | Relative depth from one image | Apache-2.0 | ❌ downloaded by `setup.sh` |
| **LaMa** (ONNX int8) | Inpainting | Apache-2.0 | ❌ downloaded by `setup.sh` |
| **Stable Diffusion inpainting** (SD 1.5, SDXL 0.1) | V3 generative fill | CreativeML Open RAIL-M / CreativeML Open RAIL++-M | ❌ optional, `setup_v3.sh` |
| **Apple SHARP** | V4 single-photo Gaussian prediction | Code: Apple sample-code licence. Weights: Apple ML Research Model License (research, non-commercial) | ❌ optional, `setup_v4.sh` |
| **Spark** + **three.js** | Browser Gaussian and mesh rendering | MIT | npm, at build time |

Full licence details are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Screenshots

All screenshots were captured from a fresh clone, using the public-domain sample gallery that ships with the repository.

| V2 on the dashboard | V1 · V2 · V3 on the same camera |
|---|---|
| ![The PERSPECTIVE dashboard showing a desk photo rendered from a moved camera with V2 and LaMa fill](docs/assets/dashboard-v2.png) | ![A contact sheet comparing V1, V2 and V3 outputs for the same camera](docs/assets/compare-v1-v2-v3.png) |
| **V3 mask editor** | **V4 Studio (Apple SHARP, 1,179,648 Gaussians)** |
| ![The V3 mask editor with repair, erase, protect and region tools](docs/assets/mask-editor.png) | ![V4 Studio rendering a living-room photo from an extrapolated camera](docs/assets/v4-studio.png) |

## Quick start

Requirements: macOS on Apple Silicon, Python 3.13, Node.js 20 or newer, and git. These are the exact commands that were run from a fresh clone on the test machine ([details](docs/INSTALLATION.md)).

```sh
# 1. Clone
git clone https://github.com/Tech-Side-Quest/project-perspective.git
# 2. Enter the folder
cd project-perspective
# 3. One-time setup (V1/V2): .venv, pinned Python deps, 161 MB of verified models, frontend build
./scripts/setup.sh
# 4. Start the local server (127.0.0.1 only)
./scripts/start.sh
# 5. Open the dashboard, pick a sample photo, and move the camera
open http://127.0.0.1:8770
# 6. Optional, V3: Stable Diffusion inpainting (about 9.1 GB; you are shown each model licence first)
./scripts/setup_v3.sh
# 7. Optional, V4: Apple SHARP (2.8 GB; research-only licence, you are asked to accept it)
./scripts/setup_v4.sh
# 8. Run the tests (unit + integration + frontend)
./scripts/run_tests.sh
# 9. Stop the server and clear its temporary session files
./scripts/stop.sh
```

What setup does:

1. **Finds Python 3.13**, or uses `PYTHON=/path/to/python3.13`, and creates the isolated environments `.venv` (app), `.venv-v3` and `.venv-v4`. Nothing is installed globally, and nothing needs `sudo`.
2. **Downloads every model from its official source** at a pinned revision: Hugging Face for Depth Anything V2, LaMa and Stable Diffusion, and Apple's CDN for SHARP. Each file is checked against a pinned size and SHA-256 before it is used. Downloads show progress, resume after an interruption, and never ask for an account or a token.
3. **Builds the frontend** with `npm ci` and Vite, and generates the synthetic test scenes.

Once setup has finished, the app works offline. Options: `PERSPECTIVE_PORT=8771 ./scripts/start.sh` uses another port. If 8770 is busy, `start.sh` picks the next free port from 8771 to 8779 and never stops another program.

To remove the optional parts: `rm -rf .venv-v3 models/v3 runtime/v3` or `rm -rf .venv-v4 models/v4 runtime/v4`. V1/V2 keep working.

## How to use it

1. **Pick a photo.** Choose one from the **Sample gallery** (`G`), or upload your own (`U`) or drop it on the window. Uploads stay on your computer, in `runtime/` (git-ignored), and they are deleted on **Clear**, on `stop.sh`, and when the server starts.
2. **Move the camera.** Use the presets (`P`), the arrow keys, `W`/`S` to push in or pull back, `Q`/`D` to orbit, or the sliders. The HUD shows the **parallax** of the move as a percentage of the frame width, labelled conservative (≤ 3 %), moderate (3–6 %) or experimental (≥ 6 %).
3. **See what is missing.** Press `M` to show the regions the original camera never saw. Use tabs `1`–`7` to step through Original → Perspective → Depth → Geometry → Mask → Reconstructed → Compare.
4. **Fill the gaps.** Press `A` for LaMa (V1/V2). With V3 installed, open **Generative Lab**, choose **QUICK**, **HIGH** or **MAXIMUM**, and press **Run**. A running V3 job can be cancelled.
5. **Edit the mask (V3).** **MASK EDITOR** lets you paint REPAIR, ERASE and PROTECT strokes and a REGION box, with undo and zoom. Pixels outside the final mask are never changed.
6. **Compare versions.** Switch with `⇧1`/`⇧2`/`⇧3`, or open **Compare** for a contact sheet or a split view of V1, V2 and V3 on the same camera.
7. **Export** (`E`): the raw geometry view, the repaired or AI view, the depth map, the masks or a side-by-side comparison, as PNG or JPEG at up to 2048 px. Exports contain no metadata.
8. **Try V4.** Open the **V4 Studio** card, or go to `http://127.0.0.1:8770/studio`, choose one photo and press **Build**. On the test Mac a build takes about one minute. You can then orbit, pan and dolly freely, and export the browser view, the camera as JSON, or a full-resolution reference render.

Press `?` in the dashboard for every keyboard shortcut.

## How it works

```mermaid
flowchart LR
    subgraph Browser["Browser · Vite + TypeScript"]
        UI["Dashboard (/)<br/>V1 · V2 · V3"]
        ST["Studio (/studio)<br/>V4"]
        GL["Three.js mesh preview"]
        SP["Spark Gaussian viewer"]
        UI --> GL
        ST --> SP
    end
    subgraph App[".venv · FastAPI on 127.0.0.1:8770"]
        API["/api routes"]
        DEP["Depth Anything V2 Small<br/>ONNX Runtime"]
        GEO["Depth → mesh → reference render<br/>→ visibility masks"]
        LAMA["LaMa int8<br/>ONNX Runtime"]
        API --> DEP --> GEO --> LAMA
    end
    subgraph W3[".venv-v3 worker · PyTorch MPS"]
        SD["SD 1.5 / SDXL inpainting<br/>mask-constrained"]
    end
    subgraph W4[".venv-v4 worker · PyTorch MPS"]
        SH["Apple SHARP → scene.ply"]
        RR["Reference Gaussian renderer"]
    end
    UI -- "HTTP / JSON" --> API
    ST -- "HTTP / JSON" --> API
    API -- "JSON lines over stdin/stdout" --> SD
    API -- "JSON lines over stdin/stdout" --> SH
    SH --> RR
```

- **The app never imports PyTorch.** V1/V2 run on ONNX Runtime in the main process. V3 and V4 each run in their own isolated environment, in a worker process that starts on the first job, runs one job at a time, and exits when idle. Uninstalling V3 or V4 cannot break V1/V2.
- **The browser preview and the numbers come from different renderers.** WebGL (mesh) and Spark (Gaussians) give a real-time preview. Every measurement and every full-resolution export comes from the Python reference renderer that uses the same camera maths.
- **Preservation is enforced, not assumed.** In V3, every pixel outside the authorised mask is byte-identical to the V2 render. The engine asserts it, the worker re-checks it after writing the PNG, and the tests check it.

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) covers the request flow, the API, the masks, the worker protocol and the security model.

## Four versions, one question

| | What changed | What we measured | Why the next version |
|---|---|---|---|
| **V1** | Depth Anything V2 Small predicts relative depth. A textured mesh is cut at depth jumps and rendered from the new camera. LaMa fills the holes. | It works for small moves. Silhouettes tore into comb-like streaks, and a "subtle" orbit preset produced 13.8 % parallax on a test photo. | The streaks had to be explained. |
| **V2** | Edge-aware "step" depth upsampling (bicubic upsampling rang across depth edges), relative-stretch masks, a background-only seam band, LaMa crop chaining (fixes a V1 seam bug), and camera presets calibrated per photo to 2–3 % parallax. | The streaks are gone and edges are cleaner. **Whole-frame accuracy did not improve:** 19.63 dB vs V1's 19.67 dB on 12 real Middlebury held-out views. | LaMa's fill became the weakest link. Could a bigger generative model do better? |
| **V3** | Stable Diffusion inpainting restricted to an authorised mask. It starts from the LaMa fill ("prefill", strength 0.6). QUICK / HIGH / MAXIMUM presets, STRICT / ADAPTIVE masks, cancellation, and a mask editor. | **V3 never beat LaMa on held-out pixels:** 16.17 dB (LaMa) vs 15.89 dB (best V3, MAXIMUM + STRICT) on three real Middlebury views. | The holes were never the real problem. A 2D fill cannot fix wrong 3D geometry. |
| **V4** | A different representation: Apple SHARP predicts a full 3D Gaussian scene from the photo in one forward pass, so there is no mesh to tear and no mask to fill for small moves. | Mixed. Average PSNR 19.35 dB vs V2's 19.63 dB on the same 12 scenes, but V4 wins on 5 of them by up to +2.3 dB and loses Teddy by 5.2 dB. Its predicted scale was off by −10 % to +118 %. | The current end of the experiment. |

**Why didn't V3 beat the geometric approach?** Three reasons, all measured:
1. **PSNR rewards the average, and diffusion invents specific detail.** When it is not the right detail, it scores worse than LaMa's smooth guess. From pure noise, SDXL invented objects in the holes and scored 11.80 dB; starting from the LaMa fill raised that to 15.14 dB, and dilating only the model's mask raised it to 15.80 dB.
2. **Regenerating nearby real pixels made them worse.** On the band around each hole, the V2 render scored 20.78 dB and its regenerated replacement 18.37–19.00 dB. That is why every preset uses the STRICT mask.
3. **The visible defects were geometry, not fill.** In one diagnosed case, the broken pixels were valid reprojections, so STRICT protected them and no number of diffusion steps could touch them. The mask editor exists so a person can authorise such pixels.

V3 stays in the app as an experimental mode for content LaMa cannot plausibly invent. It is offered as an alternative, not as a more accurate reconstruction.

**Why did V4 change representation?** V1–V3 all share one weakness: a single relative depth map, turned into a surface, with everything behind that surface missing. A 3D Gaussian scene predicted by a network trained for view synthesis has volume, soft edges and some content behind the visible surface. It does not tear the way a depth-mesh warp does. When it fails, whole objects land in slightly wrong places, which pixel metrics punish hard.

Full numbers: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Models

| Role | Model | Source @ pinned revision | Files on disk | Licence |
|---|---|---|---|---|
| Relative depth (V1–V3) | Depth Anything V2 **Small**, ONNX fp32 | [`onnx-community/depth-anything-v2-small`](https://huggingface.co/onnx-community/depth-anything-v2-small) @ `4472b73620` | 99.1 MB | Apache-2.0 |
| Inpainting (V1–V3) | LaMa (big-lama), ONNX int8, 512×512 | [`g-ronimo/lama`](https://huggingface.co/g-ronimo/lama) @ `7be723c928` | 62.1 MB | Apache-2.0 |
| V3 QUICK | Stable Diffusion 1.5 Inpainting, fp16 | [`stable-diffusion-v1-5/stable-diffusion-inpainting`](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting) @ `8a4288a760` | 2.13 GB | CreativeML Open RAIL-M |
| V3 HIGH / MAXIMUM | SDXL Inpainting 0.1, fp16 | [`diffusers/stable-diffusion-xl-1.0-inpainting-0.1`](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) @ `115134f363` | 6.94 GB | CreativeML Open RAIL++-M |
| V4 | Apple SHARP (`sharp_2572gikvuh.pt`) | [Apple CDN](https://github.com/apple-aiml-research/ml-sharp), code @ `aed6527499` | 2.81 GB | **Apple ML Research Model License: research use only, non-commercial** |

- **Depth Anything V2 predicts relative depth**: which surfaces are nearer, with an unknown scale and offset. There are no metres in V1–V3. Only the **Small** model is used, because Base, Large and Giant are CC-BY-NC-4.0.
- **LaMa fills masked pixels with plausible texture.** It cannot know what was really behind an object.
- **Stable Diffusion inpainting** generates new content inside the mask, guided by a prompt about the surrounding scene. The default negative prompt asks it not to invent people or text; that is a request to the model, not a guarantee.
- **SHARP** predicts a metric-scale 3D Gaussian scene from one image. Its scale is a prediction, so the studio labels the coordinate system "metric estimate".

Every pinned file, size and SHA-256 is in [`models/manifest.json`](models/manifest.json), [`models/v3.lock.json`](models/v3.lock.json) and [`scripts/download_v4_model.py`](scripts/download_v4_model.py). [docs/MODELS.md](docs/MODELS.md) explains the selection, the candidates that were rejected, and how to switch models.

## Hardware

| | Status | Notes |
|---|---|---|
| **MacBook Air, Apple M4, 16 GB, macOS 27.2.1** | **Tested** | Everything in this README was developed and measured here. V4 pushes 16 GB to memory pressure CRITICAL. |
| Other Apple Silicon Macs, 16 GB or more | Expected, **untested** | V1/V2 should run on any Apple Silicon Mac. V3 and V4 need MPS and plenty of unified memory. |
| Apple Silicon with 8 GB | Expected to struggle, **untested** | V1/V2 may work. V3 HIGH/MAXIMUM and V4 peak at 9–12 GB on their own. |
| Intel Macs, Linux, Windows | **Unsupported** | The scripts and the memory probes are macOS-specific, and V3/V4 assume Apple's MPS backend. V1/V2 might be portable, but nobody has tried. |

Software tested: Python 3.13.4, Node.js 24.1, npm 11.3, and Google Chrome 159 for the browser tests. Safari and Firefox are untested.

## Model sizes and benchmarks

**Weights on disk are not the same as memory at run time.** A 2.8 GB checkpoint can need 12 GB while it runs.

| Part | Weights on disk | Environment on disk | Peak memory at run time (measured) |
|---|---|---|---|
| V1/V2 (required) | 161.1 MB | `.venv` 531 MB, `node_modules` 126 MB | Server about 0.9 GB after the models load, about 2.1 GB after the benchmark run |
| V3 QUICK (SD 1.5) | 2.13 GB | `.venv-v3` about 1.1 GB, shared by both V3 models | Worker footprint 6.05 GiB in a fresh worker |
| V3 HIGH / MAXIMUM (SDXL) | 6.94 GB | (shared) | Worker footprint 9.4–11.0 GiB; memory pressure reached CRITICAL on the first job after a worker start |
| V4 (SHARP) | 2.81 GB | `.venv-v4` about 1.1 GB | About 12.2–12.3 GB, pressure CRITICAL, swap grew 3.6–6 GB |

Timings on the test Mac (AC power, other apps running):

| Step | Time |
|---|---|
| Depth (Depth Anything V2 Small, ONNX fp32, CPU) | 450 ms median (V2, 6 gallery photos) |
| Mesh build | 33 ms median |
| Reference render, 1024 px | 374 ms median |
| LaMa fill of one view | 1.8 s median (1–4 crops of 512 px) |
| V3 QUICK / HIGH / MAXIMUM | about 45 s / 2.5 min / 9 min per view |
| V4 build: load + predict | 54 s wall (9.2 s load + 40.2 s predict) in the latest run; 7.6–8 s + 17–34 s in earlier runs |
| V4 browser view | 61 fps with 1,179,648 Gaussians |

> [!NOTE]
> The pipeline timings are **performance measurements, not accuracy benchmarks**. The accuracy numbers above come from Middlebury 2014, real stereo pairs with a known second view, and they cover 12 scenes (3 for V3). Synthetic scenes test the geometry code against exact answers, not real-world quality. Treat every figure as one machine on one day.

Details, protocols and raw files: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [`benchmarks/`](benchmarks/).

## Limitations

- **Hidden content is invented, not recovered.** Faces, text, logos and objects that were hidden will not reappear correctly.
- **Small moves only.** Keep parallax at or below about 3 % for clean results. There are no turnarounds: the back of an object is not in the photo.
- **Relative depth in V1–V3**, with an assumed field of view (60° diagonal) unless the photo carries a 35 mm-equivalent focal length in EXIF. V4's scale is predicted, not measured.
- **Known failure cases:** thin structures (bicycle spokes), reflections and wet ground, fine hair against a background, and flat graphics in front of a textured wall. The gallery includes a "failure lab" for each.
- **V3 is not more accurate than LaMa** on the held-out views we measured, and it is slow.
- **V4 is heavy.** It reaches memory pressure CRITICAL on 16 GB, its scale error ranged from −10 % to +118 % on Middlebury, and the browser view is a preview. Measurements use the reference renderer.
- **One machine.** Everything was tested on one M4 MacBook Air.

[docs/LIMITATIONS.md](docs/LIMITATIONS.md) has the full list, with measurements.

## Privacy and security

- **Everything runs locally.** The server binds to `127.0.0.1`, rejects other `Host` headers (DNS-rebinding protection) and serves a strict Content-Security-Policy. Nothing calls the network after setup: no telemetry, no analytics, no cloud APIs.
- **Only photos you choose are read.** Nothing scans your photo library. Uploads, scenes and exports live in `runtime/`, which is git-ignored, and session files are deleted on Clear, on `stop.sh`, and at start-up.
- **Exports carry no metadata.**
- **No secrets are needed.** There are no API keys and no Hugging Face token, so there is no `.env` file to configure.

See [SECURITY.md](SECURITY.md) to report a vulnerability.

## Tests

```sh
./scripts/run_tests.sh             # unit + integration (pytest) and frontend (vitest)
./scripts/run_tests.sh e2e         # browser test in headless Chrome; needs ./scripts/start.sh
./scripts/run_tests.sh v3          # V3 engine contract + real-model tests; needs setup_v3.sh
./scripts/run_tests.sh v4          # V4 geometry and renderer tests; needs setup_v4.sh
./.venv/bin/python scripts/healthcheck.py --full     # end-to-end smoke test against a running server
```

The browser workflows that produced the screenshots are scripted too: `scripts/e2e_v3_workflow.py`, `scripts/e2e_mask_editor.py` and `scripts/e2e_v4_studio.py`. Their outputs go to `artifacts/` (git-ignored).

## Project structure

```
project-perspective/
├── backend/
│   ├── api/            FastAPI routes: V1/V2 (routes.py), V3 (v3_routes.py), V4 (v4_routes.py)
│   ├── geometry/       camera, depth conversion and refinement, mesh, visibility, masks, parallax, reliability
│   ├── models/         depth (ONNX / Core ML) and LaMa adapters
│   ├── processing/     image I/O, compositing, metrics, depth visualisation
│   ├── services/       pipeline, model registry, exporter
│   ├── v3/             V3 job manager (app side) and diffusion worker (.venv-v3)
│   └── v4/             V4 job manager, photo check, SHARP worker and reference renderer (.venv-v4)
├── frontend/           index.html (dashboard), studio.html (V4), src/ (TypeScript), tests/ (vitest)
├── scripts/            setup, start/stop, model downloads (pinned + SHA-256), tests, benchmarks, e2e
├── tests/              unit, integration, v3, v4, e2e, fixtures
├── gallery/            public-domain sample photos and their attribution
├── models/             manifest.json + v3.lock.json (weights are downloaded here, never committed)
├── benchmarks/         raw benchmark results from the test machine
├── assets/fonts/       Poppins and IBM Plex Mono (SIL OFL 1.1) for exported sheets
└── docs/               installation, architecture, models, benchmarks, limitations, troubleshooting
```

## Credits

- **[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2)**, Lihe Yang et al., 2024 (Apache-2.0 for the Small model). ONNX export by [onnx-community](https://huggingface.co/onnx-community/depth-anything-v2-small).
- **[LaMa](https://github.com/advimman/lama)**, Suvorov et al., WACV 2022 (Apache-2.0). ONNX export by [g-ronimo](https://huggingface.co/g-ronimo/lama).
- **Stable Diffusion inpainting**: [SD 1.5 Inpainting](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting) (originally by Runway) and [SDXL Inpainting 0.1](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1) (Hugging Face Diffusers team), run with [Diffusers](https://github.com/huggingface/diffusers).
- **[SHARP](https://github.com/apple-aiml-research/ml-sharp)** by Apple: *Sharp Monocular View Synthesis in Less Than a Second*.
- **[gsplat](https://github.com/nerfstudio-project/gsplat)** (Apache-2.0). Its projection and SH maths are the reference the V4 renderer is tested against.
- **[Spark](https://github.com/sparkjsdev/spark)** (MIT) and **[three.js](https://github.com/mrdoob/three.js)** (MIT) for the browser views.
- **[Middlebury Stereo 2014](https://vision.middlebury.edu/stereo/data/scenes2014/)**, Scharstein et al., GCPR 2014, for the held-out evaluation. The data is not redistributed here.
- Fonts: [Poppins](https://github.com/itfoundry/Poppins) and [IBM Plex Mono](https://github.com/IBM/plex), SIL OFL 1.1.
- Sample photos: public-domain and CC0 images from Wikimedia Commons. Photographers and links are in [gallery/ATTRIBUTION.md](gallery/ATTRIBUTION.md).

## License

The original code in this repository is released under the [MIT License](LICENSE). That licence does **not** extend to any model weights, the fonts or the sample photos. Each keeps its own licence, as listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No weights are redistributed here.

**SHARP's weights are licensed for non-commercial research use only.** If you install V4, that licence governs how you may use the checkpoint and what you make with it. V1–V3 do not depend on it.

## Tech Side Quest

**Curiosity. Code. Chaos.**

| | Experiment | Repository |
|---|---|---|
| 001 | MIRAGE PLAYGROUND: real-time vision AI dashboard | [Tech-Side-Quest/mirage-playground](https://github.com/Tech-Side-Quest/mirage-playground) |
| 002 | MIRAGE TRAFFIC MONITOR: vehicle counting with a 22 MB vision model | [Tech-Side-Quest/mirage-traffic-monitor](https://github.com/Tech-Side-Quest/mirage-traffic-monitor) |
| 003 | PROJECT ECHO: a local desk agent that watches, remembers and alerts | [Tech-Side-Quest/project-echo](https://github.com/Tech-Side-Quest/project-echo) |
| **004** | **PROJECT PERSPECTIVE: this repository** | [Tech-Side-Quest/project-perspective](https://github.com/Tech-Side-Quest/project-perspective) |

Watch the experiment. Explore the code. Build something cooler.
