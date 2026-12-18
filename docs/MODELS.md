# Models

PERSPECTIVE uses five models. All of them run locally, all are downloaded from their official sources at pinned revisions, and every file is checked against a pinned size and SHA-256 before it is used. None is stored in this repository.

| Role | Model | Precision / runtime | Weights on disk | Licence | Pins |
|---|---|---|---|---|---|
| Relative depth (V1–V3) | Depth Anything V2 **Small** | fp32, ONNX Runtime (CPU) | 99.1 MB | Apache-2.0 | [`models/manifest.json`](../models/manifest.json) |
| Inpainting (V1–V3) | LaMa (big-lama), 512×512 | int8 weights, fp32 compute, ONNX Runtime (CPU) | 62.1 MB | Apache-2.0 | [`models/manifest.json`](../models/manifest.json) |
| V3 QUICK | Stable Diffusion 1.5 Inpainting | fp16, PyTorch MPS | 2.13 GB | CreativeML Open RAIL-M | [`models/v3.lock.json`](../models/v3.lock.json) |
| V3 HIGH / MAXIMUM | SDXL Inpainting 0.1 | fp16, PyTorch MPS | 6.94 GB | CreativeML Open RAIL++-M | [`models/v3.lock.json`](../models/v3.lock.json) |
| V4 | Apple SHARP (`sharp_2572gikvuh.pt`) | fp32, PyTorch MPS | 2.81 GB | Apple ML Research Model License (research, non-commercial) | [`scripts/download_v4_model.py`](../scripts/download_v4_model.py) |

## Depth Anything V2 Small

**What it does.** It predicts **relative, affine-invariant inverse depth** from one image: which surfaces are nearer, with an unknown scale and offset. PERSPECTIVE normalises the prediction and maps it to a depth range you choose. There are no metres anywhere in V1–V3; "depth strength" is an assumption you control.

**Why this one:**
- **Small only.** The Small model is Apache-2.0. Base, Large and Giant are CC-BY-NC-4.0 (non-commercial), so they are not used.
- **ONNX rather than Core ML.** Apple's Core ML conversions run in about 23 ms instead of 400–500 ms. But they take a fixed 518×392 input, so every photo that is not 4:3 is letterboxed, and their depth edges came out about 24 % softer, as measured. Depth runs once per photo, so quality won. ONNX Runtime runs here on the CPU execution provider; we make no GPU or Neural Engine claim.
- **Not higher resolution.** Running the network at 770 px was about 3 % better at boundaries but took 4× longer; 1036 px was worse overall. The V2 step upsampler fixes how the depth is *enlarged*, not what the network predicted.

## LaMa

**What it does.** It fills masked pixels with plausible texture learned from training data, using Fourier convolutions with a large receptive field. **It cannot know what was behind an object.** The result is a guess, and it is outlined in the UI and in exports.

**Why the int8 export.** It looked the same as fp32 on every comparison sheet (mean in-mask difference 2.5/255), showed no colour artefacts, and was 1.8× faster and 3.4× smaller. LaMa runs on fixed 512×512 crops; PERSPECTIVE plans 1–5 crops per view to cover the holes.

## Stable Diffusion inpainting (V3, optional)

**What it does.** It generates new content inside the authorised mask, conditioned on the surrounding pixels and a prompt that describes the surrounding scene.
- The default negative prompt is `text, watermark, logo, frame, border, people, person, face, blurry, cartoon, painting, distorted`. It asks the model not to invent figures in background holes; it is a request, not a guarantee.
- Writes are constrained to the mask, and the pixels outside it stay byte-identical (see [ARCHITECTURE.md](ARCHITECTURE.md#v3-masked-generative-reconstruction)).
- **No NSFW safety checker runs.** SD 1.5 is loaded with Diffusers' `safety_checker=None`, and the SDXL inpainting pipeline has none. Generated content is not filtered. The licences' use restrictions still apply to you.

| Preset | Model | Settings | Typical time (M4) | Worker peak memory |
|---|---|---|---|---|
| QUICK | SD 1.5 | prefill 0.6, 30 steps → 18 effective, 512 px crops, STRICT | about 45 s | 6.05 GiB fresh worker; up to 8.63 GiB in the feasibility runs |
| HIGH | SDXL | prefill 0.6, 25 → 15 steps, model mask dilated 8 px, STRICT | about 150 s | 9.6–11.0 GiB |
| MAXIMUM | SDXL | HIGH with 30 → 18 steps and 3 candidates, STRICT | about 550 s | about 9.5 GiB |

"Prefill 0.6" means generation starts from the V2 LaMa fill at strength 0.6, so the model runs `int(steps × 0.6)` steps. The progress bar and the result card show these *effective* steps.

**Why these models.** Both run on Apple's MPS backend in 16 GB, are not gated, and have pinned, reproducible Diffusers repositories. **V3 never beat LaMa on held-out pixels;** see [BENCHMARKS.md](BENCHMARKS.md#4-v3-generative-fill). It is offered for content that LaMa cannot plausibly invent, not as a more accurate reconstruction.

## Apple SHARP (V4, optional)

**What it does.** A feed-forward network that predicts a metric-scale 3D Gaussian scene from one image in one pass: 1,179,648 Gaussians at a fixed internal resolution of 1536 px. The focal length comes from the photo's EXIF; without it, a 30 mm-equivalent lens is assumed.

**Licence. Research use only, non-commercial** (Apple Machine Learning Research Model License).
- The weights are not redistributed here.
- `setup_v4.sh` asks you to accept the licence before it downloads anything.
- V1–V3 never touch SHARP.

**Why fp32.** fp16 and bf16 autocast both run, but they **halved the predicted depth** (median 4.86 m → 2.35 m), and their renders agreed with fp32 at only 15.49 dB. So fp32 is the only mode the app uses.

**Cost on the test Mac:**
- 7.6–9.2 s to load and 17–40 s to predict;
- a peak footprint of about 12.2–12.3 GB, with memory pressure CRITICAL and 3.6–6 GB of swap growth.

The worker loads SHARP for each job and frees it afterwards. Running 12 photos in one process grew the footprint to 14.6–15.3 GB and slowed prediction to 55–179 s per photo through paging. That is why the worker never keeps the model loaded.

**Rendering.** SHARP's own renderer uses gsplat's CUDA rasteriser, which does not run on a Mac. PERSPECTIVE therefore includes its own PyTorch reference renderer, tested against gsplat's projection and SH maths. It reproduces the input photo at 33.25 dB PSNR from the source camera. The browser uses Spark for interactive viewing at 61 fps.

**Scale is predicted, not measured.** On Middlebury, SHARP's scale error ranged from −10 % to +118 % (median magnitude about 16 %). The studio labels its coordinates "metric estimate".

## Candidates that were measured and not selected

| Candidate | Role | Result | Decision |
|---|---|---|---|
| Depth Anything V2 Small, Core ML fp16 / 6-bit / fp32 (Apple) | depth | about 23 ms, but fixed 518×392 input and softer edges | Optional (`--candidates`, `PERSPECTIVE_DEPTH_MODEL`) |
| Depth Anything V2 Small, ONNX fp16 | depth | same accuracy, slower on CPU | Optional |
| LaMa ONNX fp32 (Carve) and fp16 weights (g-ronimo) | inpainting | same look, larger and slower | Optional |
| Depth Anything V2 Base / Large / Giant | depth | CC-BY-NC-4.0 | Not used |
| SDXL from noise (no prefill) | V3 | invented objects in holes; 11.80 dB held-out vs 15.14 dB with prefill | Rejected |

Researched for V4 but not run: **Qwen-Image-Edit with a multi-angle LoRA, and MetaView.** Both were too large for 16 GB of memory and about 10 GB of free disk. Both are also generative, which is V3's role.

## Switching models

```sh
./.venv/bin/python scripts/download_models.py --candidates                 # fetch + verify all 8 V1/V2 candidates
PERSPECTIVE_DEPTH_MODEL=depth-anything-v2-small-coreml-f16 ./scripts/start.sh
PERSPECTIVE_INPAINT_MODEL=lama-onnx-fp32-carve ./scripts/start.sh
```

`GET /api/models` lists every manifest entry, with its revision, size, licence and loaded state.
