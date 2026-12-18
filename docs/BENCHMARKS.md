# Benchmarks

**Read this first.**
- Every number here was measured on **one machine**: a MacBook Air (Apple M4, 10 cores, 16 GB unified memory, fanless) on macOS 27.2.1, with Python 3.13.4, on AC power, with Low Power Mode off. **Other apps were running** during most runs, so the timings are realistic rather than best-case.
- **Performance and accuracy are measured separately.** Timings on gallery photos say how long things take, not how correct they are; those photos have no ground truth.
- **Accuracy comes only from held-out real views.** Middlebury 2014 provides real stereo pairs, so the second view is known. 12 scenes were used, and 3 of them for V3.
- **Synthetic scenes** with exact depth test the geometry code against known answers. They are not evidence of real-world quality.
- **Memory** for workers is the process's *physical footprint*, which includes GPU (MPS) buffers, in GiB. **Pressure** is macOS's system-wide memory-pressure level: 1 normal, 2 warn, 4 critical. Other apps count toward it.

Raw files in [`benchmarks/`](../benchmarks/):

| File | Contents |
|---|---|
| `pipeline_20261218.json` | V1/V2 pipeline timings on 6 gallery photos, plus one real V4 build. Reproduce with `scripts/benchmark_pipeline.py --v4`. |
| `model_benchmarks.json` | Model selection: depth and LaMa candidates, latency and quality versus reference. |
| `v31_reliability_heldout.json` | Held-out test of the geometric reliability layers (Middlebury, 12 scenes). |

The Middlebury evaluation harness and the per-case logs of the V2, V3 and V4 accuracy studies are **not** part of this release. The logs also cover the developer's personal test photos. The tables below reproduce their Middlebury and synthetic results.

## 1. Pipeline performance (2026-12-18)

`scripts/benchmark_pipeline.py` against a running server. The camera is fixed (orbit 4° / 1.5°, pivot Z = 2), a deliberately visible move, the same for both engines. The load average was about 11 / 6 / 5. A "LaMa" time covers all the crops of one view.

| Photo | Engine | Working size | Depth (ms) | Mesh (ms) | Render 1024 px (ms) | Missing | LaMa (ms, crops) | Valid pixels preserved |
|---|---|---|---|---|---|---|---|---|
| desk | V1 | 1600×1064 | 1949 ¹ | 35.7 | 585 | 12.3 % | 2784 (1) | yes |
| desk | V2 | 1600×1064 | 496 | 29.1 | 482 | 10.6 % | 905 (1) | yes |
| living room | V1 | 1200×1600 | 669 | 39.4 | 647 | 12.5 % | 2702 (3) | yes |
| living room | V2 | 1200×1600 | 361 | 31.9 | 627 | 11.4 % | 2598 (3) | yes |
| concert hall | V1 | 1600×1250 | 392 | 44.4 | 404 | 9.4 % | 2722 (3) | yes |
| concert hall | V2 | 1600×1250 | 387 | 35.5 | 367 | 10.1 % | 3628 (4) | yes |
| mountain lake | V1 | 1600×1063 | 454 | 39.0 | 283 | 4.9 % | 1764 (2) | yes |
| mountain lake | V2 | 1600×1063 | 451 | 34.7 | 302 | 4.3 % | 1752 (2) | yes |
| street alley | V1 | 1600×1069 | 451 | 38.4 | 306 | 11.6 % | 850 (1) | yes |
| street alley | V2 | 1600×1069 | 449 | 33.3 | 305 | 10.6 % | 994 (1) | yes |
| bicycles | V1 | 1600×1067 | 480 | 37.5 | 431 | 14.0 % | 1882 (2) | yes |
| bicycles | V2 | 1600×1067 | 501 | 32.2 | 380 | 13.7 % | 1783 (2) | yes |
| **Median** | **V1** | | **467** | **38.7** | **417** | | **2292** | |
| **Median** | **V2** | | **450** | **32.8** | **374** | | **1767** | |

¹ The first inference after start-up includes warm-up.

The server's resident memory after this run was 2093 MB. Right after start-up, with both models loaded, `healthcheck.py --full` measured 898 MB.

Earlier development measurements, which agree with these: depth 0.31–0.51 s per photo; LaMa about 0.7–1.0 s per 512 px crop; the V2 step upsampler adds 60–80 ms per scene build; 18 full upload → depth → render → LaMa cycles plateaued at 2.4–2.55 GB RSS, with no growth trend.

## 2. Model selection (Phase Zero, 2026-12-14)

From `model_benchmarks.json`. Depth: 6 gallery photos, 10 runs each after warm-up. LaMa: 8 cases (two mask shapes on four photos), 3 runs each. Load average 3–5.

| Depth candidate | Runtime | Median latency | Normalised MAE vs ONNX fp32 | Edge strength vs ONNX fp32 |
|---|---|---|---|---|
| **ONNX fp32 (selected)** | ONNX Runtime, CPU | **420 ms** | 0 | 1.00 |
| ONNX fp16 | ONNX Runtime, CPU | 618 ms | 0.0002 | 1.00 |
| ONNX fp32 | ONNX Runtime, Core ML EP | 1928 ms | 0 | 1.00 |
| Core ML fp16 | Core ML, all compute units | 22.5 ms | 0.043 | 0.76 |
| Core ML 6-bit palettized | Core ML, all compute units | 22.9 ms | 0.042 | 0.74 |
| Core ML fp32 | Core ML, all compute units | 50.2 ms | 0.043 | 0.76 |

Core ML is 18× faster but takes a fixed 518×392 input, letterboxes non-4:3 photos, and gives about 24 % weaker depth edges. Depth runs once per photo, so ONNX fp32 was selected.

| LaMa candidate | Median per 512 px crop | Mean difference in mask vs fp32 | Magenta-artefact pixels |
|---|---|---|---|
| fp32 (Carve) | 1708 ms | 0 | 0.005 % |
| **int8 (g-ronimo, selected)** | **955 ms** | 2.5 / 255 | 0.007 % |
| fp16 weights (g-ronimo) | 8615 ms | 0.15 / 255 | 0.005 % |

## 3. V2 quality correction

### Depth edges (15 images)

| | Bicubic (V1) | Step (V2) |
|---|---|---|
| Flying pixels | 21.5 % | 16.6 % |
| In-between "ramp" pixels | 20.1 % | 5.3 % |
| Boundary-band MAE | 0.1191 | 0.1200 |

Rejected alternatives:

| Alternative | Result |
|---|---|
| Joint bilateral upsampling | 21.4 % flying pixels, 0.74 s |
| Guided filter | 25.4 % flying pixels |
| Depth inference at 770 px | about 3 % better at boundaries, 4× the latency |
| Depth inference at 1036 px | worse overall, 5 s |

### Held-out accuracy: real Middlebury, model depth, n = 12

Each view is rendered at the second camera's true position. Model depth is affine-aligned to the ground truth for every version.

| Variant | Kept-pixel PSNR | False-kept | Final PSNR | Final SSIM | Synthesised |
|---|---|---|---|---|---|
| V1 | 21.39 dB | 2.63 % | **19.67 dB** | 0.690 | 13.9 % |
| First combined (context 24 px, boundary 2.0) | 21.64 dB | 2.44 % | 19.24 dB | 0.682 | 15.5 % |
| **V2 as shipped** | **21.60 dB** | 2.51 % | 19.63 dB | 0.686 | 15.0 % |

### Synthetic, exact depth, n = 6

| Variant | Kept PSNR | Kept-pixel edge error | Final PSNR (exact depth) | Final PSNR (model depth) |
|---|---|---|---|---|
| V1 | 38.05 dB | 4.01 | **26.70 dB** | **19.50 dB** |
| V2 as shipped | **38.58 dB** | **3.46** | 25.95 dB | 19.42 dB |

**Reading the tables:**
- V2 keeps slightly better pixels (+0.2 dB real, +0.5 dB exact depth) and cleaner edges (−14 % edge error with exact depth).
- V2 hands more of the frame to LaMa (15.0 % vs 13.9 %), and LaMa's fill scores below the slightly distorted pixels it replaces. **The final image is level with V1.**
- With exact depth, V2's background-only seam leaves the foreground edge visible to LaMa, which then continues it into the hole: −0.75 dB.

### Settings chosen from this data

| Setting | Measured | Shipped |
|---|---|---|
| Distorted-boundary threshold | 1.5× → 19.41 dB, 2.0× → 19.51 dB, 3.0× → 19.57 dB (final PSNR) | 3.0× |
| LaMa context exclusion | 8–24 px: 19.24–19.42 dB; 12 px with shipped settings 19.37 dB; off 19.63 dB. It also cut a notch into a portrait's jaw. | Off (opt-in, 12 px) |
| Edge snapping | 19.51 vs 19.51 dB | Off |
| 2× supersampling | +0.14 dB real, +0.4 dB exact, 3.7× render time | Off (available) |
| Forward splatting instead of the mesh | 19.40–19.53 dB vs 19.51 dB; kept pixels with exact depth 32.2–32.7 vs 38.6 dB | Mesh |

### Camera ranges (parallax sweep)

Measured on a mug photo and two portraits, in four directions, at parallax targets of 1–9 %.

| Parallax | Synthesised share | Observed |
|---|---|---|
| ≤ 3 % | 0.1–8.6 % | Clean silhouettes on all three photos |
| 3–6 % | | Rim defects from about 4.5 %; hair edges degrade |
| ≥ 6 % | up to 21 % at 9 % | Face and silhouette artifacts |

## 4. V3: generative fill

### Held-out fill PSNR: real Middlebury views, hidden pixels known (n = 3)

All the configurations below (B, C, E, E_strict) are scored on the same STRICT pixels.

| Case | LaMa (V2) | SDXL HIGH (C) | SDXL MAXIMUM, ADAPTIVE (E) | SDXL MAXIMUM, STRICT (E_strict) |
|---|---|---|---|---|
| Adirondack | **16.80** | 16.34 | 16.28 | 16.55 |
| Motorcycle | **14.89** | 14.41 | 14.33 | 14.49 |
| Teddy | **16.81** | 16.65 | 16.24 | 16.63 |
| **Mean** | **16.17** | 15.80 | 15.62 | 15.89 |

n = 3, so differences of a few tenths of a dB are not statistically meaningful on their own. What carries weight is that the direction is the same on every case: **LaMa ≥ V3**, and adaptive < strict.

### The adaptive band: regenerate nearby real pixels?

Scored only on the band pixels around each hole:

| Case | Keep the V2 render | Regenerated (D) | Regenerated (E) |
|---|---|---|---|
| Adirondack | 22.90 | 20.57 | 22.19 |
| Motorcycle | 17.09 | 15.26 | 15.57 |
| Teddy | 22.35 | 19.28 | 19.24 |
| **Mean** | **20.78** | 18.37 | 19.00 |

The hypothesis that these pixels are better regenerated was **refuted** on this data. On a portrait, the band also reached hair beside an eye. STRICT is therefore the default for every preset.

### What actually helped

| Change | SDXL held-out fill PSNR |
|---|---|
| From noise | 11.80 dB (invented objects in the holes) |
| Start from the LaMa fill ("prefill", strength 0.6) | 15.14 dB |
| + dilate the model's mask by 8 px (writes still use the exact mask) | 15.80 dB |

Without the dilation, 34–70 % of the pixels in thin mask strokes came back grey, because SDXL's latent mask is 8× coarser than the image. With it, 0–12 % did.

### Preset selection

| Preset | Configuration | Typical time | Peak worker footprint | Held-out fill PSNR |
|---|---|---|---|---|
| QUICK | SD 1.5, prefill 0.6, 30 → 18 steps, 512 px crops, STRICT | about 45 s | 8.63 GiB (feasibility runs); 6.05 GiB in a fresh worker | 15.66 dB |
| HIGH | SDXL, prefill 0.6, 25 → 15 steps, dilate 8, STRICT | about 150 s | 10.98 GiB | 15.80 dB |
| MAXIMUM | HIGH with 30 → 18 steps and 3 candidates, STRICT | about 550 s | 9.45 GiB | 15.89 dB |
| *LaMa (V2), for reference* | | *about 1 s* | | *16.17 dB* |

The worker footprint depends on what the worker loaded before. A QUICK job after a HIGH job in the same worker showed 7.99 GiB, and in a fresh worker 6.05 GiB. The worker now resets its peak counter before each job and reports a per-job peak.

### Cost per configuration (9 cases each)

| Configuration | Median total | Per SDXL step | Max footprint | Pressure |
|---|---|---|---|---|
| C (HIGH) | 153 s | about 10 s | 9.63 GiB | CRITICAL once, otherwise warn |
| D (HIGH, ADAPTIVE) | 152 s | about 10 s | 9.71 GiB | CRITICAL once |
| E (MAXIMUM, ADAPTIVE) | 545 s | about 9.7 s | 9.66 GiB | CRITICAL once |
| E_strict (MAXIMUM, STRICT) | 556 s | | 9.45 GiB | CRITICAL once (of 3) |

Each CRITICAL reading came on the **first job after a fresh worker start**; the likely cause is the weight-load spike, but that has not been isolated. The other jobs peaked at warn or normal.
- **V3 time does not depend on how far the camera moves:** 148–165 s across 2–9 % parallax, because the regional crop keeps the model's pixel count roughly constant.
- **Denoising is over 90 % of the time.** One HIGH run on the desk photo took 172.3 s: 8.7 s to load, 1.7 s for prompt encoding, 159.7 s of denoising at about 10.6 s per step, and about 2 s of compositing and checks.
- **Preservation held everywhere.** Across 6 configurations × 9 cases, a 24-case camera sweep, and every browser run, zero pixels outside the mask changed.

### Fresh-clone check (2026-12-18)

`scripts/e2e_v3_workflow.py --preset quick --cancel` in headless Chrome, desk photo, run on two fresh clones:
- QUICK finished in 39.6 s and 34.5 s. The peak footprint was 6.05 GB, and 0 pixels changed outside the mask.
- A cancel was acknowledged in 1.8 s.
- V1 and V2 still worked afterwards.

## 5. Geometric reliability layers (V3.1 mask editor)

`v31_reliability_heldout.json`: 12 Middlebury scenes. For each layer, keeping the V2 pixels is compared with repairing them with LaMa.

| Layer | Pixels evaluated | Keep | Repair | Repair better |
|---|---|---|---|---|
| tear_leak | 905 | 11.22 dB | 11.51 dB | 2 of 5 (too few pixels: inconclusive) |
| stretched > 2× | 11,822 | 15.73 dB | 16.11 dB | 8 of 12 |
| edge_source | 112,066 | 15.91 dB | 15.49 dB | 4 of 12 |
| fragment | 44,812 | 14.47 dB | 13.42 dB | 5 of 12 |
| grazing | 295,526 | 18.82 dB | 17.10 dB | 1 of 12 |

No layer is added to the mask automatically. The mask editor shows each one with these numbers and lets you add it.

## 6. V4: Apple SHARP

### Held-out accuracy (Middlebury, 12 scenes)

The protocol:
- **Source:** the left photo, with its calibrated focal length.
- **Target:** the real right photo, never shown to any method. It is the same target image used for V1–V3.
- **V4 render:** SHARP's scene is rendered by the reference renderer at the calibrated right camera.
- **Scale correction:** V1/V2 depth is fitted with scale *and* shift to the true inverse depth. V4 gets only **one scale factor**, the weaker correction. LPIPS uses AlexNet.

| Scene | V1 | V2 | V4 | V4 − V2 | V2 LPIPS | V4 LPIPS | SHARP scale error | Depth error after scale |
|---|---|---|---|---|---|---|---|---|
| Adirondack | 22.07 | 22.15 | 21.67 | −0.48 | 0.166 | 0.154 | +7.7 % | 5.9 % |
| ArtL | 16.27 | 16.09 | 14.48 | −1.62 | 0.301 | 0.462 | +21.9 % | 19.8 % |
| Jadeplant | 17.54 | 17.27 | 16.54 | −0.73 | 0.345 | 0.400 | −1.5 % | 6.9 % |
| Motorcycle | 18.94 | 18.91 | 17.33 | −1.58 | 0.131 | 0.133 | +39.9 % | 6.3 % |
| Piano | 21.26 | 21.41 | **23.22** | +1.81 | 0.109 | **0.065** | +8.7 % | 1.6 % |
| Pipes | 17.23 | 17.03 | 16.76 | −0.27 | 0.248 | 0.249 | +117.9 % | 12.1 % |
| Playroom | 17.33 | 17.11 | **18.03** | +0.92 | 0.205 | **0.169** | +25.4 % | 2.7 % |
| Playtable | 19.81 | 20.14 | **22.46** | +2.32 | 0.166 | **0.073** | +29.0 % | 2.8 % |
| Recycle | 23.39 | 24.28 | 23.95 | −0.33 | 0.103 | 0.100 | −9.8 % | 4.5 % |
| Shelves | 23.55 | 23.81 | **23.98** | +0.17 | 0.084 | **0.067** | +10.6 % | 1.6 % |
| Teddy | 21.45 | 21.46 | 16.31 | **−5.16** | 0.139 | 0.467 | +82.7 % | 16.6 % |
| Vintage | 17.24 | 15.87 | **17.41** | +1.55 | 0.216 | **0.191** | −0.9 % | 4.7 % |
| **Mean** | **19.67** | 19.63 | 19.35 | −0.28 | **0.185** | 0.211 | | |

PSNR is in dB, full frame. Other means:

| | PSNR on pixels the source saw | SSIM |
|---|---|---|
| V1 | 21.17 dB | 0.662 |
| V2 | 21.23 dB | 0.658 |
| V4 | 20.34 dB | 0.616 |

V4 beats V2 on PSNR in 5 of 12 scenes and on LPIPS in 7 of 12. On the three scenes that also have V3 results (Adirondack, Motorcycle, Teddy), the mean PSNR / LPIPS are:

| V1 | V2 | V3 | V4 |
|---|---|---|---|
| 20.82 / 0.142 | 20.84 / 0.145 | 20.74 / 0.157 | 18.44 / 0.251 |

That subset contains V4's worst scene, so it is not representative of V4.

**Reading the table:**
- **Depth shape decides the outcome.**
  - Where SHARP's depth error after one scale correction is ≤ 4.7 %, V4 wins on LPIPS, and on PSNR in all but one case (Recycle, −0.33 dB).
  - Every scene with an error of 12 % or more is a loss.
- **SHARP's predicted metric scale is not reliable here.** It is off by −10 % to +118 %.
- **The source view is reproduced faithfully** (34.2–41.1 dB against the input photo), so the errors come from geometry, not colour.

### Software version

The V4 numbers in this section were measured with PyTorch 2.8.0. Release v1.0.1 moved the V4 environment to PyTorch 2.15.0 (plus patched Pillow, urllib3, certifi and others) to fix security advisories. The same desk photo was built under both environments and the outputs compared:

| | PyTorch 2.8.0 | PyTorch 2.15.0 |
|---|---|---|
| Reference render at the source camera vs the input photo | 34.89 dB | 34.89 dB |
| Difference between the two renders | 78.8 dB PSNR, at most 8/255 on any pixel | |
| Gaussian parameters | | means differ by 4 × 10⁻⁷ relative, opacities by 1 × 10⁻⁵ |
| Median Gaussian depth | 0.7577 | 0.7577 |
| Load / predict / peak footprint | 6.38 s / 15.79 s / 12.28 GB | 6.04 s / 13.3 s / 12.17 GB |

### Cost (SHARP, fp32, MPS)

| Measure | Development runs (2026-12-16) | Fresh-clone benchmark (2026-12-18, desk photo) |
|---|---|---|
| Checkpoint load | 7.6–8 s | 9.21 s |
| Prediction | 17–34 s | 40.16 s |
| Build, wall clock | | 53.8 s |
| Output | 1,179,648 Gaussians | 1,179,648 Gaussians, 66.1 MB PLY |
| Peak footprint | about 12.2–12.3 GB | 12.34 GB |
| Memory pressure | CRITICAL | CRITICAL |
| Swap growth | 4–6 GB | 3.61 GB |
| Reference render | | 800×532 in 5.01 s; 1600×1064 in 21.86 s |

Running 12 photos in one process grew the footprint to 14.6–15.3 GB and slowed prediction to 55–179 s per photo, with CRITICAL pressure on 11 of 12. This is why the worker loads SHARP per job. Browser e2e builds of the living-room photo took 72 s and 27 s on two fresh clones; the reason for the difference was not investigated.

### Browser fidelity

Spark is an interactive preview, not a measurement tool. Every V4 metric and every full-resolution export uses the reference renderer.
- The browser view is not pixel-identical to the reference renderer: Spark uses its own splat kernel and blending.
- Spark's default packed encoding stores centres as fp16 and scales as 8-bit values, which can soften detail. The app therefore uses the extended encoding; `?packed=1` restores the default.
- For a SHARP scene, the two encodings gave the same fidelity (29.07 vs 29.05 dB PSNR, same comparison). Both ran at 61 fps with 1,179,648 Gaussians in Chrome on the M4.

### Opt-in real-model test

`tests/integration/test_v4_api.py` includes a real SHARP build and a quarter-size render. It is skipped by default because it takes about a minute and about 12 GB of memory:

```sh
PERSPECTIVE_V4_REAL_SHARP=1 ./.venv/bin/python -m pytest tests/integration/test_v4_api.py -q
```

## 7. Datasets

- **Middlebury 2014** (MiddEval3 training, half resolution): Scharstein et al., GCPR 2014. It is used for every held-out accuracy number. It is not redistributed; get it from [vision.middlebury.edu](https://vision.middlebury.edu/stereo/data/scenes2014/).
- **Gallery photos** (CC0 / public domain): used for timings and screenshots only.
- **Synthetic scenes:** generated by `scripts/generate_test_scenes.py`, with exact depth and exact novel views.
