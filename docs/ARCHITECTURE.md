# Architecture

PERSPECTIVE is one local web app with three Python environments:

| Environment | Holds | Started |
|---|---|---|
| `.venv` | FastAPI server, ONNX Runtime (depth, LaMa), OpenCV, geometry, the V3/V4 job managers | `./scripts/start.sh` |
| `.venv-v3` | PyTorch + Diffusers: SD 1.5 / SDXL inpainting worker | on the first V3 job; exits after 300 s idle |
| `.venv-v4` | PyTorch + Apple ml-sharp: SHARP worker and reference Gaussian renderer | on the first V4 build; exits after 180 s idle |

**The app process never imports PyTorch.** It talks to each worker over stdin/stdout, one JSON object per line. Each worker runs one job at a time; a second request while one is running gets HTTP 409, and is never queued silently. Deleting `.venv-v3` or `.venv-v4` disables that version and nothing else.

```
browser (127.0.0.1:8770)                       app process (.venv, uvicorn, 127.0.0.1 only)
┌───────────────────────────────┐  HTTP/JSON  ┌──────────────────────────────────────────────┐
│ /        dashboard (V1·V2·V3) │ ──────────▶ │ backend/api/   routes · v3_routes · v4_routes │
│   camera.ts  (= camera.py)    │             │ services/      pipeline · registry · exporter │
│   mesh.ts    renderer.ts      │ ◀────────── │ geometry/      camera · depth_refine · mesh · │
│   maskEditor.ts               │ PNG · mesh  │                visibility · masks · parallax │
│ /studio  V4                   │ · PLY       │ models/        depth (ONNX|Core ML) · LaMa   │
│   v4/viewer.ts (Spark)        │             │ v3/jobs.py ──JSON lines──▶ v3/worker.py (.venv-v3)
│   v4/studio.ts                │             │ v4/jobs.py ──JSON lines──▶ v4/worker.py (.venv-v4)
└───────────────────────────────┘             └──────────────────────────────────────────────┘
```

## V1 / V2: depth → mesh → render → mask → fill

1. **Upload.** `POST /api/sessions`, or `POST /api/sessions/gallery/{id}` for a sample.
   - The photo is decoded: EXIF orientation applied, ICC profile converted to sRGB, alpha flattened onto white.
   - Limits: 60 MB and 80 megapixels. Decoding is bounded by pixel count, so a small compressed file cannot expand into a huge bitmap.
   - The untouched original is stored in `runtime/sessions/<id>/`, and a working copy of at most 2048 px is kept in memory.
2. **Depth.** `POST /api/sessions/{id}/depth`.
   - Depth Anything V2 Small runs at about 518 px and returns **relative inverse depth**, with an unknown scale and shift. There are no metres anywhere in V1–V3.
   - The prediction is normalised between its 2nd and 98th percentiles and mapped to a depth range that you control ("depth strength", Z_far / Z_near, default 4).
3. **Upsampling.** The low-resolution depth is enlarged to the working resolution.
   - **V1** uses bicubic upsampling. At a depth edge it rings: it overshoots nearer than the foreground and farther than the background, and leaves a 3–6 px ramp of in-between depths. Each of those values becomes a sliver of "rubber" geometry that tears into streaks when the camera moves. On a mug test photo, the network's clean step of 0.87 → 4.58 became 0.52 / 1.52 / 3.09 / 5.03 across 4 px.
   - **V2** uses edge-aware "step" upsampling (`geometry/depth_refine.py`):
     - It finds discontinuities where the *network's own* output jumps by more than 5 % of the depth range.
     - Inside that band only, it assigns each pixel to the near or far side, by depth and by colour.
     - Each band pixel takes that side's depth, extrapolated from confident pixels.
     - Everywhere else the bilinear upsample is left untouched.
4. **Mesh.** A grid mesh (640 cells on the long side) is unprojected with a pinhole camera. The field of view comes from the EXIF 35 mm-equivalent focal length, or defaults to 60° diagonal. Triangles that span a relative depth jump larger than 8 % are cut. They are kept as "rejected" triangles, which are used only for diagnostics.
5. **Preview.** The browser downloads `mesh.bin` and `texture.jpg` and renders them in WebGL at display rate, with the same projection maths as the Python code. The TypeScript and Python camera code are parity-tested.
6. **Reference render.** When the camera has been still for 320 ms, `POST …/render` re-renders the view at 1024 px in Python with a z-buffer. Responses tagged with an outdated camera are ignored. Each session caches up to 8 views, and at most 3 sessions are kept (least recently used is evicted, and its files are deleted).
7. **Masks.** Every pixel of the new view is classified:

   | Code | Category | Meaning |
   |---|---|---|
   | 0 | valid | Reprojected from the photo |
   | 1 | disoccluded | Behind a depth edge; the original camera never saw it |
   | 2 | out of frame | Outside the original field of view |
   | 3 | small gap | A tiny rasterisation crack |
   | 4 | seam | A 2 px band beside holes. V2 grows it into the background only. |
   | 5 | distorted boundary | Valid, but drawn from a triangle stretched more than 3.0× by the move (V2) |

   V2 measures stretch relative to legitimate magnification: the raw area ratio divided by (Z_src / Z_tgt)². This way a push-in does not count as distortion.
8. **Fill.** `POST …/views/{v}/inpaint` runs only when you ask.
   - LaMa fills the masked pixels in 512 px crops, which are then composited.
   - V2 chains the crops: later crops see earlier fills as context and write only pixels that are still unfilled. This fixes V1's rectangular seams.
   - Pixels outside the mask are never changed.
9. **Export.** `POST …/export` re-renders at the chosen size (1024, 1536 or 2048 px), re-runs LaMa at that size if the export needs it, and writes PNG or JPEG **without metadata**.

**V1 is still selectable.** `SceneParams.profile("v1")` in `services/pipeline.py` reproduces the original code path bit-for-bit, verified on raw render, mask, categories, AI output and geometry.

### Camera and parallax

The camera supports translation, orbit around a pivot at the subject's depth, yaw/pitch/roll, and zoom. The API accepts orbits up to 35°; the UI offers up to 20°.

**What matters for artifacts is parallax, not degrees.** `geometry/parallax.py` and `frontend/src/camera.ts` measure parallax as the P1–P99 spread of pixel displacement against a rotation-only reference, as a fraction of the frame width. A pure rotation has zero parallax and never opens holes.

| Parallax (HUD) | Level | What was observed on test photos |
|---|---|---|
| ≤ 3 % | conservative | Clean silhouettes; 0.1–8.6 % of the frame synthesised, depending on direction |
| 3–6 % | moderate | Rim defects on a mug from about 4.5 %, degrading hair edges |
| ≥ 6 % | experimental | Visible face and silhouette artifacts; up to 21 % synthesised at 9 % |

Presets are *directions*. Each one is scaled per photo, by bracket-doubling and then bisection, to a target parallax:
- 2 % for left/right and higher/lower;
- 3 % for push in and pull back;
- 2.5 % for the subtle orbit;
- 9 % for the experimental stress preset.

**Push in** is the safest move: it opens almost nothing. **Higher/lower** opens the most.

### Decisions that are not obvious

- **LaMa context exclusion is off by default.** Hiding foreground pixels near a hole from LaMa, for the model input only, removed a "ghost handle" that LaMa painted beside a mug. On a dark-haired portrait it cut a dark notch into the jaw instead, and it cost 0.26 dB on Middlebury. It is available as an opt-in, 12 px setting in the Depth panel.
- **Edge snapping is off in V2.** The step upsampler already produces the step that snapping tried to create (19.51 vs 19.51 dB).
- **Forward splatting was rejected** in favour of the mesh: 19.40–19.53 dB vs 19.51 dB, and much worse kept-pixel accuracy with exact depth.

The measurements behind these decisions are in [BENCHMARKS.md](BENCHMARKS.md).

## V3: masked generative reconstruction

The contract, enforced in three places:

```
final = render · (1 − mask) + generated · mask        (mask ∈ {0,1}, per pixel)
```

1. `backend/v3/engine.py` composites with a boolean index and raises an error if any pixel outside the mask differs from the V2 render.
2. The worker recomputes the check after writing the PNG and reports it for every candidate.
3. `tests/v3/test_engine_contract.py` and `tests/integration/test_v3_api.py` test it, including a lossless PNG round trip.

**Mask modes:**
- **STRICT** (the default for every preset) authorises categories 1–5.
- **ADAPTIVE** and **MAXIMUM** also authorise a 4 px background-side band around each hole, plus valid pixels stretched more than 2×. Foreground pixels within 6 px of a hole are always **protected**.

The model sees more than it may write. Crops include real pixels as context, and HIGH/MAXIMUM dilate the mask by 8 px *for the model input only*: SDXL's latent mask is 8× coarser, and thin cracks otherwise come back grey.

**Prefill.** Every preset starts from the V2 LaMa fill of the same view, at strength 0.6, not from noise. From noise, SDXL invented objects in the holes.

**Seam refinement** corrects the VAE's small colour drift. It measures the drift in a ring *outside* the mask and diffuses the correction *inside* the mask only.

**Outpainting.** You can **preserve the full frame** (out-of-frame borders are generated and marked) or **crop unsupported borders**. The crop is the largest rectangle with no out-of-frame pixels; it does not keep the aspect ratio, and the UI shows the cropped size.

**Mask editor** (`frontend/src/maskEditor.ts`):
- Tools: REPAIR (mustard), ERASE (lilac), PROTECT (olive), a REGION box (oxblood) and PAN.
- Brush size, overlay opacity, 40 levels of undo/redo, and zoom FIT, 2×, 4× or 8×.
- Edits are stored in the rendered view's pixels and uploaded as a one-channel PNG (`PUT …/v3/edits`, content-addressed).
- The final mask is `(automatic | repair) & ~(protect & automatic & valid)`.
- After each stroke, the server's pixel count is compared with the editor's own count.
- Geometric reliability layers (`geometry/reliability.py`) can be shown and added on request: tear leak, stretched, edge source, fragment and grazing. None is added automatically, because on held-out data none of them reliably improved when repaired.

**Jobs.**
- Each job is bound to its session, view, scene version, camera, mask mode, outpaint policy and mask hash. A result that no longer matches the live scene is reported as STALE.
- **Cancel** stops the worker at the next diffusion step. If it has not acknowledged within 20 s (for example while loading weights), the manager terminates its own child process.
- A watchdog samples system memory pressure every second while a job runs. 10 s of CRITICAL in a row terminates the worker.
- There is no silent fallback to LaMa under the V3 label.

**Candidates.** MAXIMUM generates 3 candidates with seeds 1234–1236. The default pick is the one with the lowest seam error, meaning the colour step across the mask boundary. That is a smoothness criterion, not a judgement of realism; you can pick any candidate.

## V4: Studio (Apple SHARP)

V4 is a separate page, `/studio`. It reuses nothing from the V1–V3 render path.

1. **Upload one photo.** It is validated: format, pixel bounds, HEIC through pillow-heif, EXIF orientation. The original bytes are kept untouched in `runtime/v4/scenes/<id>/inputs/`.
2. **Photo check** (`backend/v4/photo_check.py`, in the app environment). It reports the format, the size, whether EXIF has a focal length, and heuristic sharpness and exposure indicators. These are labelled as heuristics, not calibrated probabilities. Without a focal length, SHARP assumes a 30 mm-equivalent lens.
3. **Build.** `POST /api/v4/scenes/{id}/build`. The worker loads SHARP in fp32, about 8–9 s; predicts, 17–40 s on the test Mac; writes `scene.ply` with 1,179,648 Gaussians; and frees the model.
   - fp16 and bf16 were rejected: both halved the predicted depth.
   - Peak memory is measured and stored with the scene.
4. **Cancel.** A SHARP forward pass cannot be interrupted. A cancelled build finishes its pass, its result is discarded, and no `scene.ply` is left behind.
5. **Coordinate system.** It is labelled "metric estimate (SHARP; scale predicted, not measured)", because SHARP's scale is a prediction.

**Browser view** (`frontend/src/v4/viewer.ts`):
- Spark 2.4 with three.js. It uses Spark's extended splat encoding; `?packed=1` restores the default packed encoding.
- The camera is set from OpenCV-convention matrices.
- Orbit, pan, dolly, zoom, FOV, presets and reset are available. Live readouts show the move in scene units and as a percentage of the near depth.

**Reference renderer** (`backend/v4/splat_render.py`):
- A deterministic PyTorch rasteriser, needed because gsplat's rasteriser is CUDA-only.
- It matches gsplat 1.5.3's projection (EWA Jacobian, 1.3× FOV clamp, 3.33σ extent) and SH evaluation, tested against gsplat's reference maths.
- It composites depth-sorted fragments in linear RGB, as SHARP's own renderer does.
- Every V4 metric and the full-resolution export come from this renderer. The browser view is a preview.

**Export:** the browser view as PNG, the camera as JSON (OpenCV convention, with the coordinate-system label), and a full-resolution reference render.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` · `/api/system` · `/api/models` · `/api/gallery` | Status, memory and power, model manifest, samples |
| POST | `/api/sessions` · `/api/sessions/gallery/{id}` | New session from an upload or a sample |
| DELETE | `/api/sessions/{id}` · `/api/sessions` | Delete one or all sessions, including their files |
| POST | `/api/sessions/{id}/depth` · `/scene` | Depth and scene; rebuild with new depth or mesh parameters |
| GET | `/api/sessions/{id}/mesh.bin` · `texture.jpg` · `original.jpg` · `depth/{kind}.png` | Data for the UI |
| POST | `/api/sessions/{id}/render` | Reference render for a camera; returns a view id and statistics |
| GET | `/api/sessions/{id}/views/{v}/{kind}.png` | View images (raw, quick, ai, mask, categories, …) |
| POST | `/api/sessions/{id}/views/{v}/inpaint` | LaMa fill (409 if superseded) |
| POST | `/api/sessions/{id}/export` | Download, without metadata |
| GET | `/api/v3/status` | V3 environment, models, presets and their measured costs |
| POST | `/api/sessions/{id}/views/{v}/v3/mask` · `PUT …/v3/edits` | Mask preview; mask-editor edits |
| GET | `/api/sessions/{id}/views/{v}/reliability[/{layer}.png]` | Geometric reliability layers |
| POST | `/api/sessions/{id}/views/{v}/v3/jobs` | Start a V3 job |
| GET / POST | `/api/v3/jobs/{jid}` · `/api/v3/jobs/{jid}/cancel` | Job progress; cancel |
| POST | `/api/sessions/{id}/compare` | V1 and V2 renders of one camera on the cached depth; the dashboard adds the V3 result when there is one |
| GET | `/api/v4/status` | V4 environment and checkpoint; the install command if missing |
| GET / POST | `/api/v4/scenes` | List scenes; create one from exactly one photo |
| GET / DELETE | `/api/v4/scenes/{id}` | Scene metadata; delete the scene and its photo |
| POST | `/api/v4/scenes/{id}/build` · `/render` | SHARP build; full-resolution reference render |
| GET / POST | `/api/v4/jobs/{jid}` · `/api/v4/jobs/{jid}/cancel` | Job progress; cancel |
| GET | `/api/v4/scenes/{id}/file/{name}` · `/photo/{name}` · `/api/v4/renders/{jid}.png` | `scene.ply`, the input photo, renders (allow-listed) |

Request bodies are validated with Pydantic bounds. Errors come back as short, readable messages, never as stack traces.

## Security and privacy

- The server binds to `127.0.0.1`. `TrustedHostMiddleware` rejects non-local `Host` headers, which blocks DNS rebinding.
- A strict Content-Security-Policy allows same-origin resources only, plus `wasm-unsafe-eval` and blob workers for Spark.
- Only photos you upload are read; nothing scans a photo library.
- Runtime data lives in `runtime/` (git-ignored). V1/V2 session folders are deleted on eviction, on Clear, on `stop.sh` and at start-up. V4 scenes persist until you delete them in the UI or run `rm -rf runtime/v4`.
- No telemetry, no analytics and no network calls at run time.

## Frontend and design system

- Vite + TypeScript (strict). `frontend/index.html` is the dashboard and `frontend/studio.html` the V4 studio.
- `src/tsq.css` holds the generic Tech Side Quest tokens and components:
  - cream `#F4DBC1`, ink `#171717`, oxblood `#771B35`, mustard `#FFB82E`, olive `#A1AC59`, lilac `#DCC8E0`;
  - 3–5 px ink borders and hard offset shadows;
  - Poppins for display text and IBM Plex Mono for data, both bundled locally via Fontsource (no CDN).
- `src/styles.css` and `src/v4/studio.css` hold the page-specific styles.
- **Colours in masks and overlays are interface conventions, not confidence values.** Mustard means unsupported, lilac additional authorised, olive kept, ink protected, and oxblood cropped.
