# Limitations: what PERSPECTIVE cannot do

This is single-image novel-view synthesis. Every version starts from one photograph and a *prediction* of its 3D structure. It is not photogrammetry, not a 3D scan, and not a recovery of hidden content. The numbers below are from [BENCHMARKS.md](BENCHMARKS.md).

## By construction (all versions)

- **Hidden content is invented, not recovered.** Anything behind a foreground object or outside the frame has to be synthesised. LaMa, Stable Diffusion and SHARP all produce *plausible* content; none of them can know what was really there. Hidden faces, text, logos and specific objects will not reappear correctly. The UI and exports mark synthesised regions in V1–V3.
- **Small moves only.** Results are clean up to about 3 % parallax, show defects from about 4.5 %, and are labelled EXPERIMENTAL from 6 %. The back of an object is not in the photo, so 180° and 360° turnarounds are impossible.
- **Coverage is not confidence.** "Missing %" is the share of the view with no source pixels. It says nothing about whether the visible pixels are right.
- **Colours in overlays are interface conventions, not confidence values.**
- **One machine.** Everything was developed and measured on one M4 MacBook Air with 16 GB. Other Macs are untested; see [Hardware](../README.md#hardware).

## V1 / V2 (depth mesh + LaMa)

- **Relative depth only.** Depth Anything V2 predicts which surfaces are nearer, with an unknown scale and offset. There are no metres. "Depth strength" is your assumption, and a different strength gives a different, equally "valid" scene.
- **Field of view is assumed** (60° diagonal) unless the photo carries a 35 mm-equivalent focal length in EXIF. A wrong FOV bends planes slightly.
- **One depth per pixel.** Semi-transparent things (glass, smoke, hair wisps) get a single depth.
- **Most real-world error is depth error.** With *exact* depth on synthetic scenes, the geometry and masks are accurate: 29–40 dB on visible pixels, and 96–100 % of unseen pixels flagged. With *model* depth, the same scenes score 13–18 dB.
- **V2 fixed the streaks, not the accuracy.** On 12 real held-out Middlebury views, V2's final image is level with V1's (19.63 vs 19.67 dB). Its kept pixels are slightly better, but it hands a little more of the frame to LaMa, whose fill scores no better than the pixels it replaces.
- **LaMa context: no setting wins everywhere.** Hiding nearby foreground from LaMa removes a ghost edge on one photo and cuts a dark notch into a portrait's jaw on another. It is off by default and available in the Depth panel.
- **LaMa works at 512×512 per crop.** Large holes are filled at reduced effective resolution and look softer.

## Measured failure cases (all in the gallery's "failure lab")

| Case | What happens |
|---|---|
| Thin structures (bicycle spokes, railings) | Thinner than the depth model resolves. Spokes tear and smear between the wheel and the wall. |
| Reflections, wet ground, mirrors | Reflected scenes get the depth of the reflecting surface and move like a painting on the ground. |
| Fine hair against a background | Edges tear or carry background colour, and the mask becomes ragged. |
| Large moves (for example an orbit of about 15°) | A quarter of the frame can need synthesis. The fill is visibly invented. |
| Flat graphics in front of a textured wall (synthetic) | The depth model reads the card as part of the wall: there is no parallax, so the view is geometrically wrong (13 dB against the ray-traced truth). |
| Top-down scenes (desk) | Depth is plausible, but a laptop screen reads as very near. Acceptable for small moves. |

## V3 (Stable Diffusion inpainting)

- **Not more accurate than LaMa.** On three real held-out views: LaMa 16.17 dB; best V3 15.89 dB (MAXIMUM, STRICT); HIGH 15.80 dB. V3 is for content LaMa cannot plausibly invent, judged by eye.
- **Slow and memory-hungry.** QUICK takes about 45 s, HIGH about 2.5 min and MAXIMUM about 9 min per view. The worker peaks at 6–11 GiB, and memory pressure reached CRITICAL on the first job after a worker start.
- **Invented content can include things that should not be there.** The default negative prompt asks for no people, faces or text. That is a request to the model, not a guarantee. No NSFW safety checker runs on the output.
- **The candidate pick is a smoothness criterion** (lowest colour step across the mask boundary), not a realism score.
- **It cannot fix wrong geometry on its own.** Pixels that are geometrically wrong but "valid" (for example a wall seen through a tear in a near object) are protected by the STRICT mask. You have to authorise them in the mask editor, and whether the regenerated result is better has no ground truth to check against.
- **Cropping unsupported borders changes the aspect ratio**, and the UI shows the cropped size.
- **Results are bound to their scene.** Changing the depth, the camera or the mask makes an older result STALE; it is not shown as current.

## V4 (Apple SHARP, 3D Gaussians)

- **Research-only licence.** The SHARP weights may be used only for non-commercial research; see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
- **Not more accurate on average.** On 12 Middlebury scenes, V4 scored 19.35 dB vs V2's 19.63 dB, with LPIPS 0.211 vs 0.185. It wins clearly on 5 scenes (up to +2.3 dB) and loses Teddy by 5.2 dB. The outcome follows how right its depth shape is.
- **Scale is predicted.** SHARP's metric scale was off by −10 % to +118 % on Middlebury. Coordinates are labelled "metric estimate", and camera moves in "metres" are only as right as that estimate.
- **Heavy on 16 GB.** About 12.3 GB peak footprint, memory pressure CRITICAL, and 3.6–6 GB of swap growth per build. Close other heavy apps first. A Mac with 8 GB is not expected to cope.
- **Cancel is not instant.** A SHARP forward pass cannot be interrupted. A cancelled build finishes its pass (up to about 40 s) and its result is discarded.
- **The browser view is a preview.** Spark's rendering is not pixel-identical to the reference renderer. Use the full-resolution export for anything you measure.
- **When it fails, whole objects land in slightly wrong places.** V4 does not tear like a depth mesh, but its errors are harder to see and are punished hard by pixel metrics.
- **No EXIF focal length** means SHARP assumes a 30 mm-equivalent lens, and the field of view may be off. The photo check warns about this.
- **Scenes persist** in `runtime/v4/scenes/` until you delete them in the studio or remove the folder. Each scene keeps the uploaded photo with its original EXIF.

## Engineering limits

- At most 3 V1/V2 sessions are kept in memory; the oldest is evicted and its files deleted. Each session caches up to 8 views.
- One V3 job and one V4 job at a time (HTTP 409 otherwise).
- Uploads are limited to 60 MB and 80 megapixels, and must be at least 64 px on each side. HEIC needs `pillow-heif`, which is installed by default.
- Core ML depth is available as an option, not the default. No GPU or Neural Engine claim is made for ONNX Runtime, which runs on the CPU here.
- The server is for your own machine only. Do not expose it on a network.
