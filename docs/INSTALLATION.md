# Installation

Every command here was run from a fresh clone on the test machine: a MacBook Air with an Apple M4 and 16 GB, macOS 27.2.1, Python 3.13.4, Node.js 24.1 and npm 11.3. Other setups are untested; see [Hardware](../README.md#hardware).

## Requirements

| | Needed for | Notes |
|---|---|---|
| macOS on Apple Silicon | everything | Intel Macs, Linux and Windows are unsupported |
| Python **3.13** | everything | `brew install python@3.13`, or set `PYTHON=/path/to/python3.13` |
| Node.js 20+ and npm | building the frontend | Only at setup time |
| git | V4 | ml-sharp is installed from a pinned git commit |
| Google Chrome | the browser tests only | Playwright uses the installed Chrome; it downloads no browser |
| Disk | | V1/V2 about 0.85 GB; V3 adds about 10.2 GB; V4 adds about 3.9 GB |
| Network | setup only | The app runs offline afterwards |

No step uses `sudo`, changes system settings, installs packages globally, or needs an account or a token.

## 1. Core: V1 and V2 (required)

```sh
git clone https://github.com/Tech-Side-Quest/project-perspective.git
cd project-perspective
./scripts/setup.sh
./scripts/start.sh
open http://127.0.0.1:8770
```

`./scripts/setup.sh` took 40 s on the test machine, on a fast connection. It:

1. creates `.venv` with Python 3.13 (531 MB) and installs `requirements.txt`;
2. runs `scripts/download_models.py`, which downloads Depth Anything V2 Small (99.1 MB) and LaMa (62.1 MB) from their pinned Hugging Face revisions and checks every file's size and SHA-256;
3. runs `npm ci` and `npm run build` in `frontend/`, which installs 126 MB of `node_modules` and builds `frontend/dist`;
4. generates the synthetic test scenes in `tests/fixtures/synthetic/`.

`./scripts/start.sh` starts the server in the background, on `127.0.0.1:8770`, and waits until it answers. The models load in the background; the status pill in the header shows when they are ready. The log is in `runtime/server.log`. `./scripts/stop.sh` stops the server and deletes its temporary session files.

## 2. V3: Stable Diffusion inpainting (optional)

```sh
./scripts/setup_v3.sh          # shows the licences, asks you to type "yes"
./scripts/setup_v3.sh --yes    # you have read THIRD_PARTY_NOTICES.md and accept the licences
```

This creates `.venv-v3` (about 1.1 GB) and downloads both models (9.08 GB in total), file by file, each checked against [`models/v3.lock.json`](../models/v3.lock.json):

| Model | Presets | Download |
|---|---|---|
| SDXL Inpainting 0.1, fp16 (CreativeML Open RAIL++-M) | HIGH, MAXIMUM | 6.94 GB |
| SD 1.5 Inpainting, fp16 (CreativeML Open RAIL-M) | QUICK | 2.13 GB |

To install only one model, create the environment with the setup script, then manage the models yourself:

```sh
.venv-v3/bin/python -I scripts/download_v3_models.py --accept-license sd15    # QUICK only
.venv-v3/bin/python -I scripts/download_v3_models.py --accept-license sdxl    # HIGH and MAXIMUM only
.venv-v3/bin/python -I scripts/download_v3_models.py --verify                 # check what is installed
```

There is no need to restart the server: the dashboard picks V3 up on the next status check. Remove it with `rm -rf .venv-v3 models/v3 runtime/v3`.

## 3. V4: Apple SHARP (optional, research-only licence)

```sh
./scripts/setup_v4.sh          # prints the Apple ML Research Model License terms, asks you to type "yes"
./scripts/setup_v4.sh --yes    # you have read the licence and accept it
```

This creates `.venv-v4` (about 1.1 GB, with PyTorch 2.15 and Apple ml-sharp at commit `aed6527`) and downloads `sharp_2572gikvuh.pt` (2.81 GB) from Apple's CDN. The download is checked against a pinned size and SHA-256. The run on the test machine took 2 min 49 s.

**The SHARP weights are for non-commercial research use only.** Read [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md#1-models-downloaded-by-the-setup-scripts-not-redistributed) first.

Open `http://127.0.0.1:8770/studio`; no restart is needed. Check the checkpoint at any time with `.venv-v4/bin/python -I scripts/download_v4_model.py --verify`. Remove V4 with `rm -rf .venv-v4 models/v4 runtime/v4`.

## Downloads: what to expect

- **Sources:**
  - `huggingface.co/<repo>/resolve/<pinned commit>/<file>` for Depth Anything V2, LaMa and Stable Diffusion;
  - `ml-site.cdn-apple.com` for SHARP;
  - PyPI and npm for packages;
  - GitHub for ml-sharp.

  No other host is contacted.
- **Progress and resume.** Each file shows its size and progress. An interrupted download is kept as `<file>.part`, and the next run resumes it with an HTTP Range request. Tested: an interrupted LaMa download resumed at 18.9 MB, and an interrupted SHARP download resumed at 349.2 MB.
- **Verification.** A file is moved into place only when its size and SHA-256 match the pin. A corrupted or substituted file is reported as INVALID and downloaded again. A file that already verifies is skipped.
- **Plan first.** Each downloader prints the total size and how much is still missing before it starts.
- **Re-check later:** `.venv/bin/python scripts/download_models.py --verify`, and the `--verify` options shown above.
- **Benchmark candidates.** `.venv/bin/python scripts/download_models.py --candidates` also downloads the alternative depth and LaMa variants that were benchmarked: Core ML fp16, palettized and fp32 depth; ONNX fp16 depth; LaMa fp32 and fp16 weights. They are not needed to run the app.

## Configuration

Everything has a working default; nothing needs a `.env` file.

| Variable | Default | Effect |
|---|---|---|
| `PERSPECTIVE_PORT` | `8770` | Port for `start.sh`. If it is busy, the next free port from 8771 to 8779 is used. |
| `PYTHON` | first Python 3.13 found | Interpreter that the setup scripts use to create the environments |
| `PERSPECTIVE_DEPTH_MODEL` | `depth-anything-v2-small-onnx-fp32` | Another depth model id from `models/manifest.json` (download it with `--candidates`) |
| `PERSPECTIVE_INPAINT_MODEL` | `lama-onnx-512-int8-gronimo` | Another LaMa variant from the manifest |
| `PERSPECTIVE_NO_PRELOAD` | unset | `1` skips loading the models at start-up |
| `PERSPECTIVE_V3_IDLE_S` | `300` | Seconds before an idle V3 worker exits |
| `PERSPECTIVE_V4_IDLE_S` | `180` | Seconds before an idle V4 worker exits |
| `PERSPECTIVE_RUNTIME` | `./runtime` | Where sessions, scenes and exports are written (the tests use a temporary folder) |

Example: `PERSPECTIVE_DEPTH_MODEL=depth-anything-v2-small-coreml-f16 ./scripts/start.sh`.

## Verify the installation

```sh
./.venv/bin/python scripts/healthcheck.py --full   # against the running server: API, models, UI, loopback bind, then one synthetic scene through depth, render and LaMa
./scripts/run_tests.sh                             # unit + integration + frontend
./scripts/run_tests.sh v3                          # after setup_v3.sh
./scripts/run_tests.sh v4                          # after setup_v4.sh
```

On the test machine, `healthcheck.py --full` reported HEALTHY, with depth in 827 ms, LaMa in 920 ms, a server RSS of 898 MB, and the server listening on loopback only.

## Uninstall

Everything lives inside the project folder. Delete the folder, or remove parts of it:

```sh
./scripts/stop.sh
rm -rf .venv .venv-v3 .venv-v4 models/depth models/inpainting models/v3 models/v4 runtime frontend/node_modules frontend/dist
```
