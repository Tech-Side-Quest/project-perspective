# Troubleshooting

Start with the health check. It works with the server running:

```sh
./.venv/bin/python scripts/healthcheck.py          # quick: API up, models loaded, UI served, bound to 127.0.0.1 only
./.venv/bin/python scripts/healthcheck.py --full   # also runs a synthetic gallery scene through depth, render and LaMa
```

The server log is `runtime/server.log`.

## Setup

**`Python 3.13 not found`**
Install it with `brew install python@3.13`, or point the scripts at an existing interpreter: `PYTHON=/path/to/python3.13 ./scripts/setup.sh`. Other Python versions are untested.

**`npm not found: install Node.js 20+`**
Install Node.js from [nodejs.org](https://nodejs.org) or with `brew install node`, then run `./scripts/setup.sh` again. Finished steps are skipped or quick.

**A download stopped half-way**
Run the same command again. The partial file (`*.part`) is resumed with an HTTP Range request, and files that already verify are skipped.

**`INVALID` or a checksum mismatch**
The file on disk does not match its pinned size and SHA-256. The downloader deletes it and fetches it again. If it keeps failing, something between you and the server is altering the download (a proxy, or a captive portal), or the upstream file has changed. Never skip the check. Open an issue that names the file.

**`--accept-license` / "Not accepted; nothing downloaded"**
V3 and V4 weights are downloaded only after you accept their licences. Read [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md), then run `./scripts/setup_v3.sh` or `./scripts/setup_v4.sh` and type `yes`, or pass `--yes`.

**`git is required to install Apple ml-sharp`**
Install the Xcode command-line tools (`xcode-select --install`) or git from Homebrew.

## Starting the server

**`Port 8770 is in use by another program (left untouched)`**
`start.sh` picks the next free port from 8771 to 8779 and prints the URL. To choose one yourself: `PERSPECTIVE_PORT=8775 ./scripts/start.sh`.

**`Frontend not built`**
Run `(cd frontend && npm ci && npm run build)`.

**`Server did not answer within 30 s`**
Read `runtime/server.log`. The usual causes are a missing model (`./.venv/bin/python scripts/download_models.py --verify`) or a broken `.venv`. In that case delete `.venv` and run `./scripts/setup.sh` again.

**The status pill stays on LOADING MODELS**
The models load in the background after start-up, which usually takes a few seconds. If it changes to ERROR, the reason is in `GET /api/health` and in the log.

**`pid … is not a PERSPECTIVE server (stale pid file)`**
The recorded process is not this project's server, so `stop.sh` leaves it alone. The pid file is removed and nothing else is touched.

## Photos

| Message | Meaning |
|---|---|
| `Unsupported image format (…). Use JPEG, PNG, WebP or HEIC.` | Convert the photo first. RAW files are not supported. |
| `The file is larger than 60 MB.` / `The image has too many pixels.` | The limits are 60 MB and 80 megapixels. Export a smaller JPEG. |
| `The image is too small (minimum 64 px on each side).` | Use a larger image. |
| `estimate depth first` | The session was evicted (at most 3 are kept) or the server was restarted. Load the photo again. |

## V3

**`V3 is not installed: the isolated environment .venv-v3 is missing`**
Run `./scripts/setup_v3.sh`. The Generative Lab shows which models are installed; `.venv-v3/bin/python -I scripts/download_v3_models.py --verify` checks them.

**`a V3 reconstruction is already running …; cancel it or wait`**
One V3 job runs at a time. Cancel the current one in the Generative Lab, or wait for it.

**The job stops with `memory_pressure` or `out_of_memory`**
macOS reported sustained CRITICAL memory pressure (10 s in a row) and the worker was stopped to protect the system. Close other heavy apps (browsers with many tabs, video editors, other ML tools) and try QUICK, or HIGH with one candidate. The first job after a worker start uses the most memory, while the weights load.

**Cancel seems slow**
The worker stops at the next diffusion step, which takes about 10 s with SDXL. If it does not respond within 20 s, the manager terminates its own worker process; the next job starts a new one.

**A result is marked STALE**
You changed the depth, the camera or the mask after the job started. Run it again for the current view.

**The result looks the same as LaMa outside the holes**
That is intended: pixels outside the authorised mask are never changed. To let V3 change more, use the mask editor (REPAIR) or an ADAPTIVE mask, and read the warnings first.

## V4

**The studio says "V4 is not installed"**
Run `./scripts/setup_v4.sh`. Check the checkpoint with `.venv-v4/bin/python -I scripts/download_v4_model.py --verify`.

**`V4 takes exactly one photo`**
The studio builds a scene from one photo. Choose a single image.

**The build is slow, or the Mac stutters during a build**
SHARP peaks at about 12 GB on its own. On a 16 GB Mac, memory pressure reaches CRITICAL and macOS swaps. Close other heavy apps before building. A build that takes much longer than about a minute on an M4 is usually paging.

**Cancel did not stop the build immediately**
A SHARP forward pass cannot be interrupted. The build finishes its pass and the result is discarded; no scene file is kept.

**The browser view is black, or looks different from the export**
The studio needs WebGL2 and WebAssembly, so use a current Chrome; Safari and Firefox are untested. The browser view is a Spark preview, and the exported full-resolution render comes from the reference renderer, so small differences are expected. `?packed=1` switches Spark to its default packed encoding.

**"no EXIF focal length" warning**
The photo has no focal length in its EXIF, so SHARP assumes a 30 mm-equivalent lens. Use the camera's original file if you can. Screenshots and messaging-app copies usually have their EXIF stripped.

## Tests

**The browser test is skipped: `server not running`**
`./scripts/run_tests.sh e2e` runs against the live server. Start it with `./scripts/start.sh`. It also needs Google Chrome; Playwright uses the installed Chrome and downloads no browser.

**V3/V4 test suites fail to start**
They run inside `.venv-v3` and `.venv-v4`. Run the matching setup script first.

## Still stuck?

Open an issue with:
- the output of `scripts/healthcheck.py`;
- the relevant lines of `runtime/server.log`;
- your Mac model, RAM and macOS version.

Use a gallery photo to reproduce the problem. Do not attach personal photos.
