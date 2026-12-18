# Security policy

## Reporting a vulnerability

Please report vulnerabilities **privately**, through GitHub's private vulnerability reporting: open the repository's **Security** tab and choose **Report a vulnerability**. Do not open a public issue.

Please include the affected version or commit, the steps to reproduce, and the impact you expect. You should get a first response within 7 days. This is a hobby project, so fixes are best-effort.

## Supported versions

Only the latest release on `main` is supported.

## Security model

PERSPECTIVE is a **single-user, local application**. It is designed to run on your own Mac and be reached only from that Mac.

- **Network.** The server binds to `127.0.0.1`. It rejects requests whose `Host` header is not local (DNS-rebinding protection) and sends a strict Content-Security-Policy that allows only same-origin resources. The policy also allows `wasm-unsafe-eval` and blob workers, which the Spark Gaussian renderer needs.
- **Files.**
  - Only photos you upload are read.
  - Uploads are bounded by bytes (60 MB) and by decoded pixel count (80 MP).
  - File-serving routes use allow-lists and are tested against path traversal.
  - Session files are deleted on Clear, on `./scripts/stop.sh` and at start-up.
- **Processes.**
  - The V3 and V4 workers are child processes of the server. They are started without the parent's Python environment variables, speak JSON lines over stdin/stdout and listen on no port.
  - `stop.sh` stops only the process recorded in `runtime/server.pid`, and only after checking that it is this project's server.
- **Supply chain.**
  - Model files are pinned to exact revisions and verified by size and SHA-256 before use.
  - The app's direct Python dependencies are pinned to exact versions, and the V3 and V4 environments are fully frozen, with ml-sharp at an exact git commit. npm dependencies are locked in `package-lock.json`.
  - PyTorch checkpoints are loaded with `weights_only=True`.
- **Secrets.** None are needed: no API keys, tokens or accounts.

**Out of scope:** exposing the server on a network interface (for example by editing `--host`), running untrusted model files, and modified copies of the setup scripts. Do not expose this server to other machines.
