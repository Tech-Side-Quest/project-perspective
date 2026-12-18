"""Resumable, checksum-verified HTTPS download (standard library only; used by the download scripts).

* Bytes go to `<dest>.part` first. If a `.part` file exists, the download resumes with an HTTP Range request;
  servers that ignore Range restart cleanly from zero.
* Progress (MB done / total, MB/s) is printed to the terminal.
* The finished file is checked against the pinned size and SHA-256 before it is moved into place. A mismatch
  deletes the file and raises: nothing unverified is ever left under its final name.
* No credentials, cookies or tokens are sent. No remote code is executed.
"""
from __future__ import annotations

import hashlib
import time
import urllib.error
import urllib.request
from pathlib import Path

CHUNK = 1 << 20
UA = {"User-Agent": "project-perspective-setup"}


class DownloadError(RuntimeError):
    pass


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def is_valid(path: Path, size: int | None, digest: str | None) -> bool:
    if not path.is_file():
        return False
    if size is not None and path.stat().st_size != size:
        return False
    return digest is None or sha256(path) == digest


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1000
    return f"{n:.1f} GB"


def fetch(url: str, dest: Path, size: int | None = None, digest: str | None = None, label: str | None = None,
          retries: int = 3) -> None:
    """Download url to dest (resuming a previous partial download) and verify it."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    label = label or dest.name
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if size is not None and have > size:
            part.unlink()
            have = 0
        headers = dict(UA)
        if have and (size is None or have < size):
            headers["Range"] = f"bytes={have}-"
        try:
            if size is None or have < size:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=60) as r:
                    resumed = r.status == 206
                    if have and not resumed:
                        have = 0                              # server ignored Range: start again
                    total = size or (have + int(r.headers.get("Content-Length") or 0)) or None
                    if have:
                        print(f"    resuming {label} at {human(have)}")
                    with open(part, "ab" if resumed else "wb") as out:
                        done, t0, last = have, time.time(), 0.0
                        while True:
                            block = r.read(CHUNK)
                            if not block:
                                break
                            out.write(block)
                            done += len(block)
                            now = time.time()
                            if now - last > 0.5 or (total and done == total):
                                last = now
                                rate = (done - have) / 1e6 / max(now - t0, 1e-6)
                                tot = f" / {human(total)}" if total else ""
                                pct = f" {100 * done / total:5.1f} %" if total else ""
                                print(f"\r    {label}: {human(done)}{tot}{pct}  ({rate:.1f} MB/s)   ", end="", flush=True)
                    print()
            if size is not None and part.stat().st_size != size:
                raise DownloadError(f"{label}: got {part.stat().st_size} bytes, expected {size} (partial file kept; run again to resume)")
            if digest is not None:
                got = sha256(part)
                if got != digest:
                    part.unlink()
                    raise DownloadError(f"{label}: SHA-256 mismatch (expected {digest[:12]}..., got {got[:12]}...); file deleted")
            part.replace(dest)
            return
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            if isinstance(e, DownloadError) or attempt == retries:
                raise DownloadError(f"{label}: {type(e).__name__}: {e} (partial file kept; run again to resume)") from e
            print(f"\n    {label}: {type(e).__name__}: {e}; retrying ({attempt}/{retries - 1})")
            time.sleep(2 * attempt)
