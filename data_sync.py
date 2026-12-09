"""
data_sync.py — Pull the pipeline's output from the `data` branch.

The scheduled GitHub Actions jobs no longer commit data/ and pivot_data.db to
main. They publish them to a separate `data` branch instead (see
.github/scripts/data_branch.sh). This module downloads that branch as a
tarball from GitHub and unpacks data/ and pivot_data.db next to this file, so
the dashboard and the data_layer helpers keep reading the same relative paths.

Dashboard: `sync_data()` is called on every rerun and refreshes at most once
per PIVOT_DATA_SYNC_SECONDS (default 120). It returns True when new data
landed, so the caller can clear Streamlit's caches.

Local use:   python data_sync.py           # fetch the latest data once

Environment:
  PIVOT_DATA_SOURCE        "github" (default) or "local" to skip syncing
  PIVOT_DATA_REPO          owner/repo (default LambertAlert/pivot-scanner)
  PIVOT_DATA_BRANCH        branch name (default data)
  PIVOT_DATA_SYNC_SECONDS  minimum seconds between downloads (default 120)
"""

import hashlib
import io
import os
import shutil
import sys
import tarfile
import tempfile
import threading
import time
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("PIVOT_DATA_REPO", "LambertAlert/pivot-scanner")
BRANCH = os.environ.get("PIVOT_DATA_BRANCH", "data")
MIN_INTERVAL = int(os.environ.get("PIVOT_DATA_SYNC_SECONDS", "120"))
STAMP = os.path.join(ROOT, ".data_sync_stamp")

_lock = threading.Lock()
_last_attempt = 0.0


def _tarball_url() -> str:
    return f"https://codeload.github.com/{REPO}/tar.gz/refs/heads/{BRANCH}"


def _read_stamp() -> str:
    try:
        with open(STAMP) as f:
            return f.read().strip()
    except OSError:
        return ""


def _extract(blob: bytes) -> int:
    """Unpack data/ and pivot_data.db from the tarball into ROOT. Returns file count."""
    staged = []
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp, \
            tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            # Strip the "<repo>-<branch>/" prefix GitHub adds.
            parts = m.name.split("/", 1)
            if len(parts) != 2:
                continue
            rel = os.path.normpath(parts[1])
            if rel.startswith("..") or os.path.isabs(rel):
                continue
            if not (rel == "pivot_data.db" or rel.startswith("data" + os.sep)):
                continue
            src = tf.extractfile(m)
            if src is None:
                continue
            tmp_path = os.path.join(tmp, rel)
            os.makedirs(os.path.dirname(tmp_path), exist_ok=True)
            with open(tmp_path, "wb") as out:
                shutil.copyfileobj(src, out)
            staged.append(rel)

        if not staged:
            raise RuntimeError(f"{BRANCH} branch tarball held no data files")

        # Move each file into place atomically, so a reader never sees half a file.
        for rel in staged:
            dest = os.path.join(ROOT, rel)
            os.makedirs(os.path.dirname(dest) or ROOT, exist_ok=True)
            os.replace(os.path.join(tmp, rel), dest)
    return len(staged)


def sync_data(force: bool = False, timeout: float = 20.0) -> bool:
    """Refresh local data from the data branch. True if new data was written."""
    global _last_attempt
    if os.environ.get("PIVOT_DATA_SOURCE", "github").lower() == "local":
        return False
    with _lock:
        now = time.time()
        if not force and now - _last_attempt < MIN_INTERVAL:
            return False
        _last_attempt = now
        try:
            req = urllib.request.Request(_tarball_url(), headers={"User-Agent": "pivot-scanner-data-sync"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                blob = resp.read()
        except Exception as e:  # network trouble: keep serving what we have
            print(f"[data_sync] download failed: {e}", file=sys.stderr)
            return False

        digest = hashlib.sha256(blob).hexdigest()
        if digest == _read_stamp() and os.path.exists(os.path.join(ROOT, "data")):
            return False
        try:
            n = _extract(blob)
        except Exception as e:
            print(f"[data_sync] extract failed: {e}", file=sys.stderr)
            return False
        with open(STAMP, "w") as f:
            f.write(digest)
        print(f"[data_sync] updated {n} files from {REPO}@{BRANCH}", file=sys.stderr)
        return True


if __name__ == "__main__":
    changed = sync_data(force=True)
    print("Data updated." if changed else "Data already current (or download failed; see above).")
