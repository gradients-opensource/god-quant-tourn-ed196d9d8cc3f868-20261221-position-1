"""quant_manifest.json: written last, atomically, listing exactly the files that are uploaded and their sizes.

The trainer uploads only what the manifest lists and deletes everything else, so a candidate is published by
writing its files first and the manifest last. Swapping in a better candidate rewrites the manifest atomically
before the old files are deleted, so a kill at any moment leaves a valid output in place.
"""

import json
import os
from pathlib import Path

MANIFEST_NAME = "quant_manifest.json"


def write_manifest(output_dir: Path, task_id: str, track: str, files: list[str], stage: str = "trained") -> dict:
    """stage: "v0" for the first quick candidate (RTN / lossless fallback), "trained" for every later one; recorded in
    the keeper's ledger (quantkit_c72.cli), which decides on a crash whether a relaunch can still gain anything."""
    entries = []
    for name in files:
        path = output_dir / name
        if not path.is_file() or path.is_symlink():
            raise FileNotFoundError(f"manifest entry {name} is not a regular file")
        entries.append({"name": name, "bytes": path.stat().st_size})
    manifest = {"version": 1, "task_id": task_id, "track": track, "files": entries}
    tmp = output_dir / (MANIFEST_NAME + ".tmp")
    tmp.write_text(json.dumps(manifest, separators=(",", ":")))
    os.chmod(tmp, 0o644)
    os.replace(tmp, output_dir / MANIFEST_NAME)
    note_stage(stage)
    return manifest


def note_stage(stage: str) -> None:
    """Record what is published now in the keeper's ledger (SN56_LEDGER; nothing when unset)."""
    path = os.environ.get("SN56_LEDGER")
    if not path:
        return
    try:
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"stage": stage}, f)
        os.replace(tmp, path)
    except OSError:
        pass


def ledger_stage() -> str | None:
    path = os.environ.get("SN56_LEDGER")
    try:
        with open(path) as f:
            return json.load(f).get("stage")
    except (OSError, TypeError, ValueError):
        return None


def valid_output(output_dir: Path) -> bool:
    """A manifest that parses and lists only regular files of exactly the listed sizes."""
    try:
        m = read_manifest(Path(output_dir))
        if not m or not m.get("files"):
            return False
        for e in m["files"]:
            p = Path(output_dir) / e["name"]
            if not p.is_file() or p.is_symlink() or p.stat().st_size != int(e["bytes"]):
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def read_manifest(output_dir: Path) -> dict | None:
    path = output_dir / MANIFEST_NAME
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def total_bytes(output_dir: Path) -> int:
    m = read_manifest(output_dir)
    if m is None:
        return 0
    return sum(e["bytes"] for e in m["files"]) + (output_dir / MANIFEST_NAME).stat().st_size
