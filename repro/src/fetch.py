"""Download exactly the files in the recorded manifest. No API credentials required."""

import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = Path(os.environ.get("POSE_MODELS", ROOT / "runs/models")).resolve()


def verify(file, digest):
    if len(digest) == 40:
        value = hashlib.sha1(
            f"blob {file.stat().st_size}\0".encode() + file.read_bytes()
        ).hexdigest()
    else:
        with file.open("rb") as f:
            value = hashlib.file_digest(f, "sha256").hexdigest()
    if value != digest:
        raise ValueError(
            f"Checksum mismatch for {file}. Inspect or move the file and retry."
        )


if __name__ == "__main__":
    for row in json.loads((ROOT / "repro/inputs/weights.json").read_text()):
        dest = MODELS / row["path"]
        if not dest.resolve().is_relative_to(MODELS):
            raise ValueError(row["path"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            part = dest.with_suffix(dest.suffix + ".part")
            subprocess.run(
                [
                    "curl",
                    "--proto",
                    "=https",
                    "--proto-redir",
                    "=https",
                    "-fLsS",
                    "--retry",
                    "3",
                    "-o",
                    str(part),
                    row["url"],
                ],
                check=True,
            )
            verify(part, row["digest"])
            part.replace(dest)
        else:
            verify(dest, row["digest"])
        print("Verified", row["path"], flush=True)
