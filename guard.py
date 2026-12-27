"""Block SF3D runs that would build more than MAX_PER_RUN models."""
import os
import sys
from pathlib import Path

MAX_PER_RUN = 6
EXTS = {".png", ".jpg", ".jpeg", ".webp"}

force = os.environ.get("FORCE_REBUILD", "false").lower() == "true"
pending = [
    p.name for p in sorted(Path("input").iterdir())
    if p.suffix.lower() in EXTS
    and (force or not Path("download", f"{p.stem}_sf3d.glb").exists())
]

if len(pending) > MAX_PER_RUN:
    msg = (f"BLOCKED: {len(pending)} models queued, the limit is {MAX_PER_RUN} per run. "
           "Move extra images out of input/ (back them up first) or turn force_rebuild off.")
    print(f"::error title=Generation limit::{msg}")
    print("Queued: " + ", ".join(pending))
    sys.exit(1)

print(f"Guard OK: {len(pending)} of {MAX_PER_RUN} allowed.")
