"""Timestamped result files: <name>_<YYYYmmdd_HHMMSS>.<ext>; readers use the newest one."""
from __future__ import annotations

import glob
import os
import re
import time


def stamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def path(out_dir: str, base: str, ts: str, ext: str = "csv") -> str:
    return os.path.join(out_dir, f"{base}_{ts}.{ext}")


def latest(out_dir: str, base: str, ext: str = "csv"):
    """Newest <base>_<timestamp>.<ext> in out_dir (or the old un-stamped <base>.<ext>), else None."""
    pat = re.compile(re.escape(base) + r"_\d{8}_\d{6}\." + re.escape(ext) + r"$")
    found = sorted(f for f in glob.glob(os.path.join(out_dir, f"{base}_*.{ext}")) if pat.search(os.path.basename(f)))
    if found:
        return found[-1]
    old = os.path.join(out_dir, f"{base}.{ext}")
    return old if os.path.exists(old) else None
