"""Small, dependency-light utilities shared by the standalone server scripts."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "noetc-ne1211-speed-shapes-branch512-v1"
DEFAULT_NU = 1.2
DEFAULT_R_NO = 0.3  # Simulation setting aligned with NEV3.
DEFAULT_THRESHOLD_FILE = Path(__file__).resolve().parent/"configs/experiment.json"


def load_trigger_config(r_no=None, path=None):
    """NE threshold is exactly nu*R_NO, without an energy conversion factor."""
    path = Path(path) if path is not None else DEFAULT_THRESHOLD_FILE
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("schema") != SCHEMA or result.get("trigger") != "ne":
        raise ValueError("Use the NE/Ref10 trigger configuration for the current schema")
    if r_no is not None:
        result.update(R_NO=positive(r_no), source="explicit_R_NO_override")
    result["nu"] = positive(result["nu"])
    result["R_NO"] = positive(result["R_NO"])
    result["threshold_gain"] = result["nu"]*result["R_NO"]
    result["continuous_theorem_certified"] = False
    result["loaded_from"] = str(path.resolve())
    return result


def jsonable(obj):
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(type(obj).__name__)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=jsonable, allow_nan=False)
        f.write("\n")
        temp = f.name
    os.replace(temp, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def new_directory(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def save_csv(path, rows):
    rows = list(rows)
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields)
        writer.writeheader()
        writer.writerows(rows)


def provenance(args=None):
    sources = {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    return dict(schema=SCHEMA, utc=datetime.now(timezone.utc).isoformat(),
                python=sys.version, platform=platform.platform(), argv=sys.argv,
                arguments=vars(args) if args is not None else {}, source_sha256=sources)


def positive(value):
    value = float(value)
    if not (0 < value < float("inf")):
        raise ValueError("Expected a finite positive value")
    return value


def timed_gain(provider, profile):
    """End-to-end gain preparation, including encoding, transfers and caches."""
    sync = getattr(provider, "synchronize", lambda: None)
    sync()
    start = time.perf_counter()
    gain = provider(profile)
    sync()
    return gain, time.perf_counter()-start


def timed_kernel(provider, profile):
    """Synchronized parameter-profile -> four usable CPU kernel arrays only.

    Excludes Gain construction, feedback weights and Volterra monitoring matrices.
    Includes NO encoding/transfers/decoding and its configured boundary projection.
    """
    sync = getattr(provider, "synchronize", lambda: None)
    sync()
    start = time.perf_counter()
    kernels = provider.kernel(profile)
    sync()
    return kernels, time.perf_counter()-start
