"""What a candidate's venv holds, read from the installed metadata without importing it.

    VENV/bin/python -I -S inventory.py --lock app/backend/poetry.lock > venv.json

Run with ``-S``: no ``site``, so no ``.pth`` file in the venv runs. Lists every
distribution (name, version, licence, top-level modules, requirements, compiled modules,
entry points), every ``.pth`` file, and which distributions the app's runtime (the ``main``
group of ``poetry.lock``) does not already have.
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import json
import re
import sys
import sysconfig
import tomllib
from pathlib import Path
from typing import Any


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def app_runtime(lock: Path) -> dict[str, str]:
    data = tomllib.loads(lock.read_text())
    out = {}
    for package in data.get("package", []):
        groups = package.get("groups") or [package.get("category", "main")]
        if "main" in groups:
            out[norm(package["name"])] = str(package["version"])
    return out


def licence(meta: Any) -> str:
    for key in ("License-Expression", "License"):
        value = meta.get(key)
        if value and len(value) < 120:
            return str(value)
    classifiers = [c.split(" :: ")[-1] for c in meta.get_all("Classifier") or [] if "License" in c]
    return "; ".join(classifiers) or "unknown"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lock", required=True, type=Path)
    a = p.parse_args()
    site = Path(sysconfig.get_paths()["purelib"])
    runtime = app_runtime(a.lock)
    dists: list[dict[str, Any]] = []
    for dist in md.distributions(path=[str(site)]):
        meta = dist.metadata
        files = [str(f) for f in dist.files or []]
        tops = (dist.read_text("top_level.txt") or "").split()
        if not tops:
            tops = sorted(
                {
                    f.split("/")[0].removesuffix(".py")
                    for f in files
                    if "/" in f or f.endswith(".py")
                }
                - {"..", ""}
            )
            tops = [t for t in tops if not t.endswith((".dist-info", ".data"))]
        name = norm(meta["Name"])
        dists.append(
            {
                "name": name,
                "version": meta["Version"],
                "licence": licence(meta),
                "top_level": tops,
                "requires": meta.get_all("Requires-Dist") or [],
                "compiled_modules": sum(f.endswith(".so") for f in files),
                "files": len(files),
                "entry_points": sorted({f"{e.group}:{e.name}" for e in dist.entry_points}),
                "in_app_runtime": runtime.get(name),
            }
        )
    dists.sort(key=lambda d: str(d["name"]))
    report = {
        "python": sys.version.split()[0],
        "site_packages": str(site),
        "distributions": dists,
        "count": len(dists),
        "not_in_app_runtime": [d["name"] for d in dists if d["in_app_runtime"] is None],
        "other_version_than_app": [
            f"{d['name']} {d['version']} (app {d['in_app_runtime']})"
            for d in dists
            if d["in_app_runtime"] not in (None, d["version"])
        ],
        "app_runtime_count": len(runtime),
        "pth_files": sorted(p.name for p in site.glob("*.pth")),
    }
    json.dump(report, sys.stdout, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
