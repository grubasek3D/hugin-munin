"""Local half of ``scripts/fetch-orchestration-probe.sh`` and of ``run.sh``'s wheel check.

Reads only local files (pip's resolution reports, PyPI's JSON saved by curl, the wheels as
zip archives) and never runs anything from them; run it with ``python3.12 -I``. Every
network call is in the bash script, where a reviewer reads it.

    fetchlist.py constraints LOCK                 # the shared pins from poetry.lock
    fetchlist.py plan REPORT CANDIDATE            # pip's report -> one TSV line per file
    fetchlist.py pins PINS_DIR JSON_DIR           # top-level pins against the index
    fetchlist.py assemble WORK REPO STAMP         # lock.json and list.txt, from WORK
    fetchlist.py verify LOCK_JSON CANDIDATE DIR OUT_REQUIREMENTS
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import tomllib
import zipfile
from datetime import UTC, datetime
from email.parser import HeaderParser
from pathlib import Path
from typing import Any, Final

INDEX: Final = "https://pypi.org/simple"
FILES_HOST: Final = "https://files.pythonhosted.org/packages/"
CANDIDATES: Final = ("plain", "burr", "llamaindex", "langgraph", "langchain")
# Shared with the app, taken at the app's locked version (poetry.lock), so the probe runs
# the app's psycopg and pydantic. Everything else resolves to the newest release that fits.
SHARED: Final = (
    "psycopg", "psycopg-binary", "pydantic", "pydantic-core", "typing-extensions",
    "annotated-types", "typing-inspection",
)  # fmt: skip
SHA256: Final = re.compile(r"^[0-9a-f]{64}$")
YOUNG_DAYS: Final = 14


class FetchError(Exception):
    pass


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def lock_versions(lock: Path) -> dict[str, str]:
    data = tomllib.loads(lock.read_text())
    return {norm(p["name"]): str(p["version"]) for p in data.get("package", [])}


def cmd_constraints(a: argparse.Namespace) -> int:
    versions = lock_versions(a.lock)
    for name in SHARED:
        if name not in versions:
            raise FetchError(f"{name} is not in {a.lock}")
        print(f"{name}=={versions[name]}")
    return 0


def cmd_plan(a: argparse.Namespace) -> int:
    report = json.loads(a.report.read_text())
    writer = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
    for item in report.get("install", []):
        meta, info = item["metadata"], item["download_info"]
        url = str(info["url"])
        archive = info.get("archive_info") or {}
        digest = (archive.get("hashes") or {}).get("sha256") or ""
        if not digest and str(archive.get("hash", "")).startswith("sha256="):
            digest = archive["hash"].split("=", 1)[1]
        filename = url.rsplit("/", 1)[-1].split("#", 1)[0]
        if not url.startswith(FILES_HOST):
            raise FetchError(f"{filename}: not from {FILES_HOST}: {url}")
        if not filename.endswith(".whl"):
            raise FetchError(f"{filename}: not a wheel (an sdist would run build code)")
        if not SHA256.match(digest):
            raise FetchError(f"{filename}: the index gave no SHA-256")
        writer.writerow([norm(meta["name"]), meta["version"], filename, digest, url, a.candidate])
    return 0


def _days(iso: str, now: datetime) -> float:
    when = datetime.fromisoformat(iso.replace("Z", "+00:00"))
    return (now - when).total_seconds() / 86400


def cmd_pins(a: argparse.Namespace) -> int:
    now = datetime.now(UTC)
    status = 0
    seen: set[str] = set()
    for pins in sorted(a.pins_dir.glob("*.txt")):
        for raw in pins.read_text().splitlines():
            line = raw.split("#", 1)[0].strip()
            if "==" not in line or line in seen:
                continue
            seen.add(line)
            name, version = (s.strip() for s in line.split("==", 1))
            data = json.loads((a.json_dir / f"{norm(name)}.json").read_text())
            latest = data["info"]["version"]
            files = data.get("releases", {}).get(version)
            if not files:
                print(f"{name} {version}: NOT ON THE INDEX (latest {latest}); fix the pin")
                status = 1
                continue
            uploaded = min(f["upload_time_iso_8601"] for f in files)
            yanked = any(f.get("yanked") for f in files)
            age = _days(uploaded, now)
            note = f" (only {age:.1f} days old)" if age < YOUNG_DAYS else ""
            latest_files = data.get("releases", {}).get(latest) or [{}]
            latest_up = min(f.get("upload_time_iso_8601", "?") for f in latest_files)
            print(
                f"{name} {version}: uploaded {uploaded}{note};"
                f" index's latest {latest} ({latest_up})" + ("; YANKED" if yanked else "")
            )
            if yanked:
                status = 1
    return status


def inspect_wheel(path: Path) -> dict[str, Any]:
    """What a reviewer wants to know of a wheel, from the archive alone."""
    review: dict[str, Any] = {"pth": [], "scripts": [], "entry_points": [], "compiled": 0}
    with zipfile.ZipFile(path) as wheel:
        names = wheel.namelist()
        review["files"] = len(names)
        review["unpacked_bytes"] = sum(i.file_size for i in wheel.infolist())
        review["pth"] = [n for n in names if n.endswith(".pth")]
        review["scripts"] = [n for n in names if re.match(r"[^/]+\.data/scripts/", n)]
        review["compiled"] = sum(n.endswith((".so", ".pyd")) for n in names)
        info = [n for n in names if re.match(r"^[^/]+\.dist-info/", n)]
        meta_name = next((n for n in info if n.endswith("/METADATA")), None)
        if meta_name:
            meta = HeaderParser().parsestr(wheel.read(meta_name).decode("utf-8", "replace"))
            review["licence"] = (meta.get("License-Expression") or meta.get("License") or "")[:80]
            if not review["licence"]:
                review["licence"] = "; ".join(
                    c.split(" :: ")[-1] for c in meta.get_all("Classifier") or [] if "License" in c
                )
            review["requires"] = [
                r for r in meta.get_all("Requires-Dist") or [] if "extra ==" not in r
            ]
        ep_name = next((n for n in info if n.endswith("/entry_points.txt")), None)
        if ep_name:
            group = ""
            for raw in wheel.read(ep_name).decode("utf-8", "replace").splitlines():
                line = raw.strip()
                if line.startswith("[") and line.endswith("]"):
                    group = line[1:-1]
                elif "=" in line:
                    review["entry_points"].append(f"{group}:{line.split('=', 1)[0].strip()}")
        record_name = next((n for n in info if n.endswith("/RECORD")), None)
        review["record_ok"] = _check_record(wheel, record_name) if record_name else False
    return review


def _check_record(wheel: zipfile.ZipFile, record_name: str) -> bool:
    import base64  # noqa: PLC0415

    rows = csv.reader(wheel.read(record_name).decode("utf-8").splitlines())
    for row in rows:
        if len(row) < 2 or not row[1]:
            continue
        algo, _, expected = row[1].partition("=")
        if algo != "sha256":
            return False
        actual = base64.urlsafe_b64encode(hashlib.sha256(wheel.read(row[0])).digest()).rstrip(b"=")
        if actual.decode() != expected:
            return False
    return True


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_assemble(a: argparse.Namespace) -> int:
    work, repo = a.work, a.repo
    rows = list(csv.reader((work / "files.tsv").read_text().splitlines(), delimiter="\t"))
    files: dict[str, dict[str, Any]] = {}
    for name, version, filename, digest, url, candidate in rows:
        entry = files.setdefault(filename, {
            "name": name, "version": version, "filename": filename, "sha256": digest,
            "url": url, "index_url": f"{INDEX}/{name}/", "candidates": [],
        })  # fmt: skip
        if entry["sha256"] != digest:
            raise FetchError(f"{filename}: two resolutions gave two hashes")
        entry["candidates"].append(candidate)
    app_lock = lock_versions(repo / "app/backend/poetry.lock")
    app_set = repo / "vendor/wheels"
    for entry in files.values():
        meta = json.loads((work / "json" / f"{entry['name']}-{entry['version']}.json").read_text())
        match = next((u for u in meta.get("urls", []) if u["filename"] == entry["filename"]), None)
        if match is None:
            raise FetchError(f"{entry['filename']}: not in the index's JSON for this release")
        if match["digests"]["sha256"] != entry["sha256"]:
            raise FetchError(f"{entry['filename']}: the JSON API and the simple index disagree")
        entry.update(
            bytes=match.get("size"),
            uploaded=match.get("upload_time_iso_8601"),
            yanked=bool(match.get("yanked")),
            requires_python=match.get("requires_python"),
        )
        local = app_set / entry["filename"]
        if local.exists() and sha256_of(local) == entry["sha256"]:
            entry["app_set"] = "same file"
        elif entry["name"] in app_lock:
            entry["app_set"] = f"app locks {app_lock[entry['name']]}"
        else:
            entry["app_set"] = "-"
        if not a.resolve_only:
            downloaded = work / "dl" / entry["filename"]
            if sha256_of(downloaded) != entry["sha256"]:
                raise FetchError(f"{entry['filename']}: the download's SHA-256 is wrong")
            entry["review"] = inspect_wheel(downloaded)
    ordered = sorted(files.values(), key=lambda e: (e["name"], e["filename"]))
    by_candidate = {
        c: sorted(e["filename"] for e in ordered if c in e["candidates"]) for c in CANDIDATES
    }
    lock = {
        "stamp": a.stamp,
        "python": (work / "python-version").read_text().strip(),
        "pip": (work / "pip-version").read_text().strip(),
        "index": INDEX,
        "constraints": (work / "constraints.txt").read_text().split(),
        "pins": {
            c: (repo / f"research/orchestration-probe/pins/{c}.txt").read_text().split("\n")
            for c in CANDIDATES
        },
        "files": ordered,
        "candidates": by_candidate,
    }
    lines = [
        f"# Orchestration probe downloads, scripts/fetch-orchestration-probe.sh, {a.stamp} (UTC)",
        "",
        f"Python {lock['python']}; resolver {lock['pip']}; index {INDEX}; wheels only.",
        "Constraints (app/backend/poetry.lock): " + ", ".join(lock["constraints"]),
        "",
        "## Top-level pins against the index",
        (work / "pins.txt").read_text().rstrip(),
        "",
        "## Per candidate",
    ]
    for c in CANDIDATES:
        mine = [e for e in ordered if c in e["candidates"]]
        size = sum(e.get("bytes") or 0 for e in mine)
        new = [f"{e['name']} {e['version']}" for e in mine if e["app_set"] != "same file"]
        lines.append(f"{c}: {len(mine)} files, {size:,} bytes; not the app's own file: {len(new)}"
                     + (f" ({', '.join(new)})" if new else ""))  # fmt: skip
    total = sum(e.get("bytes") or 0 for e in ordered)
    lines += ["", f"## Files ({len(ordered)} distinct, {total:,} bytes)"]
    for e in ordered:
        lines += [
            f"{e['name']} {e['version']}  {e['filename']}",
            f"  sha256 {e['sha256']}  {e.get('bytes')} bytes  uploaded {e.get('uploaded')}"
            f"  yanked {'YES' if e.get('yanked') else 'no'}",
            f"  file  {e['url']}",
            f"  index {e['index_url']}",
            f"  for {', '.join(e['candidates'])}; app offline set: {e['app_set']}",
        ]
        if "review" in e:
            r = e["review"]
            lines.append(
                f"  review: licence {r.get('licence') or '?'}; compiled {r['compiled']};"
                f" .pth {r['pth'] or 'none'}; scripts {r['scripts'] or 'none'};"
                f" entry points {r['entry_points'] or 'none'};"
                f" RECORD {'ok' if r['record_ok'] else 'NOT OK'}"
            )
    flags = [e["filename"] for e in ordered if e.get("review", {}).get("pth") or e.get("yanked")]
    lines += ["", "## Review flags", f".pth files or yanked releases: {flags or 'none'}"]
    (work / "lock.json").write_text(json.dumps(lock, indent=1))
    (work / "list.txt").write_text("\n".join(lines) + "\n")
    for c in CANDIDATES:
        reqs = [
            f"{e['name']}=={e['version']} --hash=sha256:{e['sha256']}"
            for e in ordered
            if c in e["candidates"]
        ]
        (work / f"requirements-{c}.txt").write_text("\n".join(reqs) + "\n")
    return 0


def cmd_verify(a: argparse.Namespace) -> int:
    lock = json.loads(a.lock.read_text())
    wanted = {e["filename"]: e for e in lock["files"] if a.candidate in e["candidates"]}
    present = {p.name for p in a.dir.glob("*.whl")}
    if missing := sorted(set(wanted) - present):
        raise FetchError(f"{a.candidate}: missing wheels: {', '.join(missing)}")
    if extra := sorted(present - set(wanted)):
        raise FetchError(f"{a.candidate}: wheels not in the list: {', '.join(extra)}")
    for filename, e in wanted.items():
        if sha256_of(a.dir / filename) != e["sha256"]:
            raise FetchError(f"{filename}: its SHA-256 is not the one in the list")
    reqs = [f"{e['name']}=={e['version']} --hash=sha256:{e['sha256']}" for e in wanted.values()]
    a.out.write_text("\n".join(sorted(reqs)) + "\n")
    print(f"{a.candidate}: {len(wanted)} wheels match the list")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("constraints")
    s.add_argument("lock", type=Path)
    s = sub.add_parser("plan")
    s.add_argument("report", type=Path)
    s.add_argument("candidate", choices=CANDIDATES)
    s = sub.add_parser("pins")
    s.add_argument("pins_dir", type=Path)
    s.add_argument("json_dir", type=Path)
    s = sub.add_parser("assemble")
    s.add_argument("work", type=Path)
    s.add_argument("repo", type=Path)
    s.add_argument("stamp")
    s.add_argument("--resolve-only", action="store_true")
    s = sub.add_parser("verify")
    s.add_argument("lock", type=Path)
    s.add_argument("candidate", choices=CANDIDATES)
    s.add_argument("dir", type=Path)
    s.add_argument("out", type=Path)
    a = p.parse_args()
    handlers = {"constraints": cmd_constraints, "plan": cmd_plan, "pins": cmd_pins,
                "assemble": cmd_assemble, "verify": cmd_verify}  # fmt: skip
    try:
        return handlers[a.command](a)
    except FetchError as exc:
        print(f"fetchlist.py: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
