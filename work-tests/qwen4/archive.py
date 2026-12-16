"""Save a self-contained copy of the Dec 16 acceptance evidence without weights."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

WHEELS = ("M11-wheel-incremental-00", "M11-selective-incremental-00")
SERVICES = ("M11-wheel-formal-00", "M9-http-aligned-00")
FULL = (
    *WHEELS,
    "R1-T2",
    "R1-matched",
    "M5-strict-incremental-00",
    "M9-sparse-graph-01",
)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as inp:
        for chunk in iter(lambda: inp.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect(root):
    runs = root / "runs"
    files = set()
    for name in WHEELS:
        run = runs / name
        folder = root / "wheels" / (run / "tree").read_text().strip()
        if (folder / "SHA256SUMS").read_bytes() != (run / "SHA256SUMS").read_bytes():
            raise ValueError(f"wrong package for {name}")
        subprocess.run(
            ["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=folder, check=True
        )
        files.update(p for p in folder.iterdir() if p.is_file())
    for name in (*FULL, "M9-short-eager-00", "M9-short-aligned-00"):
        expected = {
            f"{i}-{j:02}.pt"
            for i in range(4)
            for j in range(16)
            if name in FULL or j % 4 != 3
        }
        if {p.name for p in (runs / name).glob("?-??.pt")} != expected:
            raise ValueError(f"incomplete T2 in {name}")
        files.update((runs / name).glob("?-??.pt"))
    check = json.loads((runs / WHEELS[0] / "package-check.json").read_text())
    if (
        not check["service_matrix_complete"]
        or tuple(r["run"] for r in check["services"]) != SERVICES
    ):
        raise ValueError("service matrix is incomplete")
    for row in check["services"]:
        for name, sha in row["raw_sha256"].items():
            if digest(runs / row["run"] / name) != sha:
                raise ValueError(f"service data changed: {name}")
    inputs = runs / "M1-preflight"
    frozen = {
        k: sha
        for k, _, sha in (
            row.split() for row in (inputs / "input2.log").read_text().splitlines()
        )
    }
    for i in range(4):
        p = inputs / "cases2" / f"T{i}.json"
        if not digest(p) == digest(inputs / "cases3" / p.name) == frozen[p.stem]:
            raise ValueError(f"failed to reproduce T{i}")
        files.add(p)
    # Only the immediate run directory, never scores/, instrumented/ or worktrees.
    for run in runs.iterdir():
        if run.is_dir() and run.name.startswith(("M", "Q", "R1-")):
            files.update(
                p
                for p in run.iterdir()
                if p.is_file()
                and p.name not in {"ports", "processes"}
                and p.suffix not in {".pt", ".o", ".so", ".maps"}
            )
    for glob in (
        "M5-margin-00/margin/*",
        "R1-margin-00/*.pt",
        "M10-local-*/prompt.pt",
        "M11-regression-*.log",
        "cpu-sparse-06.log",
    ):
        files.update(runs.glob(glob))
    native = root / "native" / "gdn00"
    subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=native, check=True)
    files.update(p for p in native.iterdir() if p.is_file())
    files.update(
        native / line.split(maxsplit=1)[1]
        for line in (native / "SHA256SUMS").read_text().splitlines()
    )
    return sorted(files)


def snapshot(root, dest):
    files = collect(root)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    size = 0
    with (dest / "SHA256SUMS.partial").open("x") as out:
        for source in files:
            rel = source.relative_to(root)
            if (
                source.resolve() != source
                or not source.is_file()
                or "\n" in str(rel)
                or "\\" in str(rel)
            ):
                raise ValueError(f"unexpected path {source}")
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            size += target.stat().st_size
            out.write(f"{digest(source)}  {rel}\n")
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "SHA256SUMS.partial"], cwd=dest, check=True
    )
    (dest / "SHA256SUMS.partial").rename(dest / "SHA256SUMS")
    print(len(files), size, digest(dest / "SHA256SUMS"), dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    snapshot(args.root.resolve(), args.dest)
