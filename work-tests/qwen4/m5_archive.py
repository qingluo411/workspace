"""Save an independent M5 evidence set. Nothing is moved or hard-linked."""

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path

from m5_report import RUNS, load_json, require

CORE = (
    "counts2",
    "uncut",
    "matched",
    "routes",
    "prefix0",
    "bound0",
    "report0",
    "walk1",
    "gdn-input1",
    "gdn-stock0",
    "gdn-native0",
)
BUILD = ("fixed01", "mask01", "verify-fixed")
REFERENCES = ("R1-T2", "R1-tp-projection-00", "R1-decode-matched")
REPLAYS = (
    "M5-hf-ties-00",
    "M5-route-oracle-00",
    "M5-full-projection-00",
    "M5-fp32-projection-00",
    "M5-fp32-incremental-00",
    "M5-strict-incremental-00",
)
CPU = ("cpu-g", "cpu-sum", "pad-cut", "pad-full", "aligned", "pad-aligned")
INTERRUPTED = (
    "M5d-trace-00",
    "M5d-trace-01",
    "M5d-trace-02",
    "M5d-qsa-split-00",
    "M5d-cross-00",
)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def files(root, final, report):
    base = root.parent
    runs = base / "runs"
    paths = set()

    def add(p):
        if p.is_file():
            paths.add(p)

    def level(p):
        require(p.is_dir(), f"missing evidence directory {p}")
        for f in p.iterdir():
            if f.suffix != ".pyc":
                add(f)

    def run_dir(src):
        path = runs / src
        require(len(list(path.glob("?-??.pt"))) == 64, f"incomplete logits {path}")
        level(path)
        for p in (path / "instrumented/vllm_cl/qwen4").glob("*.py"):
            add(p)

    for d in CORE:
        level(root / d)
        add(root / (d + ".log"))
    for k in (
        "chip*",
        "health0*",
        "local1.*",
        "tail0.*",
        "sim-stock.*",
        "*.smi",
        "verify-fixed.log",
        "moe*.smi",
    ):
        for p in root.glob(k):
            add(p)
    for d in [root / k for k in BUILD] + [base / "native/gdn00"]:
        level(d)
        for f in ("build/dlc_src/libcustom_dlc_perf_lib.so", "binding/qwen4_gdn.so"):
            add(d / f)
        for line in (d / "SHA256SUMS").read_text().splitlines():
            _, name = line.split(maxsplit=1)
            f = d / name
            require(
                f.is_file() and f.resolve().is_relative_to(d),
                f"invalid manifest {name}",
            )
            add(f)
    add(base / "diagnostics/qwen4_diagnostic.so")
    for p in ("fixed00/sim.log", "fixed00/mode", "fixed00/sim.json"):
        add(root / p)
    for d in REFERENCES:
        level(runs / d)
    for d in REPLAYS:
        for k in (
            "decode-diff.json",
            "env",
            "log",
            "args",
            "effective.json",
            "devices",
            "tree",
        ):
            add(runs / d / k)
    for p in (runs / "R1-margin-00").glob("*.routes.pt"):
        add(p)
    add(runs / "R1-margin-00/plan.json")
    for d in INTERRUPTED:
        for k in ("env", "log", "devices", "smi", "args", "ports", "processes"):
            add(runs / d / k)
    cases = RUNS if not final else load_json(root / report / "runs.json")["paths"]
    for src in cases.values():
        run_dir(src)
    if final:
        for d in (*CPU, report, "evidence"):
            level(root / d)
            add(root / (d + ".log"))
        for k in ("tests*.log", "check*.log", "chipltech*.log", "final*.smi"):
            for p in root.glob(k):
                add(p)
    return sorted(paths)


def build(args):
    base = args.root.parent
    dest = args.dest
    if args.stage or not dest.exists():
        dest.mkdir(exist_ok=False, parents=True, mode=0o700)
        (dest / ".partial").write_text(str(args.root))
    require(
        (dest / ".partial").read_text() == str(args.root), "not the same staged study"
    )
    require(not (dest / "SHA256SUMS").exists(), "sealed evidence set")
    manifest = dest / "SHA256SUMS.partial"
    saved = {}
    if manifest.exists():
        saved = {
            name: value
            for value, name in (
                x.split("  ", 1) for x in manifest.read_text().splitlines()
            )
        }
    chosen = files(args.root, not args.stage, args.report)
    with manifest.open("a") as log:
        for index, p in enumerate(chosen):
            loc = p.relative_to(base)
            if p.resolve() != p or "\n" in str(loc) or "\\" in str(loc):
                raise ValueError(f"unsafe evidence path: {p}")
            target = dest / loc
            if str(loc) in saved:
                require(
                    target.is_file()
                    and p.stat().st_size == target.stat().st_size
                    and p.stat().st_mtime_ns <= target.stat().st_mtime_ns,
                    f"staged evidence changed {p}",
                )
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            require(not target.exists(), f"unexpected destination {target}")
            tmp = target.with_name(target.name + ".part")
            shutil.copyfile(p, tmp)
            value = digest(p)
            tmp.rename(target)
            log.write(f"{value}  {loc}\n")
            log.flush()
            if index % 250 == 0:
                print(index, len(chosen), loc, flush=True)
    if not args.stage:
        subprocess.run(
            ["sha256sum", "--quiet", "-c", manifest.name], check=True, cwd=dest
        )
        (dest / ".partial").unlink()
        manifest.rename(dest / "SHA256SUMS")
        print(
            "verified",
            len(chosen),
            sum(p.stat().st_size for p in chosen),
            digest(dest / "SHA256SUMS"),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=lambda s: Path(s).resolve())
    p.add_argument("dest", type=lambda s: Path(s).resolve())
    p.add_argument("--stage", action="store_true")
    p.add_argument("--report", default="report-final")
    build(p.parse_args())
