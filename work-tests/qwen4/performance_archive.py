"""Archive selected local performance runs with their actual wheels and TYD kernels."""

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

from archive import digest
from verify_wheel import verify as verify_wheel


def verify_manifest(folder, manifest="SHA256SUMS"):
    listed = set()
    for line in (folder / manifest).read_text().splitlines():
        sha, name = line.split(None, 1)
        path = folder / name
        if (
            not re.fullmatch("[0-9a-f]{64}", sha)
            or path.resolve() != path
            or not path.is_relative_to(folder)
            or path in listed
            or digest(path) != sha
        ):
            raise ValueError(f"invalid artifact or checksum in {folder}: {name}")
        listed.add(path)
    if not listed:
        raise ValueError(f"empty manifest in {folder}")
    return listed


def collect(root, names, probes=()):
    runs = root / "runs"
    files = {runs / "R1-retrieval/cases.json", runs / "M1-preflight/input2.log"}
    files.update(runs / f"M1-preflight/cases2/T{i}.json" for i in range(4))
    artifacts = set()
    entries = {}
    for name in names:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in entries:
            raise ValueError(f"bad or duplicate run name {name}")
        run = runs / name
        tree = (run / "tree").read_text().strip()
        if not re.fullmatch("[0-9a-f]{40}", tree):
            raise ValueError(f"invalid tree {name}")
        env = dict(
            line.split("=", 1)
            for line in (run / "env").read_text().splitlines()
            if "=" in line
        )
        if env.get("Q_MEDIA_HTTP"):
            files.update(
                runs / "M10-fixtures-00" / f
                for f in ("red.png", "blue.png", "green.avi")
            )
        if env.get("Q_QUALIFY") == "1":
            files.update(
                runs / "R1-T2" / f"{i // 16}-{i % 16:02}.json" for i in range(64)
            )
        entries[name] = {
            "tree": tree,
            "devices": (run / "devices").read_text().strip(),
            "source_sha256": digest(run / "source.patch"),
        }
        for key, manifest in (
            ("Q_WHEEL", "SHA256SUMS"),
            ("Q_NATIVE_PERF", "perf.sha256"),
            ("Q_NATIVE_HC", "hc.sha256"),
        ):
            if not env.get(key):
                continue
            directory = Path(env[key]).resolve()
            if (
                not directory.is_relative_to(root)
                or (run / manifest).read_bytes()
                != (directory / "SHA256SUMS").read_bytes()
            ):
                raise ValueError(f"{name} artifact mismatch for {key}")
            if key == "Q_WHEEL" and (
                directory.name != tree
                or digest(directory / "source.patch") != entries[name]["source_sha256"]
            ):
                raise ValueError(f"{name} wheel and patch differ")
            if key == "Q_WHEEL" and directory not in artifacts:
                verify_wheel(directory)
            artifacts.add(directory)
            entries[name][key] = str(directory.relative_to(root))
        files.update(
            f
            for f in run.iterdir()
            if f.is_file()
            and f.name not in ("ports", "processes")
            and f.suffix not in (".pt", ".so", ".o", ".maps")
        )
        files.update(
            f
            for f in (run / "rollback").glob("*")
            if f.is_file() and f.suffix in (".json", ".jsonl", ".pt", ".logits")
        )
        if (run / "code.sha256").is_file():
            verify_manifest(run, "code.sha256")
    for name in probes:
        # Older, standalone device probes recorded selected scripts and the
        # card snapshot, but did not record a resolved runtime environment.
        # Keep them separate from wheel runs and do not infer missing fields.
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name in entries:
            raise ValueError(f"bad or duplicate probe name {name}")
        run = runs / name
        if not (run / "smi").is_file() or not (run / "log").is_file():
            raise ValueError(f"incomplete probe {name}")
        if (run / "env").exists() or (run / "devices").exists():
            raise ValueError(f"use the full run manifest for {name}")
        meta = {"kind": "standalone-probe", "devices": None, "environment": None}
        if (run / "code.sha256").exists():
            verify_manifest(run, "code.sha256")
            meta["code_sha256"] = digest(run / "code.sha256")
        if (run / "tree").is_file():
            tree = (run / "tree").read_text().strip()
            if not re.fullmatch("[0-9a-f]{40}", tree):
                raise ValueError(f"invalid probe tree {name}")
            meta.update(tree=tree, source_sha256=digest(run / "source.patch"))
        entries[name] = meta
        files.update(
            f
            for f in run.iterdir()
            if f.is_file()
            and (
                f.name
                in (
                    "log",
                    "smi",
                    "code.sha256",
                    "tree",
                    "base",
                    "engine",
                    "source.patch",
                )
                or f.suffix in (".py", ".json", ".jsonl")
            )
        )
    for directory in artifacts:
        files.update(verify_manifest(directory))
        files.update(
            f
            for f in directory.iterdir()
            if f.is_file()
            and f.name not in ("ports", "processes")
            and f.suffix not in (".pt", ".maps")
        )
    return sorted(files), entries


def save(root, dest, names, probes=()):
    files, entries = collect(root, names, probes)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    index = dest / "runs.json"
    index.write_text(json.dumps(entries, indent=2) + "\n")
    with (dest / "SHA256SUMS.partial").open("x") as out:
        print(digest(index), " runs.json", file=out)
        for source in files:
            rel = source.relative_to(root)
            if (
                source.resolve() != source
                or not source.is_file()
                or any(c in str(rel) for c in ("\n", "\\"))
            ):
                raise ValueError(f"invalid evidence path {source}")
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            print(digest(source), " " + str(rel), file=out)
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "SHA256SUMS.partial"], cwd=dest, check=True
    )
    (dest / "SHA256SUMS.partial").rename(dest / "SHA256SUMS")
    print(
        len(entries), "runs", len(files) + 1, "files", digest(dest / "SHA256SUMS"), dest
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--probe", action="append", default=[])
    args = parser.parse_args()
    save(args.root.resolve(), args.dest, args.runs, args.probe)
