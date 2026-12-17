"""Verify the wheel contents actually used by the launcher, or restore a fresh copy."""

import argparse
import hashlib
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile


def verify(directory, *, unpack=False):
    directory = directory.resolve(strict=True)
    (wheel,) = directory.glob("*.whl")
    expected = {wheel.name, "source.patch", "base", "engine", "tree", "build-env.txt"}
    files = {}
    for line in (directory / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split(None, 1)
        name = name.removeprefix("./")
        path = directory / name
        if (
            name not in expected
            or name in files
            or path.is_symlink()
            or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        ):
            raise ValueError(f"unexpected artifact or bad wheel checksum: {name}")
        files[name] = digest
    if set(files) != expected:
        raise ValueError(f"incomplete manifest: {expected - files.keys()}")
    tree = (directory / "tree").read_text().strip()
    if not re.fullmatch("[0-9a-f]{40}", tree) or tree != directory.name:
        raise ValueError("the wheel directory must match its exported Git tree")
    root = directory / "unpacked"
    with ZipFile(wheel) as archive:
        members = {}
        for info in archive.infolist():
            if info.is_dir():
                continue
            path = Path(info.filename)
            if path.is_absolute() or ".." in path.parts or path in members:
                raise ValueError(f"unexpected wheel member: {path}")
            members[path] = info
        if not members or Path("vllm_cl/__init__.py") not in members:
            raise ValueError("missing plugin in wheel")
        if unpack:
            if root.exists() or root.is_symlink():
                raise FileExistsError(root)
            with TemporaryDirectory(dir=directory) as temp:
                archive.extractall(temp, members=members.values())
                Path(temp).rename(root)
        if root.is_symlink() or not root.is_dir():
            raise ValueError(f"missing private wheel directory: {root}")
        actual = set()
        for path in root.rglob("*"):
            if path.is_symlink():
                raise ValueError(f"symlink in private wheel: {path}")
            if path.is_file():
                actual.add(path.relative_to(root))
        if actual != members.keys():
            raise ValueError(f"unpacked wheel files differ: {actual ^ members.keys()}")
        for path, info in members.items():
            if (root / path).read_bytes() != archive.read(info):
                raise ValueError(f"modified unpacked file: {path}")
    return tree, len(members)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--unpack", action="store_true", help="restore into a new unpacked directory"
    )
    args = parser.parse_args()
    print("verified wheel", *verify(args.directory, unpack=args.unpack))
