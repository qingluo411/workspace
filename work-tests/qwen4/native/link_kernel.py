"""Relink verified baseline XYS images with an isolated Qwen4 kernel."""

import ctypes as ct
import hashlib
import shlex
import subprocess
import sys
from pathlib import Path


class Entry(ct.Structure):
    _fields_ = [
        ("name", ct.c_char_p),
        ("aliases", ct.POINTER(ct.c_char_p)),
        ("start0", ct.c_void_p),
        ("end0", ct.c_void_p),
        ("start1", ct.c_void_p),
        ("end1", ct.c_void_p),
        ("core", ct.c_int),
        ("maxdim", ct.c_int),
    ]


def inspect(path):
    lib = ct.CDLL(str(path))

    def field(name):
        return ct.c_int.in_dll(lib, name).value

    assert (field("TargetArch"), field("KernelVersion"), field("RTABIVersion")) == (
        2,
        2,
        4 << 16,
    )
    n = field("KernelCount")
    assert 0 < n < 10000
    rows = (Entry * n).in_dll(lib, "KernelList")
    table = {}
    for entry in rows:
        pair = []
        for start, end in [(entry.start0, entry.end0), (entry.start1, entry.end1)]:
            if start is None and end is None:
                pair.append(None)
            else:
                assert 0 < end - start < 16 * 1024**2
                pair.append(
                    hashlib.sha256(ct.string_at(start, end - start)).hexdigest()
                )
        key = entry.name.decode()
        assert key not in table
        aliases = []
        if entry.aliases:
            for i in range(1024):
                if not entry.aliases[i]:
                    break
                aliases.append(entry.aliases[i].decode())
        table[key] = (pair, entry.core, entry.maxdim, aliases)
    return table


def link(build, stock, mode="gdn"):
    if mode not in ("fixed-moe", "gdn"):
        raise ValueError(mode)
    name = "qwen4_gdn128" if mode == "gdn" else "vllm_fused_moe_bf16_index_shuffle"
    entry = "dlc_src/CMakeFiles/custom_dlc_perf_lib.dir/entry_points.cpp.o"
    cmd = subprocess.check_output(
        ["ninja", "-t", "commands", entry], cwd=build, text=True
    ).splitlines()[-1]
    assert cmd.startswith("/usr/bin/c++ ") and "entry_points.cpp" in cmd
    subprocess.run(shlex.split(cmd), cwd=build, check=True)
    target = "dlc_src/libcustom_dlc_perf_lib.so"
    (rule,) = [
        line
        for line in (build / "build.ninja").read_text().splitlines()
        if line.startswith(f"build {target}: ")
    ]
    inputs = rule.split(" ||")[0].split()[3:]
    own = {entry, f"dlc_src/{name}_dlc.o", f"dlc_src/{name}_xys1_dlc.o"}
    assert own.issubset(inputs) and len(inputs) == len(set(inputs))
    objects = [(build if obj in own else stock) / obj for obj in inputs]
    assert all(p.is_file() and p.suffix == ".o" for p in objects)
    (build / "kernel-objects.rsp").write_text("".join(f'"{p}"\n' for p in objects))
    subprocess.run(
        [
            "/usr/bin/c++",
            "-fPIC",
            "-fuse-ld=lld",
            "-nostartfiles",
            "-shared",
            "-Wl,-soname,libcustom_dlc_perf_lib.so",
            "-Wl,--no-undefined",
            "-o",
            target,
            "@kernel-objects.rsp",
        ],
        cwd=build,
        check=True,
    )
    old = inspect(Path("/usr/local/chipltech/synapse/lib/libcustom_dlc_perf_lib.so"))
    new = inspect(build / target)
    if mode == "fixed-moe":
        key = "custom_" + name
        before = old.pop(key)
        after = new.pop(key)
        assert (
            old == new
            and before[1:] == after[1:]
            and all(
                a and b and a != b for a, b in zip(before[0], after[0], strict=True)
            )
        )
        print(
            "Verified",
            len(old),
            "other kernels and ABI unchanged",
            key,
            before,
            after,
            flush=True,
        )
        return
    extra = new.pop("custom_qwen4_gdn128")
    assert all(extra[0]) and new == old, "baseline kernel or ABI changed"
    print(
        "Verified",
        len(old),
        "unchanged kernel registrations and XYS pairs, new GDN",
        extra,
        flush=True,
    )


if __name__ == "__main__":
    link(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), *sys.argv[3:])
