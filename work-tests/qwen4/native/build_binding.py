"""Compile the Qwen4 FP32 SSM extension outside the editable torch installation."""

import sys
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


def build(dest):
    include = Path("/usr/local/chipltech/synapse/include")
    load(
        name="qwen4_gdn",
        sources=[str(Path(__file__).with_name("launcher.cpp").resolve())],
        build_directory=str(dest),
        is_python_module=False,
        verbose=True,
        extra_include_paths=[str(include), str(include / "external_includes")],
        extra_cflags=["-O2", "-g0"],
        extra_ldflags=[
            "-ltorch_dlc",
            "-lc10_dlc",
            f"-L{include.parent / 'lib'}",
            "-lsynapse_core",
            "-ldlc_runtime",
        ],
    )
    assert torch._C._dispatch_has_kernel_for_dispatch_key("qwen4_tyd::gdn128", "DLC")
    print(torch.ops.qwen4_tyd.gdn128.default._schema)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
