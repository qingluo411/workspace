"""Compile the Qwen4 FP32 SSM extension outside the editable torch installation."""

import sys
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


def build(dest, name="qwen4_gdn"):
    inject = name == "qwen4_hc_inject"
    mix = name == "qwen4_hc_mix" or inject
    if mix:
        name = "qwen4_hc"
    source = {
        "qwen4_gdn": "launcher.cpp",
        "qwen4_hc": "hc_launcher.cpp",
        "qwen4_experts": "expert_launcher.cpp",
    }[name]
    include = Path("/usr/local/chipltech/synapse/include")
    load(
        name=name,
        sources=[str(Path(__file__).with_name(source).resolve())],
        build_directory=str(dest),
        is_python_module=False,
        verbose=True,
        extra_include_paths=[str(include), str(include / "external_includes")],
        extra_cflags=["-O2", "-g0"]
        + (["-DQWEN4_HC_MIX"] if mix else [])
        + (["-DQWEN4_HC_INJECT"] if inject else []),
        extra_ldflags=[
            "-ltorch_dlc",
            "-lc10_dlc",
            f"-L{include.parent / 'lib'}",
            "-lsynapse_core",
            "-ldlc_runtime",
        ],
    )
    for op in (
        ["qwen4_tyd::gdn128"]
        if name == "qwen4_gdn"
        else (
            ["qwen4_hc::norm"]
            + (["qwen4_hc::mix"] if mix else [])
            + (["qwen4_hc::inject"] if inject else [])
        )
        if name == "qwen4_hc"
        else ["qwen4_experts::parts", "qwen4_experts::finish", "qwen4_experts::ties"]
    ):
        assert torch._C._dispatch_has_kernel_for_dispatch_key(op, "DLC")
        print("Registered", op)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve(), *sys.argv[2:])
