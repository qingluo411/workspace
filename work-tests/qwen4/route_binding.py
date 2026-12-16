"""Build a private diagnostic variant of the installed BF16 MoE binding."""

import hashlib
import subprocess
import sys
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


def build(dest):
    # Extract just the launcher, retaining all its native validation and scratch sizes.
    package = Path(torch.__file__).resolve().parent
    rev = torch.version.git_version
    source = subprocess.check_output(
        [
            "git",
            "-C",
            package.parent,
            "show",
            f"{rev}:aten/src/ATen/native/dlc/FusedOps.cpp",
        ],
        text=True,
    )
    print("source", rev, hashlib.sha256(source.encode()).hexdigest())
    helpers = source[source.index("int score_func_mode_from_string(") :].split(
        "}  // namespace", 1
    )[0]
    body = source[source.index("Tensor dlc_vllm_fused_moe_impl(") :].split("\n}", 1)[0]
    assert body.count("return final_hidden_states;") == 1
    assert "custom_vllm_fused_moe_bf16_index_shuffle" in body
    body = body.replace(
        "Tensor dlc_vllm_fused_moe_impl(", "std::tuple<Tensor, Tensor, Tensor> traced("
    ).replace(
        "return final_hidden_states;",
        "return {final_hidden_states, selected_experts, topk_weights};",
    )
    text = (
        """#include <ATen/dlc/DLCKernelLaunch.h>
#include <torch/library.h>
namespace qwen4_diagnostic {
using at::Tensor;
"""
        + helpers
        + body
        + """
}
TORCH_LIBRARY(qwen4_diagnostic, m) {
  m.def("traced(Tensor x, Tensor w1, Tensor w2, Tensor gate, int k, int experts, Tensor? expert_map, bool renormalize, bool grouped, int? k_group, int? n_group, str score, float scale, Tensor? bias, bool input_weight, Tensor? ids=None, Tensor? table=None, str act='silu', float? limit=None) -> (Tensor, Tensor, Tensor)");
  m.impl("traced", c10::DispatchKey::DLC, TORCH_FN(traced));
}
}
"""
    )
    cpp = dest / "trace.cpp"
    cpp.write_text(text)
    include = Path("/usr/local/chipltech/synapse/include")
    lib = include.parent / "lib"
    load(
        name="qwen4_diagnostic",
        sources=[str(cpp)],
        build_directory=str(dest),
        is_python_module=False,
        verbose=True,
        extra_include_paths=[str(include), str(include / "external_includes")],
        extra_cflags=["-O1", "-g0"],
        extra_ldflags=[
            "-ltorch_dlc",
            "-lc10_dlc",
            f"-L{lib}",
            "-lsynapse_core",
            "-ldlc_runtime",
        ],
    )
    assert torch._C._dispatch_has_kernel_for_dispatch_key(
        "qwen4_diagnostic::traced", "DLC"
    )
    print("Registered", torch.ops.qwen4_diagnostic.traced.default._schema)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
