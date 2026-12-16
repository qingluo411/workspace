"""Check the same installed entry points the launcher and workers use."""

import hashlib
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path


def inspect_dlc(out):
    import torch
    import transformers
    import vllm_cl
    from vllm.plugins import load_general_plugins

    import vllm

    load_general_plugins()
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.platforms import current_platform
    from vllm.transformers_utils.config import get_config
    from vllm_cl.qwen4.config import Qwen4MoeConfig

    root = Path(os.environ["Q"])
    paths = [Path(x.__file__).resolve() for x in (vllm, vllm_cl)]
    assert all(p.is_relative_to(root) for p in paths), paths
    assert current_platform.device_type == "dlc", current_platform
    ext = next(paths[1].parent.glob("vllm_cl_C*.so"))
    assert str(ext) in Path("/proc/self/maps").read_text()
    model = os.environ["Q_MODEL"]
    cfg = get_config(model, trust_remote_code=True)
    assert type(cfg) is Qwen4MoeConfig
    t = cfg.text_config
    assert (
        t.num_hidden_layers == 40
        and t.layer_types == (["linear_attention"] * 3 + ["full_attention"]) * 10
    )
    assert t.short_conv_layer_ids == [1] and t.short_conv_state_shape == (8192, 9)
    assert (
        t.rope_theta == 10_000_000 and int(t.partial_rotary_factor * t.head_dim) == 64
    )
    assert cfg.vision_config.model_type == "qwen4_moe_vision"
    cls, arch = ModelRegistry.resolve_model_cls(
        cfg.architectures,
        model_config=__import__("types").SimpleNamespace(
            model_impl="auto", runner_type="generate", convert_type="none"
        ),
    )
    assert cls.__module__ == "vllm_cl.qwen4.model" and arch == cfg.architectures[0]
    assert not any(".qwen4_exp.nvidia" in m for m in sys.modules)
    tok = transformers.AutoTokenizer.from_pretrained(
        model, local_files_only=True, trust_remote_code=True
    )
    data = json.loads((root / "runs/M1-preflight/cases2/T0.json").read_text())
    for r in data:
        ids = (
            tok.apply_chat_template(
                r["messages"],
                tools=[],
                add_generation_prompt=True,
                tokenize=True,
                return_tensors="pt",
                return_dict=True,
                reasoning_effort=r["effort"],
                preserve_thinking=True,
            )
            .input_ids[0]
            .tolist()
        )
        assert ids == r["ids"]
    bad = json.loads((Path(model) / "config.json").read_text())
    del bad["text_config"]["indexer_budget"]
    try:
        Qwen4MoeConfig(**bad)
    except ValueError as e:
        assert "indexer_budget" in str(e)
    else:
        raise AssertionError("bad indexer")
    record = {
        "arch": arch,
        "model": cls.__module__,
        "platform": current_platform.device_type,
        "config": cfg.model_type,
        "attention": t.layer_types,
        "paths": list(map(str, paths)),
        "extension": str(ext),
        "sha": hashlib.sha256(ext.read_bytes()).hexdigest(),
        "torch": torch.version.git_version,
        "transformers": transformers.__version__,
        "vllm": vllm.__version__,
        "T0": len(data),
    }
    out.write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    dest = Path(sys.argv[1])
    dest.mkdir(exist_ok=True)
    inspect_dlc(dest / "parent.json")
    children = [
        mp.get_context("spawn").Process(
            target=inspect_dlc, args=(dest / f"worker{i}.json",)
        )
        for i in range(4)
    ]
    for c in children:
        c.start()
    for c in children:
        c.join(180)
        assert c.exitcode == 0
    assert len({p.read_bytes() for p in dest.glob("*.json")}) == 1
    print("parent and four spawned processes agree")
