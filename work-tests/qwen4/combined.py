"""Rehearse the shared GLM / Qwen4 plugin merge in a private git archive."""

import re
import shutil
import subprocess
import sys
from pathlib import Path


def run(root, tree):
    src = root / "src"
    src.mkdir(parents=True)

    def git(*args):
        return subprocess.check_output(["git", "-C", "vllm-cl", *args])

    subprocess.run(
        ["tar", "xf", "-", "-C", str(src)],
        input=git("archive", "a64e08775c"),
        check=True,
    )
    choices = {
        "setup.py": ("right", 1),
        "vllm_cl/patch/patch_engine_core.py": ("left", 2),
        "vllm_cl/patch_import_manifest.yaml": ("both", 1),
        "vllm_cl/worker/dlc_model_runner.py": ("both", 1),
        "vllm_cl/patch/models/__init__.py": ("both", 1),
    }
    for name in git("diff", "--name-only", "de10c4bd", tree).decode().splitlines():
        path = src / name
        path.parent.mkdir(parents=True, exist_ok=True)
        local = git("show", tree + ":" + name)
        if not path.exists():
            path.write_bytes(local)
            continue
        (root / "base").write_bytes(git("show", "de10c4bd:" + name))
        (root / "new").write_bytes(local)
        status = subprocess.run(
            ["git", "merge-file", str(path), str(root / "base"), str(root / "new")],
            check=False,
        ).returncode
        if status:
            side, count = choices[name]
            assert status == count, name

            def resolve(m, side=side):
                return {"left": m[1], "right": m[2], "both": m[1] + m[2]}[side]

            content, n = re.subn(
                r"^<<<<<<< [^\n]+\n(.*?)^=======\n(.*?)^>>>>>>> [^\n]+\n",
                resolve,
                path.read_text(),
                flags=re.MULTILINE | re.DOTALL,
            )
            assert n == count
            path.write_text(content)
            print(name, side, n)
    (extension,) = Path("../glm53-integration/vllm-cl/vllm_cl").glob("vllm_cl_C*.so")
    shutil.copy2(extension, src / "vllm_cl" / extension.name)
    (root / "base").unlink()
    (root / "new").unlink()


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
