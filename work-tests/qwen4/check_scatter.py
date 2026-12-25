"""Exercise Qwen4's async input scatter in the simulator before serving."""

import os

if os.environ.get("DLC_SYN_USE_SIM") != "1":
    raise SystemExit("Use DLC_SYN_USE_SIM=1 to probe an unverified scatter ABI.")

import torch

print(
    f"Checking DLC scatter with {torch.__file__} ({torch.version.git_version})",
    flush=True,
)
for positions, tokens in [([0], [12345]), ([1, 2, 3, 511], [9, 17, 65537, 128000])]:
    host = torch.arange(512, dtype=torch.int32)
    index = torch.tensor(positions, dtype=torch.int64)
    src = torch.tensor(tokens, dtype=torch.int32)
    actual = host.to("dlc")
    actual.scatter_(0, index.to("dlc"), src.to("dlc"))
    torch.testing.assert_close(
        actual.cpu(), host.scatter_(0, index, src), atol=0, rtol=0
    )
print("DLC scatter preflight passed.", flush=True)
