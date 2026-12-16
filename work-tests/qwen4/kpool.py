"""Probe the installed KPool operator against known and random group scores."""

import math

import torch


def main():
    torch.dlc.set_device(5)
    lengths = [
        1,
        2,
        3,
        4,
        5,
        255,
        256,
        257,
        511,
        512,
        513,
        2047,
        2048,
        2049,
        2050,
        2051,
        2052,
        2053,
        4095,
        4096,
        8192,
    ]
    n = len(lengths)
    dev = "dlc:5"
    torch.manual_seed(71659)
    for mode in ["zero", "binary", "random"]:
        q = torch.randn(n, 4, 128, dtype=torch.bfloat16)
        k = torch.randn(n * 32, 64, 128, dtype=torch.bfloat16)
        if mode == "binary":
            q.sign_()
            k.sign_()
        if mode == "zero":
            k.zero_()
        table = torch.randperm(n * 32, dtype=torch.int).view(n, 32)
        args = [
            q,
            torch.ones(n, 4),
            k,
            table,
            torch.arange(n + 1, dtype=torch.int),
            torch.tensor(lengths, dtype=torch.int),
        ]
        out = torch.dlc_vllm_kpool_select_topk(
            *(v.to(dev) for v in args), 2048, 4, 128**-0.5, 1.0
        ).cpu()
        for idx, L in enumerate(lengths):
            visible = L // 4
            tail = L % 4
            count = min(512, visible) * 4 + tail
            row = out[idx]
            ids = row[row >= 0].long()
            assert len(ids) == count == ids.unique().numel() and int(ids.max()) < L
            assert torch.equal(
                row[2048 : 2048 + tail].long(), torch.arange(L - tail, L)
            )
            if visible <= 512:
                continue
            keys = k[table[idx].long()].view(-1, 128)[:visible]
            scores = (q[idx].float() @ keys.float().T).relu().sum(0) / math.sqrt(128)
            group = ids[:2048:4] // 4
            selected = torch.zeros(visible, dtype=torch.bool)
            selected[group] = True
            gap = scores[~selected].max() - scores[selected].min()
            print(
                mode,
                L,
                "worst inversion",
                gap.item(),
                "stable differences",
                len(
                    set(group.tolist())
                    ^ set(scores.argsort(descending=True, stable=True)[:512].tolist())
                ),
                flush=True,
            )
            assert gap <= 1.0e-4
    print("OK", len(lengths) * 3)


if __name__ == "__main__":
    main()
