"""Compare real TYD indexing, cache layout, and GQA to independent FP32 formulas."""

import torch
from compare import metrics
from vllm_cl.qwen4.sparse import append_groups, paged_gqa, select


def run(device):
    torch.manual_seed(20261216)
    d = torch.bfloat16
    raw = torch.randn(519, 128, dtype=d)
    ang = torch.randn(519, 32)
    cs = torch.cat([ang.cos(), ang.sin()], -1).to(d)

    def norm(x):
        return (x.float() * torch.rsqrt(x.float().square().mean(-1, True) + 1e-6)).to(d)

    ref = norm(raw[:516].float().reshape(-1, 4, 128).mean(1).to(d))
    a, b = ref[:, :64].chunk(2, -1)
    c, s = cs[:516:4].chunk(2, -1)
    ref = torch.cat([a * c - b * s, b * c + a * s, ref[:, 64:]], -1)
    for split in ([519], [1, 3, 2, 2, 3, 1, 4, 1, 239, 256, 7], [255, 2, 255, 7]):
        state = {}
        i = 0
        for n in split:
            append_groups(
                raw[i : i + n].to(device), cs[i : i + n].to(device), state, norm, i
            )
            i += n
            assert (
                len(state.get("raw", [])) == i % 4
                and len(state.get("keys", [])) == i // 4
            )
        m = metrics(state["keys"].cpu(), ref)
        print("groups", device, split, m, flush=True)
        assert m[1] < 0.02
    bad_cache = torch.full((3, 2, 1, 256, 256), float("nan"), dtype=d)
    bad_cache[2, :, 0, 7].fill_(2)
    pages = torch.tensor([0, 2, 99, -1], dtype=torch.int)
    selected = torch.tensor(
        [[0, 263, -1, 512, 768, 9999], [-1, -1, 0, 512, 768, 9999]], dtype=torch.int
    )
    q = torch.ones(2, 4, 256, dtype=d)
    for table in (pages, pages[:0]):
        out = paged_gqa(
            q.to(device),
            bad_cache.to(device).transpose(0, 1),
            table.to(device),
            selected.to(device),
        ).cpu()
        assert torch.equal(out[1], torch.zeros_like(q[1]))
        assert torch.equal(out[0], q[0] * (2 if len(table) else 0)), out
    print("invalid pages and empty rows", device, "passed", flush=True)
    for L in (2052, 2053, 2067, 4096):
        n = min(16, L - 2051)
        index_q = torch.randn(n, 4, 128, dtype=d)
        keys = torch.randn(L // 4, 128, dtype=d)
        selected = select(index_q.to(device), keys.to(device), L)
        ids = selected.cpu().long()
        assert ids.shape == (n, 2051)
        for t, row in enumerate(ids):
            live = row[row >= 0]
            limit = L - n + t + 1
            assert (
                len(live) == live.unique().numel() == 2048 + limit % 4
                and live.max() < limit
            )
        q = torch.randn(n, 4, 256, dtype=d)
        cache = torch.randn(20, 2, 1, 256, 256, dtype=d)
        cache[0].fill_(float("nan"))
        pages = torch.randperm(19, dtype=torch.int)[:16] + 1
        out = paged_gqa(
            q.to(device), cache.to(device).transpose(0, 1), pages.to(device), selected
        ).cpu()
        refs = []
        for t, row in enumerate(ids):
            ix = row[row >= 0]
            addr = pages[ix // 256].long()
            k, v = cache[addr, :, 0, ix % 256].float().unbind(1)
            refs.append(((q[t].float() @ k.T) / 16).softmax(-1) @ v)
        m = metrics(out, torch.stack(refs))
        print("gqa", device, L, m, flush=True)
        assert m[1] < 0.02


if __name__ == "__main__":
    run("cpu")
    torch.dlc.set_device(5)
    run("dlc:5")
