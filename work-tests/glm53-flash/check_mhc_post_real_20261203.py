"""mhc_post correctness on the real GLM-5.3 shape (hc_mult=4, hidden=4096).

The kernel's own static test only covers hc_mult=1/hidden=6, so this checks the
shapes the model actually runs: x [N, hidden], residual [N, hc, hidden],
post [N, hc, 1] fp32, comb [N, hc*hc] fp32, for N in 1..8192.
"""
import torch
import torch.dlc  # noqa: F401


def ref(x, residual, post, comb):
    if x.dim() < residual.dim():
        x = x.unsqueeze(-2).expand_as(residual)
    x_flat = x.reshape(-1, 4, 4096).float()
    r = residual.reshape(-1, 4, 4096).float()
    p = post.reshape(-1, 4, 1).float()
    c = comb.reshape(-1, 4, 4).float().to(torch.bfloat16).to(torch.float32)
    r = r.to(torch.bfloat16).to(torch.float32)
    out = p * x_flat + torch.bmm(c.transpose(1, 2), r)
    return out.reshape_as(residual).to(residual.dtype)


def run(n, hc=4, hidden=4096, seed=11, x_has_hc=False, post_flat=False):
    g = torch.Generator().manual_seed(seed)
    x = (torch.rand(n, hc, hidden, generator=g) * 2 - 1).to(torch.bfloat16)
    if not x_has_hc:
        x = x[:, 0]  # [N, hidden]
    residual = (torch.rand(n, hc, hidden, generator=g) * 2 - 1).to(torch.bfloat16)
    post = torch.rand(n, hc, 1, generator=g) * 2 - 1
    if post_flat:
        post = post.squeeze(-1)
    comb = torch.rand(n, hc * hc, generator=g) * 2 - 1
    r = ref(x, residual, post, comb)
    out = torch.dlc_mhc_post(x.to("dlc"), residual.to("dlc"),
                             post.to("dlc"), comb.to("dlc")).cpu().float()
    diff = (out - r.float()).abs()
    rel = diff / r.float().abs().clamp(min=1e-2)
    ok = torch.isfinite(out).all().item() and (diff.max().item() < 0.02 or rel.max().item() < 0.02)
    print(f"N={n:5d} hc={hc} hidden={hidden} x_hc={x_has_hc} post_flat={post_flat}: "
          f"maxabs={diff.max().item():.5f} p99={diff.flatten().kthvalue(int(diff.numel()*0.99)).values.item():.5f} "
          f"{'PASS' if ok else 'FAIL'}", flush=True)
    if not ok:
        i = diff.argmax().item()
        print("  at", i, float(out.flatten()[i]), float(r.flatten()[i]), flush=True)


if __name__ == "__main__":
    for n in (1, 2, 3, 4, 5, 7, 8, 15, 16, 31, 32, 33, 64, 100, 128, 232, 512, 1566, 2048, 4096):
        run(n)
    run(8, post_flat=True)
    run(64, post_flat=True)
    run(7, x_has_hc=True)
    run(64, x_has_hc=True)
    print("done")
