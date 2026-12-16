// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/dlc/DLCKernelLaunch.h>
#include <torch/library.h>
#include <cmath>

namespace qwen4 {
using at::Tensor;

std::tuple<Tensor, Tensor> gdn128(const Tensor& q, const Tensor& k, const Tensor& v,
    const Tensor& g, const Tensor& beta, const Tensor& initial, const Tensor& cu,
    double scale, bool normalize) {
  TORCH_CHECK(q.dim() == 3 && q.size(2) == 128 && k.sizes() == q.sizes(), "expected [T,H,128] Q/K");
  auto t = q.size(0), h = q.size(1), hv = 2*h, n = cu.numel() - 1;
  TORCH_CHECK(t > 0 && t <= 1024 && (h == 2 || h == 4) && n > 0 && n <= 4,
              "Qwen4 GDN supports TP4/8, 1-1024 tokens and at most 4 sequences");
  TORCH_CHECK(v.sizes() == at::IntArrayRef({t,hv,128}) && g.sizes() == at::IntArrayRef({t,hv}) &&
              beta.sizes() == g.sizes() && initial.sizes() == at::IntArrayRef({n,hv,128,128}) &&
              cu.dim() == 1 && cu.scalar_type() == at::kInt, "bad Qwen4 GDN state, gates or offsets");
  TORCH_CHECK(std::isfinite(scale) && scale > 0 && scale <= 1, "invalid GDN query scale");
  for (auto x : {&q,&k,&v,&g,&beta,&initial,&cu}) {
    TORCH_CHECK(x->device() == q.device() && x->is_contiguous() && x->storage_offset() == 0,
                "GDN requires contiguous tensors on one TYD without storage offsets");
  }
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 && k.scalar_type() == at::kBFloat16 &&
              v.scalar_type() == at::kBFloat16 && initial.scalar_type() == at::kFloat &&
              g.scalar_type() == at::kFloat && beta.scalar_type() == at::kFloat,
              "GDN requires BF16 QKV and FP32 gates and state");
  auto output = at::empty_like(v), final = at::empty_like(initial);
  at::dlc::KernelDesc op;
  op.input(q); op.input(k); op.input(v); op.input(g); op.input(beta);
  op.input(initial); op.output(output); op.output(final); op.input(cu);
  op.scalar(static_cast<int>(t), static_cast<int>(n), static_cast<int>(h),
            static_cast<float>(scale), static_cast<int>(normalize));
  op.launch("custom_qwen4_gdn128");
  return std::make_tuple(output,final);
}

TORCH_LIBRARY(qwen4_tyd, m) {
  m.def("gdn128(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor initial, Tensor cu, float scale, bool normalize) -> (Tensor, Tensor)");
  m.impl("gdn128", c10::DispatchKey::DLC, TORCH_FN(gdn128));
}
}  // namespace qwen4
