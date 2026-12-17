// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/dlc/DLCKernelLaunch.h>
#include <torch/library.h>
#include <cmath>

namespace {
at::Tensor hc_norm(const at::Tensor& x, const at::Tensor& weight, double eps) {
  TORCH_CHECK(x.dim()==2 && x.size(0)>0 && x.size(0)<=1024 && x.size(1)==8192 &&
              weight.dim()==1 && weight.numel()==8192 && weight.device()==x.device(),
              "Qwen4 HC expects [T,8192] and [8192] on the same device");
  TORCH_CHECK(x.scalar_type()==at::kBFloat16 && weight.scalar_type()==at::kBFloat16 &&
              x.is_contiguous() && weight.is_contiguous() && x.storage_offset()==0 &&
              weight.storage_offset()==0 && std::isfinite(eps) && eps>0 && eps<1,
              "invalid Qwen4 HC dtype, layout or epsilon");
  auto y=at::empty_like(x);
  at::dlc::KernelDesc k;
  k.input(x); k.input(weight); k.output(y);
  k.scalar(static_cast<int>(x.size(0)),static_cast<float>(eps));
  k.launch("custom_qwen4_hc_norm");
  return y;
}
}
#ifdef QWEN4_HC_MIX
namespace {
at::Tensor hc_mix(const at::Tensor& x, const at::Tensor& gate) {
  TORCH_CHECK(x.dim()==2 && x.size(0)>0 && x.size(0)<=1024 && x.size(1)==8192 &&
              x.sizes()==gate.sizes() && x.device()==gate.device(), "expected two Qwen4 [T,8192] inputs");
  for (auto a : {&x, &gate}) {
    TORCH_CHECK(a->scalar_type()==at::kBFloat16 && a->is_contiguous() && a->storage_offset()==0,
                "expected contiguous BF16 Qwen4 HC inputs without storage offsets");
  }
  auto y=at::empty({x.size(0),2048},x.options());
  at::dlc::KernelDesc k;
  k.input(x); k.input(gate); k.output(y);
  k.scalar(static_cast<int>(x.size(0)));
  k.launch("custom_qwen4_hc_mix");
  return y;
}
}
#endif
#ifdef QWEN4_HC_INJECT
namespace {
at::Tensor hc_inject(const at::Tensor& residual, const at::Tensor& block,
                     const at::Tensor& gate) {
  TORCH_CHECK(residual.dim() == 2 && residual.size(0) > 0 && residual.size(0) <= 1024 &&
              residual.size(1) == 8192 && block.dim() == 2 && block.size(1) == 2048 &&
              gate.dim() == 2 && gate.size(1) == 4, "invalid Qwen4 HC injection shape");
  for (auto a : {&residual, &block, &gate}) {
    TORCH_CHECK(a->device() == residual.device() && a->size(0) == residual.size(0) &&
                a->scalar_type() == at::kBFloat16 && a->is_contiguous() && !a->storage_offset(),
                "expected contiguous BF16 Qwen4 HC injection inputs on one device");
  }
  auto y = at::empty_like(residual);
  at::dlc::KernelDesc k;
  k.input(residual); k.input(block); k.input(gate); k.output(y);
  k.scalar(static_cast<int>(residual.size(0)));
  k.launch("custom_qwen4_hc_inject");
  return y;
}
}
#endif
TORCH_LIBRARY(qwen4_hc, m) {
#ifdef QWEN4_HC_INJECT
  m.def("inject(Tensor residual, Tensor block, Tensor gate) -> Tensor");
  m.impl("inject",c10::DispatchKey::DLC,TORCH_FN(hc_inject));
#endif
#ifdef QWEN4_HC_MIX
  m.def("mix(Tensor x, Tensor gate) -> Tensor");
  m.impl("mix",c10::DispatchKey::DLC,TORCH_FN(hc_mix));
#endif
  m.def("norm(Tensor x, Tensor weight, float eps) -> Tensor");
  m.impl("norm",c10::DispatchKey::DLC,TORCH_FN(hc_norm));
}
