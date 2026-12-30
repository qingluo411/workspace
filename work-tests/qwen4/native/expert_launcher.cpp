// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/dlc/DLCKernelLaunch.h>
#include <torch/library.h>

namespace qwen4_experts {
using at::Tensor;

Tensor ties(const Tensor& x) {
    TORCH_CHECK(x.dim()==2 && x.size(1)==256 && x.size(0)>0 && x.size(0)<=512 &&
                x.scalar_type()==at::kBFloat16 && x.is_contiguous() && !x.storage_offset(),
                "selector expects contiguous BF16 [1..512,256]");
    auto masked=at::empty_like(x);
    at::dlc::KernelDesc op;
    op.input(x);
    op.output(masked);
    op.scalar(static_cast<int>(x.size(0)));
    op.launch("custom_qwen4_ties");
    return masked;
}

std::tuple<Tensor,Tensor,Tensor,Tensor> parts(const Tensor& x, const Tensor& up,
                                              const Tensor& down, const Tensor& gate) {
    TORCH_CHECK(x.dim()==2 && x.size(1)==2048 && x.size(0)>0 && x.size(0)<=512,
                "TP4 parts requires [1..512,2048]");
    int t = x.size(0);
    int padded = ((t+127)/128)*128;
    TORCH_CHECK(up.sizes() == at::IntArrayRef({256,256,2048}) &&
                down.sizes() == at::IntArrayRef({256,2048,128}) &&
                gate.sizes() == at::IntArrayRef({t,256}), "bad expert shape");
    for (auto a: {&x,&up,&down,&gate}) {
        TORCH_CHECK(a->device()==x.device() && a->scalar_type()==at::kBFloat16 &&
                    a->is_contiguous() && !a->storage_offset(), "invalid expert input");
    }
    auto opt=x.options().dtype(at::kFloat);
    auto scores=at::empty({t,256},opt), aux=at::empty({padded,256},opt);
    auto probs=at::empty({t,8},opt), ids=at::empty({t,8},opt.dtype(at::kLong));
    auto work=at::empty({512,padded},opt), y=at::empty({t*8,2048},opt);
    auto offsets=at::empty({8,t},opt.dtype(at::kInt));
    at::dlc::KernelDesc op;
    op.input(x); op.input(up); op.input(down); op.input(gate);
    op.output(scores); op.output(aux); op.output(probs); op.output(ids);
    op.output(work); op.output(y); op.output(offsets);
    op.scalar(t);
    op.launch("custom_qwen4_parts");
    return {y,probs,ids,offsets};
}

Tensor finish(const Tensor& x, const Tensor& probs, const Tensor& ids, const Tensor& offsets) {
    TORCH_CHECK(ids.dim()==2 && ids.size(1)==8 && ids.size(0)>0 && ids.size(0)<=512,
                "bad expert IDs");
    int t=ids.size(0);
    TORCH_CHECK(x.sizes()==at::IntArrayRef({t*8,2048}) && probs.sizes()==ids.sizes() &&
                offsets.sizes()==at::IntArrayRef({8,t}), "bad expert metadata");
    TORCH_CHECK(x.scalar_type()==at::kFloat && probs.scalar_type()==at::kFloat &&
                ids.scalar_type()==at::kLong && offsets.scalar_type()==at::kInt, "bad expert dtype");
    for (auto a:{&x,&probs,&ids,&offsets}) {
        TORCH_CHECK(a->device()==x.device() && a->is_contiguous() && !a->storage_offset(),
                    "expected contiguous expert data on one TYD");
    }
    auto y=at::empty({t,2048},x.options().dtype(at::kBFloat16));
    at::dlc::KernelDesc op;
    op.input(x); op.input(probs); op.input(ids); op.input(offsets);
    op.output(y); op.scalar(t);
    op.launch("custom_qwen4_finish");
    return y;
}

TORCH_LIBRARY(qwen4_experts,m) {
    m.def("ties(Tensor x) -> Tensor");
    m.impl("ties",c10::DispatchKey::DLC,TORCH_FN(ties));
    m.def("parts(Tensor x, Tensor up, Tensor down, Tensor gate) -> (Tensor, Tensor, Tensor, Tensor)");
    m.impl("parts", c10::DispatchKey::DLC,TORCH_FN(parts));
    m.def("finish(Tensor x, Tensor probs, Tensor ids, Tensor offsets) -> Tensor");
    m.impl("finish",c10::DispatchKey::DLC,TORCH_FN(finish));
}
}  // namespace qwen4_experts
