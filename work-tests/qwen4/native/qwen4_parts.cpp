// SPDX-License-Identifier: Apache-2.0
// Private TP4-only entry. Never replace the library's regular fused MoE.
#include "vllm_fused_moe_index_shuffle_impl.hpp"

void main(DLCMem *mem, DLCTensor *x, DLCTensor *up, DLCTensor *down,
          DLCTensor *gate, DLCTensor *scores, DLCTensor *aux, DLCTensor *probs,
          DLCTensor *ids, DLCTensor *work, DLCTensor *parts, DLCTensor *offsets,
          DLCScalar *params) {
    const int n = params[0].value;
    Assert(n > 0 && n <= 512 && x->dim0 == 2048 && gate->dim0 == 256,
           "Qwen4 parts expects TP4, T=1..512");
    Assert(x->dtype == dlc_bf16 && up->dtype == dlc_bf16 && down->dtype == dlc_bf16 &&
           gate->dtype == dlc_bf16 && parts->dtype == dlc_fp32 &&
           offsets->dtype == dlc_int32, "Qwen4 parts invalid dtype");
    device_id = get_device_id();
    // No bias, no expert remapping. In the common router a tensor descriptor
    // is required even when loading the bias is disabled.
    moe_router_score_topk<0>(mem, gate, gate, scores, aux, probs, ids,
                             n, 256, 8, true, false, 0, false, 1, 1, 1.0f);
    int *size = (int *)ALIGN128((unsigned)mem->smem_addr);
    int *batch_size = size + 256;
    int *base = batch_size + 256;
    int *counts = base + 256;
    smem_alloc_addr = counts + ALIGN128(n);
    tensor rows = work->address;
    tensor weights = rows + 256 * ALIGN128(n) / 32;
    // offsets[k,t] is the physical row for the k-th smallest expert ID
    // selected at token t. All ranks execute the same deterministic shuffle.
    index_shuffle<512>(mem, probs->address, ids->address, rows, weights,
        aux->address, offsets->address, size, batch_size, base, counts,
        n, 2048, 256, 8);
    sync_device();
    Assert(base[255] + size[255] == 8*n, "Qwen4 parts missing experts");
    // Use the HBM output of W2. The private header retains FP32, unweighted.
    batch_fused_experts<gemm::Layout2D::RowMajor<>>(
        mem, x->address, up->address, down->address, parts->address, size, base,
        batch_size, 1, 512, rows, weights, n, 2048, 128, 256, 8,
        false, false, 4, -1.0f);
    sync_device();
}
