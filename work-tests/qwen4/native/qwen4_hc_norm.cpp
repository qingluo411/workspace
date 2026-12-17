// SPDX-License-Identifier: Apache-2.0
// Four independent 2048-element Gemma RMSNorm groups in each BF16 token.
#include "align.h"
#include "bf16.h"
#include "dma.h"
#include "kernel_arg_types.h"
#include "libdevice.h"

namespace {
inline float8_128 reduce_group(float8_128 x) {
    // Pair opposite directions to broadcast a common block sum to every lane.
    float8_128 all = x;
    for (int step = 0; step < 3; ++step) {
        float8_128 shifted = all;
        for (int move = 0; move < (1 << step); ++move)
            shifted = v_row_rotate(shifted, 1);
        all += shifted;
    }
    return v_f32_sum_b(all);
}
} // namespace

void main(DLCMem *mem, DLCTensor *input, DLCTensor *weight, DLCTensor *output,
          DLCScalar *p) {
    const int tokens = p[0].value;
    const float eps = *(float *)&p[1].value;
    Assert(tokens > 0 && tokens <= 1024 && input->dim0 == 8192 &&
           weight->dim0 == 8192 && output->dim0 == 8192 &&
           input->dtype == dlc_bf16 && weight->dtype == dlc_bf16 &&
           output->dtype == dlc_bf16, "invalid Qwen4 hyperconnection norm");
    tensor weights = (tensor)mem->vmem_addr;
    tensor x = weights + 128;
    tensor out = x + 32 * 64;
    HBM2VMem(weight->address, weights, 4096);
    const int first = get_device_id() * tokens * 2;
    const int end = first + tokens * 2;
    for (int base = first; base < end; base += 64) {
        const int count = min(end - base, 64);
        HBM2VMem(input->address + base*32, x, count*1024);
        for (int j = 0; j < count; ++j) {
            float8_128 raw = v_f32_ld_tnsr_st_msk(j*32, x, 1, 255);
            float8_128 gain = v_f32_ld_tnsr_st_msk(((base+j)&3)*32, weights, 1, 255);
            float8_128 lo = bfloat16_to_float(unpack_16b(__$S(raw),0));
            float8_128 hi = bfloat16_to_float(unpack_16b(__$S(raw),1));
            float8_128 wl = bfloat16_to_float(unpack_16b(__$S(gain),0));
            float8_128 wh = bfloat16_to_float(unpack_16b(__$S(gain),1));
            float8_128 sum = reduce_group(lo*lo + hi*hi);
            float8_128 inv = __dlc_rsqrtf_without_unary(sum*(1.0f/2048.0f)+eps);
            lo = (lo*inv)*(1.0f+wl);
            hi = (hi*inv)*(1.0f+wh);
            v_f32_st_tnsr_st_msk(j*32,out,1,255,__$F(float_to_bfloat16(hi,lo)));
        }
        __attribute__((unused)) volatile float fence = vstore_wait(
            v_f32_ld_tnsr_st_msk((count-1)*32,out,1,255));
        Vmem2HBM(out, output->address + base*32, count*1024);
    }
    sync_device();
}
