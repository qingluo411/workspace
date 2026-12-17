// SPDX-License-Identifier: Apache-2.0
// Fused BF16 sigmoid, gate product and four-way mean for Qwen4.
#include "align.h"
#include "bf16.h"
#include "dma.h"
#include "kernel_arg_types.h"
#include "libdevice/sigmoid.h"

void main(DLCMem *mem, DLCTensor *norm, DLCTensor *gate, DLCTensor *output, DLCScalar *p) {
    const int tokens = p[0].value;
    Assert(tokens > 0 && tokens <= 1024 && norm->dim0 == 8192 && gate->dim0 == 8192 &&
           output->dim0 == 2048 && norm->dtype == dlc_bf16 && gate->dtype == dlc_bf16 &&
           output->dtype == dlc_bf16, "invalid Qwen4 HC mix inputs");
    const int mid = (tokens + 1) / 2;
    const int first = get_device_id() == 0 ? 0 : mid;
    const int end = get_device_id() == 0 ? mid : tokens;
    tensor x = (tensor)mem->vmem_addr;
    tensor g = x + 16 * 128;
    tensor y = g + 16 * 128;
    for (int base = first; base < end; base += 16) {
        const int count = min(end - base, 16);
        HBM2VMem(norm->address + base * 128, x, count * 4096);
        HBM2VMem(gate->address + base * 128, g, count * 4096);
        for (int j = 0; j < count; ++j) {
            float8_128 lo = v_u32_move_f(0.f);
            float8_128 hi = v_u32_move_f(0.f);
            for (int branch = 0; branch < 4; ++branch) {
                int offset = 32 * (4 * j + branch);
                float8_128 logits = v_f32_ld_tnsr_st_msk(offset, g, 1, 255);
                float8_128 value = v_f32_ld_tnsr_st_msk(offset, x, 1, 255);
                float8_128 gl = __dlc_sigmoid_high(bf16_getlo(logits));
                float8_128 gh = __dlc_sigmoid_high(bf16_gethi(logits));
                // Match eager BF16 boundaries before the FP32 reduction.
                float8_128 act = bf16_pack(gh, gl);
                float8_128 prod = bf16_pack(bf16_gethi(value)*bf16_gethi(act),
                                            bf16_getlo(value)*bf16_getlo(act));
                lo += bf16_getlo(prod);
                hi += bf16_gethi(prod);
            }
            v_f32_st_tnsr_st_msk(j * 32, y, 1, 255, bf16_pack(hi * 0.25f, lo * 0.25f));
        }
        __attribute__((unused)) volatile float fence = vstore_wait(
            v_f32_ld_tnsr_st_msk((count-1)*32, y, 1, 255));
        Vmem2HBM(y, output->address + base * 32, count * 1024);
    }
    sync_device();
}
