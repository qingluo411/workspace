// SPDX-License-Identifier: Apache-2.0
// Qwen4 HC injection. Each row has four logits and four independent residuals.
#include "align.h"
#include "bf16.h"
#include "dma.h"
#include "kernel_arg_types.h"
#include "libdevice/sigmoid.h"

void main(DLCMem *mem, DLCTensor *residual, DLCTensor *block, DLCTensor *gate,
          DLCTensor *output, DLCScalar *p) {
    const int tokens = p[0].value;
    Assert(tokens > 0 && tokens <= 1024 && residual->dim0 == 8192 &&
           block->dim0 == 2048 && gate->dim0 == 4 && output->dim0 == 8192 &&
           residual->dtype == dlc_bf16 && gate->dtype == dlc_bf16 &&
           block->dtype == dlc_bf16 && output->dtype == dlc_bf16,
           "invalid Qwen4 HC injection inputs");
    const int mid = (tokens + 1) / 2;
    const int first = get_device_id() == 0 ? 0 : mid;
    const int end = get_device_id() == 0 ? mid : tokens;
    tensor x = (tensor)mem->vmem_addr;
    tensor g = x + 16 * 32;
    tensor r = g + 16 * 4;
    tensor y = r + 16 * 128;
    for (int base = first; base < end; base += 16) {
        const int count = min(end - base, 16);
        HBM2VMem(block->address + base * 32, x, count * 1024);
        // The four BF16 logits occupy the first four columns of a padded row.
        HBM2VMem(gate->address + base * 4, g, count * 128);
        HBM2VMem(residual->address + base * 128, r, count * 4096);
        for (int j = 0; j < count; ++j) {
            float8_128 b = v_f32_ld_tnsr_st_msk(j * 32, x, 1, 255);
            float8_128 logits = bf16_getlo(v_f32_ld_tnsr_st_msk(j * 4, g, 0, 255));
            float8_128 weights = __dlc_sigmoid_high(logits * 0.25f) * 2.0f;
            weights = bf16_getlo(bf16_pack(weights, weights));
            for (int h = 0; h < 4; ++h) {
                const int off = (j * 4 + h) * 32;
                float8_128 w = m_f32_perm(weights, __$S(v_u32_move_b(h)), 0, 1);
                float8_128 skip = v_f32_ld_tnsr_st_msk(off, r, 1, 255);
                // Preserve the intermediate BF16 product before adding the residual.
                float8_128 value = bf16_pack(bf16_gethi(b) * w, bf16_getlo(b) * w);
                float8_128 out = bf16_pack(bf16_gethi(skip) + bf16_gethi(value),
                                           bf16_getlo(skip) + bf16_getlo(value));
                v_f32_st_tnsr_st_msk(off, y, 1, 255, out);
            }
        }
        __attribute__((unused)) volatile float fence = vstore_wait(
            v_f32_ld_tnsr_st_msk((4 * count - 1) * 32, y, 1, 255));
        Vmem2HBM(y, output->address + base * 128, count * 4096);
    }
    sync_device();
}
