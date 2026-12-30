// SPDX-License-Identifier: Apache-2.0
// Combine complete down projections, weight, then accumulate in expert-ID order.
#include "align.h"
#include "bf16.h"
#include "dma.h"
#include "kernel_arg_types.h"
#include "ldst.h"

namespace {
inline void fetch(tensor src, int *dst, int length) {
    dlc_sync(dlc_dma(src, HBM, (tensor)((unsigned)dst / 128), SMEM,
                     length, 128, 128, 128, 7));
}

inline float8_128 narrow(float8_128 v) {
    return bfloat16_to_float(unpack_16b(float_to_bfloat16(v_u32_move_f(0.0f), v), 0));
}
}  // namespace

void main(DLCMem *mem, DLCTensor *partials, DLCTensor *probs, DLCTensor *ids,
          DLCTensor *offsets, DLCTensor *output, DLCScalar *p) {
    const int n = p[0].value;
    Assert(n > 0 && n <= 512 && partials->dim0 == 2048 &&
           partials->dtype == dlc_fp32 && output->dtype == dlc_bf16 &&
           offsets->dtype == dlc_int32 && probs->dtype == dlc_fp32 &&
           ids->dtype == dlc_int64, "Qwen4 finish invalid input");
    const int stride = ALIGN128(n);
    int *loc = (int *)ALIGN128((unsigned)mem->smem_addr);
    int *eid = loc + 8 * stride;
    int *weight = eid + 128;
    fetch(offsets->address, loc, 8*stride);
    tensor vm = (tensor)mem->vmem_addr;
    tensor result = vm + 8 * 2048 / 32;
    // Split channels on a single-token decode, split whole tokens otherwise.
    const int core = get_device_id();
    const int start = n == 1 ? 0 : n * core / 2;
    const int end = n == 1 ? 1 : n * (core+1) / 2;
    const int width = n == 1 ? 1024 : 2048;
    const int first = n == 1 ? core * 1024 : 0;
    for (int t = start; t < end; ++t) {
        // IDs are stored with separate low and high halves. For expert IDs
        // less than 256 only the first 128 words of each physical row matter.
        fetch(ids->address + t*8, eid, 128);
        fetch(probs->address + t*4, weight, 128);
        float scales[8];
        for (int j=0; j<8; ++j) {
            Assert(eid[j] >= 0 && eid[j] < 256, "Qwen4 invalid expert ID");
            int slot = 0;
            for (int k=0; k<8; ++k) {
                Assert(k == j || eid[k] != eid[j], "Qwen4 duplicate expert ID");
                slot += eid[k] < eid[j];
            }
            unsigned bits = (unsigned)weight[j] << 16;
            scales[slot] = *(float *)&bits;
        }
        for (int j=0; j<8; ++j) {
            int row = loc[j*stride+t];
            Assert(row >= 0 && row < n*8, "Qwen4 invalid expert offset");
            if (row < 0 || row >= n*8) row = 0;
            HBM2VMem(partials->address + (row*2048 + first)/32, vm+j*width/32, width);
        }
        for (int c=0; c<width; c+=1024) {
            float8_128 acc = v_u32_move_f(0.0f);
            for (int j=0; j<8; ++j) {
                float8_128 raw = load8_128_stride((j*width+c)/32, 1, vm);
                float8_128 weighted = narrow(narrow(raw) * scales[j]);
                acc = narrow(acc + weighted);
            }
            // Stash a temporary FP32 row. Pack even and odd 128-lane vectors
            // into the low and high halves of a physical TYD BF16 line.
            store8_128_stride(c/32, 1, result, acc);
        }
        float8_128 lo = load8_128_stride2_with_ldmask(0, 2, width==2048?255:15, result);
        float8_128 hi = load8_128_stride2_with_ldmask(4, 2, width==2048?255:15, result);
        tensor packed = result + 2048/32;
        v_f32_st_tnsr_st_msk(0, packed, 1, width==2048?255:15,
                             __$F(float_to_bfloat16(hi,lo)));
        __attribute__((unused)) volatile float fence =
            vstore_wait(v_f32_ld_tnsr_st_msk(0, packed, 1, 1));
        Vmem2HBM(packed, output->address + (t*2048 + first)/64, width/2);
    }
    sync_device();
}
