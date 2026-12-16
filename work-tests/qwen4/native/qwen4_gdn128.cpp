// SPDX-License-Identifier: Apache-2.0
// TYD. Packed BF16 Q/K/V, FP32 gates and persistent [sequence, head, K, V] state.
// Each XYS owns whole heads so there is no reduction or write sharing between cores.
#include "align.h"
#include "bf16.h"
#include "dma.h"
#include "kernel_arg_types.h"
#include "libdevice/expf.h"
#include "libdevice/sqrtf.h"

namespace {
inline void line(tensor addr, void *dst) {
    dlc_sync(dlc_dma(addr, HBM, (tensor)((unsigned)dst / 128), SMEM,
                     128, 128, 128, 128, 7));
}

inline float scalar_bf16(unsigned raw) {
    unsigned bits = raw << 16;
    return *(float *)&bits;
}

inline float8_128 load_vector(tensor src, tensor scratch) {
    HBM2VMem(src, scratch, 128);
    float8_128 packed = v_f32_ld_tnsr_st_msk(0, scratch, 1, 1);
    return bfloat16_to_float(unpack_16b(__$S(packed), 0));
}

inline void store_vector(tensor dst, tensor scratch, float8_128 value) {
    v_f32_st_tnsr_st_msk(0, scratch, 1, 1, __$F(float_to_bfloat16(0.0f, value)));
    __attribute__((unused)) volatile float fence =
        vstore_wait(v_f32_ld_tnsr_st_msk(0, scratch, 1, 1));
    Vmem2HBM(scratch, dst, 128);
}
}  // namespace

void main(DLCMem *mem, DLCTensor *q, DLCTensor *k, DLCTensor *v,
          DLCTensor *gate, DLCTensor *beta, DLCTensor *initial, DLCTensor *out,
          DLCTensor *final, DLCTensor *bounds, DLCScalar *p) {
    const int tokens = p[0].value, seqs = p[1].value, heads = p[2].value;
    const int values = heads * 2;
    const float scale = *(float *)&p[3].value;
    const bool normalize = p[4].value != 0;
    Assert(tokens > 0 && tokens <= 1024 && seqs > 0 && seqs <= 4 &&
           (heads == 2 || heads == 4), "Qwen4 GDN unsupported shape");
    Assert(q->dtype == dlc_bf16 && k->dtype == dlc_bf16 && v->dtype == dlc_bf16 &&
           out->dtype == dlc_bf16 && gate->dtype == dlc_fp32 && beta->dtype == dlc_fp32 &&
           initial->dtype == dlc_fp32 && final->dtype == dlc_fp32 &&
           bounds->dtype == dlc_int32, "Qwen4 GDN invalid dtype");
    Assert(q->dim0 == 128 && k->dim0 == 128 && v->dim0 == 128 &&
           initial->dim0 == 128 && final->dim0 == 128, "Qwen4 GDN requires head_dim=128");
    // All input rows are one 512-byte physical line. The carrier for a BF16
    // row has 128 data lanes in the low halves, padded upper halves are ignored.
    int *cu = (int *)mem->smem_addr;
    unsigned *rq = (unsigned *)(cu + 128), *rk = rq + 128;
    float *g = (float *)(rk + 128), *b = g + 128;
    float *qx = b + 128, *kx = qx + 128;
    tensor state = (tensor)mem->vmem_addr;
    tensor tmp = state + 512;
    line(bounds->address, cu);
    Assert(cu[0] == 0 && cu[seqs] == tokens, "Qwen4 GDN incomplete segment table");
    const int half = seqs * heads;
    const int first = get_device_id() * half;
    for (int job = first; job < first + half; ++job) {
        int hv = job & (values - 1);
        int h = hv >> 1;
        int n = heads == 4 ? job >> 3 : job >> 2;
        int start = cu[n], end = cu[n + 1];
        Assert(start >= 0 && start <= end && end <= tokens, "Qwen4 GDN invalid segment");
        HBM2VMem(initial->address + job * 512, state, 128 * 128);
        for (int row = start; row < end; ++row) {
            line(q->address + (row * heads + h) * 4, rq);
            line(k->address + (row * heads + h) * 4, rk);
            line(gate->address + row * 4, g);
            line(beta->address + row * 4, b);
            float q2 = 0.0f, k2 = 0.0f;
#pragma clang loop unroll_count(8)
            for (int i = 0; i < 128; ++i) {
                float x = scalar_bf16(rq[i]), y = scalar_bf16(rk[i]);
                qx[i] = x;
                kx[i] = y;
                if (normalize) { q2 += x * x; k2 += y * y; }
            }
            float qs = scale, ks = 1.0f;
            if (normalize) {
                qs /= __dlc_sqrtf_high(v_u32_move_f(q2 + 1e-6f))[0];
                ks /= __dlc_sqrtf_high(v_u32_move_f(k2 + 1e-6f))[0];
            }
            float decay = __dlc_expf_high_2(v_u32_move_f(g[hv]))[0];
            int offset = (row * values + hv) * 4;
            float8_128 target = load_vector(v->address + offset, tmp);
            float8_128 predicted = 0.0f;
#pragma clang loop unroll_count(8)
            for (int i = 0; i < 128; ++i) {
                float8_128 s = v_f32_ld_tnsr_st_msk(i * 4, state, 1, 1) * decay;
                v_f32_st_tnsr_st_msk(i * 4, state, 1, 1, s);
                kx[i] *= ks;
                predicted += s * kx[i];
            }
            float8_128 delta = (target - predicted) * b[hv];
            float8_128 result = 0.0f;
#pragma clang loop unroll_count(8)
            for (int i = 0; i < 128; ++i) {
                float8_128 s = v_f32_ld_tnsr_st_msk(i * 4, state, 1, 1) + delta * kx[i];
                v_f32_st_tnsr_st_msk(i * 4, state, 1, 1, s);
                result += s * (qx[i] * qs);
            }
            store_vector(out->address + offset, tmp, result);
        }
        Vmem2HBM(state, final->address + job * 512, 128 * 128);
    }
    sync_device();
}
