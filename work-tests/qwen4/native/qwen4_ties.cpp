// SPDX-License-Identifier: Apache-2.0
// Keep the original BF16 values for the top eight. No external decisions.
#include "align.h"
#include "dma.h"
#include "kernel_arg_types.h"
#include "qwen4_select.h"

void main(DLCMem *mem, DLCTensor *input, DLCTensor *masked, DLCScalar *params) {
    int rows = params[0].value;
    Assert(input->dim0==256 && input->dtype==dlc_bf16 && masked->dtype==dlc_bf16 &&
           rows>0 && rows<=512, "invalid 256-way router");
    int first = rows*get_device_id()/2;
    int last = rows*(get_device_id()+1)/2;
    unsigned *raw = (unsigned *)ALIGN128((unsigned)mem->smem_addr);
    unsigned *out = raw+128;
    int *score=(int *)(out+128);
    int *id=score+256;
    for (int t=first;t<last;++t) {
        dlc_sync(dlc_dma(input->address+t*4,HBM,(tensor)((unsigned)raw/128),SMEM,
                         128,128,128,128,7));
        // TYD stores columns 0:128 and 128:256 in low and high halves.
#pragma clang loop unroll_count(4)
        for (int j=0;j<128;++j) {
            unsigned word=raw[j];
            score[j]=qwen4_select::key(word);
            score[j+128]=qwen4_select::key(word>>16);
            id[j]=j;
            id[j+128]=j+128;
            out[j]=0xc61cc61cu; // BF16(-10000)
        }
        qwen4_select::select8(id,score);
        for (int i=0;i<8;++i) {
            int slot=id[i]&127;
            unsigned mask=id[i]<128?65535u:0xffff0000u;
            out[slot]=(out[slot]&~mask)|(raw[slot]&mask);
        }
        dlc_sync(dlc_dma((tensor)((unsigned)out/128),SMEM,masked->address+t*4,HBM,
                         128,128,128,128,7));
    }
    sync_device();
}
