// SPDX-License-Identifier: Apache-2.0
#pragma once
// A fixed 256-to-8 selector for this CPU reference's partition/tie convention.
// Finite BF16 inputs. The signed key sorts like the real number and treats -0
// and +0 identically. Encode the index separately so ties compare equal.
namespace qwen4_select {
inline int key(unsigned bits) {
    int mag = bits & 32767u;
    return (bits & 32768u) ? -mag : mag;
}
inline void swap_ids(int *id, int a, int b) {
    int tmp = id[a];
    id[a] = id[b];
    id[b] = tmp;
}
inline int middle(const int *score, const int *id, int a, int b, int c) {
    int x = score[id[a]], y = score[id[b]], z = score[id[c]];
    if (x > y) return y > z ? b : (x > z ? c : a);
    return x > z ? a : (y > z ? c : b);
}
inline void replace_min(int *heap, const int *score, int start, int size, int item) {
    int at = start;
    for (int child = 2*at+1; child < size; child = 2*at+1) {
        if (child+1 < size && score[heap[child+1]] <= score[heap[child]]) ++child;
        heap[at] = heap[child];
        at = child;
    }
    while (at > start) {
        int parent = (at - 1) >> 1;
        if (score[heap[parent]] <= score[item]) break;
        heap[at] = heap[parent];
        at = parent;
    }
    heap[at] = item;
}
inline void select8(int *id, const int *score) {
    int left=0, right=256, depth=16;
    while (right-left>3 && depth>0) {
        --depth;
        int pivot = middle(score,id,left+1,(left+right)>>1,right-1);
        swap_ids(id,left,pivot);
        int val=score[id[left]];
        int a=left+1, b=right-1;
        for (;;) {
            while (a<right && score[id[a]]>val) ++a;
            while (b>left && score[id[b]]<val) --b;
            if (a>=b) break;
            swap_ids(id,a++,b--);
        }
        if (a<=7) left=a;
        else right=a;
    }
    if (right-left>3) {
        int n=8-left;
        for (int i=(n>>1)-1;i>=0;--i)
            replace_min(id+left,score,i,n,id[left+i]);
        for (int j=8;j<right;++j)
            if (score[id[j]]>score[id[left]])
                replace_min(id+left,score,0,n,id[j]);
    } else {
        for (int i=left+1;i<right;++i)
            for (int j=i;j>left && score[id[j]]>score[id[j-1]];--j)
                swap_ids(id,j,j-1);
    }
}
} // namespace qwen4_select
