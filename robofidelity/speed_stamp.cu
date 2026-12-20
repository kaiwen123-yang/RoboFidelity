// Record kernel boundaries inside a private CUDA graph, including dynamic Newton loops.
#include <cuda_runtime.h>
#include <cstdint>

__global__ void stamp_kernel(unsigned long long *out, int *cursor, int capacity,
                             int stage, const int *remaining) {
    unsigned long long ns;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    const int i = *cursor;
    if (i < capacity) {
        out[3*i] = ns;
        out[3*i+1] = stage;
        out[3*i+2] = remaining ? *remaining : 0;
    }
    *cursor = i + 1;
}

extern "C" int stamp(unsigned long long *out, int *cursor, int capacity, int stage,
                     const int *remaining, cudaStream_t stream) {
    stamp_kernel<<<1,1,0,stream>>>(out,cursor,capacity,stage,remaining);
    return int(cudaPeekAtLastError());
}
