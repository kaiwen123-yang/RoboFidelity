// Stable prefix for a variable total and independent (possibly unequal) private quotas.
// Keep the verified frame packing and its ABI, including the original reference path.
#include "fuse_pack.cu"

__global__ void split_variable(const uint8_t *mask, int *ids, int *bad, int n, int k) {
    __shared__ int prefix[129];
    int t=threadIdx.x, lane=t&31, warp=t>>5;
    int tiles=n/512;
    unsigned bits[8];
    #pragma unroll
    for (int i=0;i<8;++i) {
        if (i>=tiles) break;
        unsigned a=__ballot_sync(0xffffffffu,mask[i*512+t]!=0);
        bits[i]=a;
        if (!lane) prefix[i*16+warp+1]=__popc(a);
    }
    __syncthreads();
    if (!t) {
        prefix[0]=0;
        for(int i=1;i<=tiles*16;++i) prefix[i]+=prefix[i-1];
        *bad=prefix[16*tiles]!=k;
    }
    __syncthreads();
    if (prefix[16*tiles]!=k) return;
    #pragma unroll
    for(int i=0;i<8;++i) {
        if(i>=tiles) break;
        int src=i*512+t;
        int ahead=prefix[16*i+warp]+__popc(bits[i]&((1u<<lane)-1u));
        ids[(bits[i]&(1u<<lane))?ahead:k+src-ahead]=src;
    }
}

extern "C" int partition_variable(const uint8_t *mask,int *ids,int *bad,int n,int k,cudaStream_t stream) {
    if(n<512 || n>4096 || n%512 || k<0 || k>n) return int(cudaErrorInvalidValue);
    split_variable<<<1,512,0,stream>>>(mask,ids,bad,n,k);
    return int(cudaPeekAtLastError());
}
