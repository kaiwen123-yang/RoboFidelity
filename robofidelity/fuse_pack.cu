// Each CTA owns a permanent learner's 512 worlds. Stable within both classes.
// No atomics across learners and no changes to the numerical input values.
#include <cuda_runtime.h>
#include <cstdint>

struct Frame {
    float *q, *v, *acc, *warm, *time, *control, *force, *feet, *xy;
    int width, wrench;
};
struct Action {
    float *a, *bias, *down;
};

__global__ void partition512(const uint8_t *mask, int *ids, int *bad, int shift) {
    int t=threadIdx.x, warp=t>>5, lane=t&31, owner=blockIdx.x;
    int w=owner*512+t;
    bool high=mask[w]!=0;
    unsigned int ballot=__ballot_sync(0xffffffffu,high);
    __shared__ int offsets[17];
    if (lane==0) offsets[warp+1]=__popc(ballot);
    __syncthreads();
    if (t==0) {
        offsets[0]=0;
        for (int i=1; i<=16; ++i) offsets[i]+=offsets[i-1];
        bad[owner]=(offsets[16]!=128);
    }
    __syncthreads();
    if (offsets[16]!=128) return;
    int before=offsets[warp]+__popc(ballot&((1u<<lane)-1u));
    int slot=(owner+shift)%gridDim.x;
    int dst=high? slot*128+before : gridDim.x*128+slot*384+t-before;
    ids[dst]=w;
}

// One warp per world. Tensor strides and types are checked by the caller.
template<bool back>
__global__ void move_frame(Frame base, Frame part, Action src, Action dst, const int *ids) {
    int w=(blockIdx.x*blockDim.x+threadIdx.x)>>5, k=threadIdx.x&31;
    if(w>=part.width) return;
    int original=ids[w];
    const Frame &in=back?part:base;
    const Frame &out=back?base:part;
    int i=back?w:original, j=back?original:w;
    if (k<19) out.q[19*j+k]=in.q[19*i+k];
    if (k<18) {
        out.v[18*j+k]=in.v[18*i+k];
        out.acc[18*j+k]=in.acc[18*i+k];
        out.warm[18*j+k]=in.warm[18*i+k];
    }
    if(k==0) out.time[j]=in.time[i];
    if(!back) {
        if(k<12) dst.a[12*j+k]=src.a[12*i+k];
        if(k==0) {dst.bias[j]=src.bias[i]; dst.down[j]=src.down[i];}
    } else {
        if(k<12) out.control[12*j+k]=in.control[12*i+k];
        for(int u=k;u<base.wrench;u+=32) out.force[base.wrench*j+u]=in.force[base.wrench*i+u];
        for(int u=k;u<40;u+=32)
            out.feet[(u/4*out.width+j)*4+u%4]=in.feet[(u/4*in.width+i)*4+u%4];
        if(k<20) out.xy[(k/2*out.width+j)*2+k%2]=in.xy[(k/2*in.width+i)*2+k%2];
    }
}

extern "C" int partition_go2(const uint8_t *mask,int *ids,int *bad,int lanes,int shift,cudaStream_t stream) {
    if(lanes<1 || lanes>8 || shift<0 || shift>=lanes) return int(cudaErrorInvalidValue);
    partition512<<<lanes,512,0,stream>>>(mask,ids,bad,shift);
    return int(cudaPeekAtLastError());
}

extern "C" int transfer_go2(int back,const Frame *base,const Frame *part,const Action *src,
                           const Action *dst,const int *ids,cudaStream_t stream) {
    if(part->width>base->width || part->width<=0 || base->wrench!=part->wrench) return int(cudaErrorInvalidValue);
    int blocks=(part->width+3)/4;
    if(back) move_frame<true><<<blocks,128,0,stream>>>(*base,*part,*src,*dst,ids);
    else move_frame<false><<<blocks,128,0,stream>>>(*base,*part,*src,*dst,ids);
    return int(cudaPeekAtLastError());
}
