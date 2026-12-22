// Each stream independently compacts its own class of worlds. Only static
// proposal counts cross the host interface. The issued mask stays on device.
#include "blend21.cu"

struct Schedule22 { int high[9]; };

template<bool fine>
__global__ void classify_and_import(Frame all, Frame dst, Action src, Limits8 lim,
             const uint8_t *mask, int *ids, int *bad, int *warning, Schedule22 slots) {
    // One CTA per 16 input worlds. The 16 ballots cover the whole 512-world
    // learner, so every tile can derive stable positions without a grid fence.
    int t=threadIdx.x, lane=t&31, warp=t>>5;
    int owner=blockIdx.x>>5, base=owner*512;
    int hi=slots.high[owner], quota=slots.high[owner+1]-hi;
    if ((fine && quota==0)||(!fine && quota==512)) return;
    __shared__ unsigned ballots[16];
    __shared__ int ranks[17];
    #pragma unroll
    for(int pass=0;pass<2;++pass) {
        unsigned v=__ballot_sync(0xffffffffu,mask[base+256*pass+t]!=0);
        if(!lane)ballots[8*pass+warp]=v;
    }
    __syncthreads();
    if(!warp) {
        int n=lane<16?__popc(ballots[lane]):0;
        #pragma unroll
        for(int d=1;d<=8;d*=2) {
            int q=__shfl_up_sync(0xffffffffu,n,d);
            if(lane>=d)n+=q;
        }
        if(lane<16)ranks[lane+1]=n;
        if(!lane)ranks[0]=0;
    }
    __syncthreads();
    if(ranks[16]!=quota) {
        if(!t)atomicExch(bad,1);
        return;
    }
    #pragma unroll
    for(int pass=0;pass<2;++pass) {
        int row=16*(blockIdx.x&31)+8*pass+warp;
        unsigned word=ballots[row>>5];
        bool selected=((word>>(row&31))&1u)!=0;
        if(selected!=fine)continue;
        int ahead=ranks[row>>5]+__popc(word&((1u<<(row&31))-1u));
        int i=fine?hi+ahead:base-hi+row-ahead;
        int w=base+row;
        if(!lane) {ids[i]=w;dst.time[i]=all.time[w];warning[i]=0;}
        if(lane<19)dst.q[19*i+lane]=all.q[19*w+lane];
        if(lane<18) {
            dst.v[18*i+lane]=all.v[18*w+lane];
            dst.acc[18*i+lane]=all.acc[18*w+lane];
            dst.warm[18*i+lane]=all.warm[18*w+lane];
        }
        if(lane<12) {
            float u=__fadd_rn(lim.neutral[lane],__fmul_rn(lim.scale[lane],src.a[12*w+lane]));
            if(lane%3==0)u=__fadd_rn(u,src.bias[w]);
            dst.control[12*i+lane]=fminf(lim.hi[lane],fmaxf(lim.lo[lane],u));
        }
        for(int j=lane;j<all.wrench;j+=32)
            dst.force[i*dst.wrench+j]=(j==6*lim.trunk+2)?-src.down[w]:all.force[w*all.wrench+j];
    }
}

// Quota validation runs even on pure lanes on the active class's stream.
// Distinct error words avoid races between independent streams.
extern "C" int lanes_submit(const Frame *all,const Frame *h,const Frame *l,const Action *src,
             const Limits8 *limits,const uint8_t *mask,int *ids,int *bad,int *hw,int *lw,
             Outputs8 *dst,cudaGraphExec_t hg,cudaGraphExec_t lg,cudaStream_t master,cudaStream_t side,
             cudaEvent_t start,cudaEvent_t join,int k,int repeat,int mode,const Schedule22 *plan) {
    int n=all->width;
    if(n!=4096 || !plan || k<=0 || k>=n || h->width!=k || l->width!=n-k ||
       !hg || !lg || master==side || h->wrench!=all->wrench || l->wrench!=all->wrench ||
       limits->trunk<0 || 6*limits->trunk+2>=all->wrench || plan->high[0]!=0 ||
       plan->high[8]!=k || (repeat!=5 && repeat!=10) || (mode!=1 && mode!=3))
        return int(cudaErrorInvalidValue);
    for(int i=0;i<8;++i) {
        if(plan->high[i+1]<plan->high[i] || plan->high[i+1]>plan->high[i]+512)
            return int(cudaErrorInvalidValue);
    }
    RF8_TRY(cudaMemsetAsync(bad,0,2*sizeof(int),master));
    RF8_TRY(cudaEventRecord(start,master));
    RF8_TRY(cudaStreamWaitEvent(side,start,0));
    classify_and_import<true><<<256,256,0,master>>>(*all,*h,*src,*limits,mask,ids,bad,hw,*plan);
    RF8_TRY(cudaPeekAtLastError());
    classify_and_import<false><<<256,256,0,side>>>(*all,*l,*src,*limits,mask,ids+k,bad+1,lw,*plan);
    RF8_TRY(cudaPeekAtLastError());
    if(mode==3) {
        for(int j=0;j<repeat;++j) {
            RF8_TRY(cudaGraphLaunch(hg,master));
            RF8_TRY(cudaGraphLaunch(lg,side));
        }
    } else {
        for(int j=0;j<repeat;++j) RF8_TRY(cudaGraphLaunch(hg,master));
        for(int j=0;j<repeat;++j) RF8_TRY(cudaGraphLaunch(lg,side));
    }
    export8<<<(k+3)/4,128,0,master>>>(*all,*h,*limits,ids,bad,hw,*dst);
    RF8_TRY(cudaPeekAtLastError());
    export8<<<(n-k+3)/4,128,0,side>>>(*all,*l,*limits,ids+k,bad+1,lw,*dst);
    RF8_TRY(cudaPeekAtLastError());
    RF8_TRY(cudaEventRecord(join,side));
    RF8_TRY(cudaStreamWaitEvent(master,join,0));
    return 0;
}
