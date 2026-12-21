// D54 Go2: one native submission per action. Keep MJWarp's pinned Newton graphs.
// A warp moves one complete world. H and L have disjoint data and trace buffers.
#include "cost_pack.cu"

struct Limits8 {
    const float *neutral, *scale, *lo, *hi, *jl, *jh;
    int trunk;
};
struct Outputs8 {
    float *up;
    uint8_t *fall, *bad, *invalid;
    int *warnings;
};

__global__ void import8(Frame all, Frame batch, Action src, Limits8 l, const int *ids,
                        const int *bad, int *warning) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)>>5, a=threadIdx.x&31;
    if (i>=batch.width || *bad) return;
    int w=ids[i];
    if(a<19) batch.q[i*19+a]=all.q[w*19+a];
    if(a<18) {
        batch.v[i*18+a]=all.v[w*18+a];
        batch.acc[i*18+a]=all.acc[w*18+a];
        batch.warm[i*18+a]=all.warm[w*18+a];
    }
    if(a<12) {
        // PyTorch applies separate rounded multiply and adds. Never contract these.
        float u=__fadd_rn(l.neutral[a],__fmul_rn(l.scale[a],src.a[12*w+a]));
        if(a%3==0) u=__fadd_rn(u,src.bias[w]);
        batch.control[i*12+a]=fminf(l.hi[a],fmaxf(l.lo[a],u));
    }
    for(int j=a;j<all.wrench;j+=32)
        batch.force[i*batch.wrench+j]=(j==6*l.trunk+2)?-src.down[w]:all.force[w*all.wrench+j];
    if(!a) {batch.time[i]=all.time[w];warning[i]=0;}
}

__global__ void export8(Frame all, Frame batch, Limits8 l, const int *ids, const int *bad,
                        const int *warning, Outputs8 dst) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)>>5, a=threadIdx.x&31;
    if(i>=batch.width || *bad) return;
    int w=ids[i];
    float q=a<19?batch.q[i*19+a]:0.f;
    float v=a<18?batch.v[i*18+a]:0.f;
    if(a<19) all.q[w*19+a]=q;
    if(a<18) {
        all.v[w*18+a]=v;
        all.acc[w*18+a]=batch.acc[i*18+a];
        all.warm[w*18+a]=batch.warm[i*18+a];
    }
    if(a<12) all.control[w*12+a]=batch.control[i*12+a];
    for(int j=a;j<all.wrench;j+=32) all.force[w*all.wrench+j]=batch.force[i*batch.wrench+j];
    for(int j=a;j<40;j+=32) all.feet[(j/4*all.width+w)*4+j%4]=batch.feet[(j/4*batch.width+i)*4+j%4];
    if(a<20) all.xy[(a/2*all.width+w)*2+a%2]=batch.xy[(a/2*batch.width+i)*2+a%2];
    bool violation=a>=7 && a<19 && (q<l.jl[a-7] || q>l.jh[a-7]);
    bool any_limit=__any_sync(0xffffffffu,violation);
    bool any_invalid=__any_sync(0xffffffffu,!isfinite(q)||!isfinite(v));
    float x=__shfl_sync(0xffffffffu,q,4), y=__shfl_sync(0xffffffffu,q,5);
    if(!a) {
        all.time[w]=batch.time[i];
        float u=__fsub_rn(1.f,__fmul_rn(2.f,__fadd_rn(__fmul_rn(x,x),__fmul_rn(y,y))));
        dst.up[w]=u;
        dst.fall[w]=(batch.q[19*i+2]<.12f || u<.36f);
        dst.bad[w]=any_limit;dst.invalid[w]=any_invalid;dst.warnings[w]=warning[i];
    }
}

// mode 0 serialized, 1 fork/join, 2 shared 5+5, 3 wavefront (interleave launch pairs).
#define RF8_TRY(call) do {cudaError_t status=(call);if(status!=cudaSuccess)return int(status);}while(0)
extern "C" int blend_submit(const Frame *all,const Frame *h,const Frame *l,const Action *src,
             const Limits8 *limits,const uint8_t *mask,int *ids,int *bad,int *hw,int *lw,
             Outputs8 *dst,cudaGraphExec_t hg,cudaGraphExec_t lg,cudaStream_t master,cudaStream_t side,
             cudaEvent_t start,cudaEvent_t join,int k,int repeat,int mode) {
    int n=all->width;
    if(n<512||n>4096||n%512||k<=0||k>=n||mode<0||mode>3||(repeat!=10 && repeat!=5)
       ||h->wrench!=all->wrench||6*limits->trunk+2>=all->wrench||limits->trunk<0
       || !hg || (mode==2?h->width!=n:(!lg||h->width!=k||l->width!=n-k||l->wrench!=all->wrench)))
        return int(cudaErrorInvalidValue);
    split_variable<<<1,512,0,master>>>(mask,ids,bad,n,k);
    RF8_TRY(cudaPeekAtLastError());
    bool concurrent=mode==1||mode==3;
    cudaStream_t second=concurrent?side:master;
    if(concurrent) {
        RF8_TRY(cudaEventRecord(start,master));
        RF8_TRY(cudaStreamWaitEvent(side,start,0));
    }
    import8<<<(h->width+3)/4,128,0,master>>>(*all,*h,*src,*limits,ids,bad,hw);
    if(mode!=2) import8<<<(l->width+3)/4,128,0,second>>>(*all,*l,*src,*limits,ids+k,bad,lw);
    RF8_TRY(cudaPeekAtLastError());
    if(mode==3) {
        for(int j=0;j<repeat;++j) {
            RF8_TRY(cudaGraphLaunch(hg,master)); RF8_TRY(cudaGraphLaunch(lg,second));
        }
    } else {
        for(int j=0;j<repeat;++j) RF8_TRY(cudaGraphLaunch(hg,master));
        if(mode!=2) for(int j=0;j<repeat;++j) RF8_TRY(cudaGraphLaunch(lg,second));
    }
    export8<<<(h->width+3)/4,128,0,master>>>(*all,*h,*limits,ids,bad,hw,*dst);
    if(mode!=2) export8<<<(l->width+3)/4,128,0,second>>>(*all,*l,*limits,ids+k,bad,lw,*dst);
    RF8_TRY(cudaPeekAtLastError());
    if(concurrent) {
        RF8_TRY(cudaEventRecord(join,side));
        RF8_TRY(cudaStreamWaitEvent(master,join,0));
    }
    return 0;
}
