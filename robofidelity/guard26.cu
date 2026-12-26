// Guarded Go2 CUDA actions. Every discrete pre-step pose is tested in the trunk frame.
// Candidate contacts never reuse a partial state. Python replays the full action from its parent.
#include "warp23.cu"

namespace rf26 {
using M = go2::Model<float>;

__device__ inline int parent(int b) { return b ? ((b-1)%3 ? b-1 : 0) : -1; }
__device__ inline float3 rotate(const float* a, float3 v, float c, float s) {
    float h=(a[0]*v.x+a[1]*v.y+a[2]*v.z)*(1.f-c);
    return make_float3(c*v.x+h*a[0]+s*(a[1]*v.z-a[2]*v.y),
                       c*v.y+h*a[1]+s*(a[2]*v.x-a[0]*v.z),
                       c*v.z+h*a[2]+s*(a[0]*v.y-a[1]*v.x));
}
__device__ inline float3 column(const float* rot,float r) {
    return make_float3(rot[0]*r,rot[3]*r,rot[6]*r);
}

// One warp over the 27 body shapes and 4 foot spheres. Intersections of conservative
// AABBs are ambiguous, even if exact narrow phase would find a positive distance.
__global__ void guard(const M* m,int n,const int* sub,const float* tape,const int* it,int* flags) {
    const int i=(blockIdx.x*blockDim.x+threadIdx.x)/32, g=threadIdx.x&31, t=blockIdx.y;
    if (i>=n || t>=10*sub[i] || it[i]<0) return;
    const bool regular=g<27;
    const int foot=regular?0:(g-27)%4;
    const int b=regular?m->boxlink[g]:3+foot*3;
    const float* offset=regular?m->box[g]:m->foot[foot];
    float3 p=make_float3(offset[0],offset[1],offset[2]);
    float3 x=make_float3(0,0,0),y=x,z=x;
    if (regular) {
        x=column(m->boxrot[g],m->half[g][0]);
        y=column(m->boxrot[g]+1,m->half[g][1]);
        z=column(m->boxrot[g]+2,m->half[g][2]);
    }
    for(int joint=b;joint>0;joint=parent(joint)){
        float c,s;
        sincosf(tape[(t*12+joint-1)*n+i],&s,&c);
        const float* a=m->axis[joint];
        p=rotate(a,p,c,s);
        p.x+=m->offset[joint][0]; p.y+=m->offset[joint][1]; p.z+=m->offset[joint][2];
        x=rotate(a,x,c,s); y=rotate(a,y,c,s); z=rotate(a,z,c,s);
    }
    // Margin is in boxround, including the capsule/sphere radius. Add 0.1 mm per shape.
    float round=(regular?m->boxround[g]:m->radius[foot])+1e-4f;
    float rx=fabsf(x.x)+fabsf(y.x)+fabsf(z.x)+round;
    float ry=fabsf(x.y)+fabsf(y.y)+fabsf(z.y)+round;
    float rz=fabsf(x.z)+fabsf(y.z)+fabsf(z.z)+round;
    int hit=(!isfinite(p.x+p.y+p.z+rx+ry+rz))?2:0;
    // For 31 shapes this cyclic enumeration covers 31*15=465 unordered pairs exactly once.
    // Exclude pairs on the same welded body and on a direct non-world parent.
    for(int k=1;k<=15;k++) {
        int h=(g+k)%31;
        int other=__shfl_sync(0xffffffffu,b,h);
        float dx=fabsf(p.x-__shfl_sync(0xffffffffu,p.x,h));
        float dy=fabsf(p.y-__shfl_sync(0xffffffffu,p.y,h));
        float dz=fabsf(p.z-__shfl_sync(0xffffffffu,p.z,h));
        float ax=rx+__shfl_sync(0xffffffffu,rx,h);
        float ay=ry+__shfl_sync(0xffffffffu,ry,h);
        float az=rz+__shfl_sync(0xffffffffu,rz,h);
        if(g<31 && b!=other && b!=parent(other) && parent(b)!=other &&
           dx<=ax && dy<=ay && dz<=az) hit|=1;
    }
    int any=__reduce_or_sync(0xffffffffu,hit);
    if(!g && any) atomicOr(flags+i,any);
}

__global__ void scalar(const M* m,Job j,const int* order,int count,float* tape,int* flags) {
    const int a=blockIdx.x*blockDim.x+threadIdx.x;
    if(a>=count) return;
    const int i=order?order[a]:a;
    go2::State<float> s; go2::Out<float> out;
    float u[12],low=1e9f;
    int sub=j.sub[i],spent=0,fail=0;
    if(!(sub==10||sub==5||sub==4||sub==2||sub==1)){j.newton[i]=-1;flags[i]=2;return;}
    for(int k=0;k<19;k++)s.q[k]=j.q[19*i+k];
    for(int k=0;k<18;k++){s.v[k]=j.v[18*i+k];s.warm[k]=j.warm[18*i+k];}
    for(int k=0;k<12;k++)u[k]=j.ctrl[12*i+k];
    const go2::Options<float> opt{0.002f/sub,j.tolerance,j.limit};
    for(int h=0;h<10;h++){
        for(int t=0;t<sub;t++){
            for(int k=0;k<12;k++)tape[((h*sub+t)*12+k)*j.n+i]=s.q[k+7];
            go2::step(*m,opt,s,u,j.down[i],out);
            low=fminf(low,out.clearance);
            spent+=out.iterations;
            if(out.iterations>=j.limit)fail|=4;
        }
        int k=h*j.n+i;
        for(int l=0;l<2;l++){j.xy[2*k+l]=s.v[l];j.pos[2*k+l]=s.q[l];}
        for(int l=0;l<4;l++)j.load[4*k+l]=out.foot_force[l];
    }
    for(int k=0;k<19;k++)j.q[19*i+k]=s.q[k];
    for(int k=0;k<18;k++){j.v[18*i+k]=s.v[k];j.warm[18*i+k]=s.warm[k];}
    j.clear[i]=low;
    j.newton[i]=spent;
    flags[i]=fail|(low<=j.margin?8:0);
}

__global__ void warp(const M* m,Job j,const int* order,float* tape,int* flags) {
    __shared__ cooperative::World w;
    const int i=order?order[blockIdx.x]:blockIdx.x,lane=threadIdx.x,sub=j.sub[i];
    if(!(sub==10||sub==5||sub==4||sub==2||sub==1)){
        if(!lane){j.newton[i]=-1;flags[i]=2;}
        return;
    }
    if(lane<19)w.s.q[lane]=j.q[i*19+lane];
    if(lane<18){w.s.v[lane]=j.v[i*18+lane];w.s.warm[lane]=j.warm[i*18+lane];}
    if(!lane){w.steps=0;w.clearance=1e9f;}
    __syncwarp();
    int fail=0;
    const go2::Options<float> opt{0.002f/sub,j.tolerance,j.limit};
    for(int h=0;h<10;h++){
        for(int t=0;t<sub;t++){
            if(lane<12)tape[((h*sub+t)*12+lane)*j.n+i]=w.s.q[lane+7];
            int before=w.steps;
            __syncwarp();
            if(!cooperative::advance(*m,opt,w,j.ctrl+i*12,j.down[i],lane)){
                if(!lane){j.newton[i]=-2;flags[i]=2;}
                return;
            }
            if(w.steps-before>=j.limit)fail|=4;
        }
        int k=h*j.n+i;
        if(lane<2){j.xy[k*2+lane]=w.s.v[lane];j.pos[k*2+lane]=w.s.q[lane];}
        if(lane<4)j.load[k*4+lane]=w.fz[lane];
        __syncwarp();
    }
    if(lane<19)j.q[i*19+lane]=w.s.q[lane];
    if(lane<18){j.v[i*18+lane]=w.s.v[lane];j.warm[i*18+lane]=w.s.warm[lane];}
    if(!lane){j.clear[i]=w.clearance;j.newton[i]=w.steps;flags[i]=fail|(w.clearance<=j.margin?8:0);}
}
}

extern "C" int rf_checked26(const void* model,int n,int mode,const int* order,const int* sub,
    float* q,float* v,float* warm,const float* ctrl,const float* down,float* xy,float* pos,
    float* load,float* clear,int* it,float* tape,int* flags,void* stream) {
    if(!model||!sub||!flags||!tape||n<=0||n%512)return int(cudaErrorInvalidValue);
    const auto* m=(const rf26::M*)model;
    Job j{n,30,1e-8f,1e-3f,sub,q,v,warm,ctrl,down,xy,pos,load,nullptr,nullptr,clear,it};
    const auto s=(cudaStream_t)stream;
    if(mode==0){
        rf26::scalar<<<n/256,256,0,s>>>(m,j,nullptr,n,tape,flags);
    }else if(mode==1){
        rf26::warp<<<n,32,0,s>>>(m,j,nullptr,tape,flags);
    }else if(mode==2 && order){
        rf26::warp<<<n/4,32,0,s>>>(m,j,order,tape,flags);
        rf26::scalar<<<(3*n/4+255)/256,256,0,s>>>(m,j,order+n/4,3*n/4,tape,flags);
    }else if(mode==3 && order){
        rf26::scalar<<<(3*n/4+255)/256,256,0,s>>>(m,j,order+n/4,3*n/4,tape,flags);
        return cudaGetLastError();
    }else if(mode==4 && order){
        rf26::warp<<<n/4,32,0,s>>>(m,j,order,tape,flags);
        return cudaGetLastError();
    }else if(mode!=5)return int(cudaErrorInvalidValue);
    if(auto err=cudaGetLastError()) return err;
    rf26::guard<<<dim3((n+7)/8,100),256,0,s>>>(m,n,sub,tape,it,flags);
    return cudaGetLastError();
}
