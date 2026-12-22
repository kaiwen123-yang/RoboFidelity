// Go2 routing experiment. Keep the original action ABI in this translation
// unit for direct comparison. No changes to the deployed solver or its flags.
#include "go2_fast.cu"

// One block per private policy. Warp-local prefix plus sixteen warp totals.
// Map the entire high partition before the low partition, stable in world ID.
// Bad per-policy quotas get an identity map for that policy and a visible flag.
__global__ void route512(const int* sub, int high, int* map, int* bad) {
    const int j = threadIdx.x, i = blockIdx.x, world = i*512+j;
    const int lane = j&31, warp = j>>5;
    const bool take = sub[world] == high;
    const unsigned bits = __ballot_sync(0xffffffffu, take);
    __shared__ int base[17];
    if (!lane) base[warp+1] = __popc(bits);
    __syncthreads();
    if (!j) {
        base[0] = 0;
        for (int k=1; k<=16; ++k) base[k] += base[k-1];
        bad[i] = base[16] != 128;
    }
    __syncthreads();
    const int prior = base[warp] + __popc(bits & ((1u<<lane)-1u));
    const int at = take ? i*128+prior : gridDim.x*128+i*384+j-prior;
    const int plain = j<128 ? i*128+j : gridDim.x*128+i*384+j-128;
    map[base[16]==128 ? at : plain] = world;
}

extern "C" int rf_partition(int n, const int *sub, int high, int *map, int *bad, void* stream) {
    if (n<=0 || n%512 || !map || !bad || !sub) return int(cudaErrorInvalidValue);
    route512<<<n/512,512,0,(cudaStream_t)stream>>>(sub,high,map,bad);
    return cudaGetLastError();
}

// Resolve indirection once. Read world-local inputs and write all eight
// fields at that world's original address. No gather or scatter buffers.
__global__ void routed(const go2::Model<float>* m, Job j, const int* map) {
  const int w = map[blockIdx.x*blockDim.x+threadIdx.x];
  if (w >= j.n) return;
  go2::State<float> s; go2::Out<float> out; float u[12], low = 1e9f; int spent = 0;
  for (int i = 0; i < 19; i++) s.q[i] = j.q[19*w+i];
  for (int i = 0; i < 18; i++) { s.v[i] = j.v[18*w+i]; s.warm[i] = j.warm[18*w+i]; }
  for (int i = 0; i < 12; i++) u[i] = j.ctrl[12*w+i];
  const int sub = j.sub[w], cap = j.caps ? j.caps[w] : j.limit;
  const float tol = j.tolerances ? j.tolerances[w] : j.tolerance;
  if (!(sub==1 || sub==2 || sub==4 || sub==5 || sub==10) || cap<=0 || cap>256 || !(tol>0.f) || !isfinite(tol)) {
    j.clear[w] = -1.f; j.newton[w] = -1; return;
  }
  const go2::Options<float> o{0.002f/sub, tol, cap};
  for (int h = 0; h < 10; h++) {
    for (int k = 0; k < sub; k++) { go2::step(*m, o, s, u, j.down[w], out); low = fminf(low, out.clearance); spent += out.iterations; }
    const int at = h*j.n+w;
    j.xy[2*at] = s.v[0]; j.xy[2*at+1] = s.v[1]; j.pos[2*at] = s.q[0]; j.pos[2*at+1] = s.q[1];
    for (int f = 0; f < 4; f++) j.load[4*at+f] = out.foot_force[f];
  }
  for (int i = 0; i < 19; i++) j.q[19*w+i] = s.q[i];
  for (int i = 0; i < 18; i++) { j.v[18*w+i] = s.v[i]; j.warm[18*w+i] = s.warm[i]; }
  j.clear[w] = low; j.newton[w] = spent;
}


extern "C" int rf_routed(const void* model, int n, const int* map, const int* sub,
    float* q, float* v, float* warm, const float* ctrl, const float* down, float* xy,
    float* pos, float* load, float* clear, int* it, void* stream) {
    if (!model || !map || n<=0 || n%512) return int(cudaErrorInvalidValue);
    Job j{n,30,1e-8f,1e-3f,sub,q,v,warm,ctrl,down,xy,pos,load,nullptr,nullptr,clear,it};
    routed<<<n/256,256,0,(cudaStream_t)stream>>>((const go2::Model<float>*)model,j,map);
    return cudaGetLastError();
}
