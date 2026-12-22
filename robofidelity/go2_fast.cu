/* The dedicated Go2 step on the GPU: one thread per world, one launch per 20 ms action, private step count per world.

   Not a replacement of the whole engine. A world whose clearance falls below the margin, or that MJWarp's collision pass
   finds in any contact other than foot on floor, has to repeat the action on the general path (see go2_lane.cpp for the
   tested CPU version of that rule). q, v and warm may point straight at qpos, qvel and qacc_warmstart of an MJWarp Data.

   nvcc -std=c++17 -O3 -arch=sm_120 --shared -Xcompiler=-fPIC go2_fast.cu -o go2_fast_gpu.so
   See the separate host and device receipts. Unsupported contacts require the general solver. */
#ifdef __CUDACC_RTC__
#include "go2_fast.h"
#else
#include "go2_fast_fill.h"
#include <cuda_runtime.h>
#endif

struct Job {
  int n, limit; float tolerance, margin;
  const int* sub;                       // physics steps per 2 ms, one per world: 10 is 0.2 ms, 2 is 1 ms, 1 is 2 ms
  float *q, *v, *warm; const float *ctrl, *down;
  float *xy, *pos, *load;               // (10, n, 2), (10, n, 2), (10, n, 4)
  const int* caps; const float* tolerances;
  float* clear; int* newton;            // smallest clearance and Newton iterations of the action
};

extern "C" __global__ void go2_action_kernel(const go2::Model<float>* m, Job j) {
  const int w = blockIdx.x*blockDim.x+threadIdx.x;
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

#ifndef __CUDACC_RTC__
extern "C" {
/* flat and link come from go2_fast.py::constants. Returns a device pointer, or null with the CUDA error in *code. */
void* go2_gpu_model(const double* flat, const int* link, int nbox, int* code) {
  go2::Model<float> h; fill(h, flat, link, nbox); void* d = nullptr;
  *code = cudaMalloc(&d, sizeof h); if (!*code) *code = cudaMemcpy(d, &h, sizeof h, cudaMemcpyHostToDevice);
  return *code ? nullptr : d;
}
int go2_gpu_action(const void* model, int n, int limit, float tolerance, float margin, const int* sub, float* q, float* v, float* warm, const float* ctrl,
                   const float* down, float* xy, float* pos, float* load, float* clear, int* newton, void* stream) {
  Job j{n, limit, tolerance, margin, sub, q, v, warm, ctrl, down, xy, pos, load, nullptr, nullptr, clear, newton};
  const int width = 256;
  go2_action_kernel<<<(n+width-1)/width, width, 0, (cudaStream_t)stream>>>((const go2::Model<float>*)model, j);
  return cudaGetLastError();
}
// A diagnostic ABI: caller must replay flagged or unsupported contacts on the general solver.
int go2_private(const void* model, int n, const int* sub, const int* caps, const float* tol,
                float* q, float* v, float* warm, const float* ctrl, const float* down, float* xy,
                float* pos, float* load, float* clear, int* it, void* stream) {
  if (!model || n<=0 || !sub || !caps || !tol) return int(cudaErrorInvalidValue);
  Job j{n,0,0.f,1e-3f,sub,q,v,warm,ctrl,down,xy,pos,load,caps,tol,clear,it};
  go2_action_kernel<<<(n+255)/256,256,0,(cudaStream_t)stream>>>((const go2::Model<float>*)model,j);
  return cudaGetLastError();
}
}
#endif
