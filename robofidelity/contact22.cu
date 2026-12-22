// Primal dense Newton subproblem with heterogeneous system dimensions in one grid.
// A single CTA owns its iterate, Cholesky factor, line search and termination.
// Equations use MuJoCo M, smooth acceleration, efc_J, -aref, D and frictionloss.
// Type 0 = equality, 1/2 = dry friction, 3..6 = one-sided (including pyramid facets).
// Elliptic cones and unsupported dimensions stay on the original solver.
#include <cuda_runtime.h>
#include <math.h>

namespace rf {
constexpr int N=48, R=256, T=128;
struct Batch {
  int count;
  const int *size, *rows, *type, *limit;
  const double *M,*smooth,*J,*ref,*D,*loss,*tol;
  double *out;
  int *status,*iters;
};

__device__ double penalty(double z, double d, double cap, int kind, double &g, double &h) {
  if (kind>=3 && z>=0.) { g=h=0.;return 0.; }
  if ((kind==1 || kind==2) && fabs(z)*d>=cap) {
    g=copysign(cap,z); h=0.;
    return cap*(fabs(z)-0.5*cap/d);
  }
  g=d*z; h=d; return 0.5*z*g;
}

__device__ double cost(const Batch &b,int w,int n,int m,const double *x,
                       double *der,double *curv,double *scratch) {
  int t=threadIdx.x;
  double v=0.;
  if(t<n) {
    double y=0.;
    for(int j=0;j<n;j++) y+=b.M[(w*N+t)*N+j]*(x[j]-b.smooth[w*N+j]);
    v=0.5*y*(x[t]-b.smooth[w*N+t]);
  }
  for(int k=t;k<m;k+=T) {
    const int a=w*R+k;
    double z=-b.ref[a];
    for(int j=0;j<n;j++) z+=b.J[a*N+j]*x[j];
    v+=penalty(z,b.D[a],b.loss[a],b.type[a],der[k],curv[k]);
  }
  scratch[t]=v;
  __syncthreads();
  for(int d=T/2;d>0;d>>=1) {
    if(t<d) scratch[t]+=scratch[t+d];
    __syncthreads();
  }
  double answer=scratch[0];
  __syncthreads();
  return answer;
}

__global__ void newton(Batch b) {
  int w=blockIdx.x,t=threadIdx.x,n=b.size[w],m=b.rows[w];
  __shared__ double x[N],v[N],g[N],p[N],h[N*N],der[R],curv[R],s[T],slope;
  __shared__ int stop;
  if(!t){stop=0;b.iters[w]=0;b.status[w]=1;}
  __syncthreads();
  if(n<1||n>N||m<0||m>R||b.limit[w]<1||b.limit[w]>128||
     !isfinite(b.tol[w])||b.tol[w]<=0.) {if(!t)b.status[w]=2;return;}
  for(int k=t;k<m;k+=T) {
    int a=w*R+k;
    if(b.type[a]<0||b.type[a]>6||!(b.D[a]>0.)||!isfinite(b.D[a])||b.loss[a]<0.)atomicExch(&stop,2);
  }
  if(t<n)x[t]=b.smooth[w*N+t];
  __syncthreads();
  if(stop){if(!t)b.status[w]=stop;return;}
  for(int step=0;step<=b.limit[w];step++) {
    double f0=cost(b,w,n,m,x,der,curv,s);
    if(t<n) {
      double y=0.;
      for(int j=0;j<n;j++) y+=b.M[(w*N+t)*N+j]*(x[j]-b.smooth[w*N+j]);
      for(int k=0;k<m;k++)y+=b.J[(w*R+k)*N+t]*der[k];
      g[t]=y;
    }
    __syncthreads();
    if(!t) {
      double worst=0.;
      for(int i=0;i<n;i++)worst=fmax(worst,fabs(g[i]));
      b.iters[w]=step;
      if(!isfinite(f0))stop=3;
      else if(worst<=b.tol[w])stop=-1;
      else if(step==b.limit[w])stop=1;
    }
    __syncthreads();
    if(stop)break;
    for(int a=t;a<n*n;a+=T) {
      int i=a/n,j=a%n;
      if(i<j)continue;
      double y=b.M[(w*N+i)*N+j];
      for(int k=0;k<m;k++) {
        const double *row=b.J+(w*R+k)*N;
        y+=row[i]*curv[k]*row[j];
      }
      h[i*N+j]=y;
    }
    __syncthreads();
    for(int j=0;j<n;j++) {
      if(t==0) {
        double diag=h[j*N+j];
        for(int k=0;k<j;k++)diag-=h[j*N+k]*h[j*N+k];
        if(!(diag>0.)||!isfinite(diag))stop=3;
        h[j*N+j]=sqrt(diag);
      }
      __syncthreads();
      if(t>j && t<n) {
        double y=h[t*N+j];
        for(int k=0;k<j;k++)y-=h[t*N+k]*h[j*N+k];
        h[t*N+j]=y/h[j*N+j];
      }
      __syncthreads();
    }
    if(stop)break;
    if(!t){
      for(int i=0;i<n;i++) {
        double y=-g[i];for(int k=0;k<i;k++) y-=h[i*N+k]*p[k];
        p[i]=y/h[i*N+i];
      }
      slope=0.;
      for(int i=n-1;i>=0;i--) {
        double y=p[i];for(int k=i+1;k<n;k++) y-=h[k*N+i]*p[k];
        p[i]=y/h[i*N+i];slope+=g[i]*p[i];
      }
    }
    __syncthreads();
    bool accepted=false;
    for(int k=0;k<25;k++) {
      double a=ldexp(1.,-k);
      if(t<n)v[t]=x[t]+a*p[t];
      __syncthreads();
      double f=cost(b,w,n,m,v,der,curv,s);
      if(isfinite(f)&&f<=f0+1e-4*a*slope+2e-14*(1.+fabs(f0))) {
        if(t<n)x[t]=v[t];
        accepted=true;
        break;
      }
    }
    __syncthreads();
    if(!accepted){if(!t)stop=4;}
    __syncthreads();
    if(stop)break;
  }
  if(t<n)b.out[w*N+t]=x[t];
  if(!t)b.status[w]=stop==-1?0:stop;
}
}
extern "C" int rf_newton(const rf::Batch* batch,void* stream) {
  if(!batch || batch->count<1)return int(cudaErrorInvalidValue);
  rf::newton<<<batch->count,rf::T,0,static_cast<cudaStream_t>(stream)>>>(*batch);
  return int(cudaGetLastError());
}
