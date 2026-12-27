/* Native paired contact readouts. The same last-step arithmetic as go2_action.c.
   Also accumulate every applied normal+tangential world-z contribution over 2 ms. */
#include <mujoco/mujoco.h>
#include <string.h>
#include <math.h>

int rf_readout27(const mjModel* m, mjData** ds, const unsigned char* live, int n,
                 const double* ctrl, const double* down, int trunk, const int* feet,
                 int sub, float* xy, float* pos, float* fz, double* q, double* v,
                 long* count, float* mean) {
  if (m->nq!=19 || m->nv!=18 || m->nu!=12 || n<1 || sub<1 ||
      fabs(sub*m->opt.timestep-.002)>1.e-12) return -1;
  mjtNum six[6];
  for (int i=0; i<n; ++i) {
    if (!live[i]) continue;
    mjData* d=ds[i];
    memcpy(d->ctrl,ctrl+12*i,12*sizeof(double));
    d->xfrc_applied[6*trunk+2]=-down[i];
    for (int h=0; h<10; ++h) {
      double integral[4]={0,0,0,0};
      float* last=fz+4*(h*n+i);
      for (int s=0; s<sub; ++s) {
        mj_step(m,d);
        if (d->warning[mjWARN_BADQPOS].number || d->warning[mjWARN_BADQVEL].number ||
            d->warning[mjWARN_BADQACC].number || d->warning[mjWARN_BADCTRL].number)
          return 1+(i*10+h)*sub+s;
        count[0]+=d->solver_niter[0];
        count[1]++;
        double force[4]={0,0,0,0};
        for (int j=0; j<d->ncon; ++j) {
          const mjContact* c=d->contact+j;
          int ka=-1,kb=-1;
          for (int k=0; k<4; ++k) {
            if (c->geom[0]==feet[k]) ka=k;
            if (c->geom[1]==feet[k]) kb=k;
          }
          if (ka<0 && kb<0) continue;
          mj_contactForce(m,d,j,six);
          double z=six[0]*c->frame[2]+six[1]*c->frame[5]+six[2]*c->frame[8];
          if (kb>=0) force[kb]+=z; else force[ka]-=z;
        }
        for (int k=0; k<4; ++k) {
          if (!isfinite(force[k])) return -2;
          integral[k]+=force[k]*m->opt.timestep;
          if (s==sub-1) last[k]=(float)force[k];
        }
      }
      for (int k=0; k<4; ++k) mean[4*(h*n+i)+k]=(float)(integral[k]/.002);
      for (int k=0; k<2; ++k) {
        xy[2*(h*n+i)+k]=(float)d->qvel[k];
        pos[2*(h*n+i)+k]=(float)d->qpos[k];
      }
    }
    memcpy(q+19*i,d->qpos,19*sizeof(double));
    memcpy(v+18*i,d->qvel,18*sizeof(double));
  }
  return 0;
}
