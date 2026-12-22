/* One 20 ms action for n independent Go2 worlds on MuJoCo C. Ten 2 ms readings, `sub` physics steps in each.
   Foot load is read as studies/adaptive/collect.py does: contact force of the last step, world z, sign by geom order.
   Build: cc -O3 -fPIC -shared -I<mujoco>/include go2_action.c -o go2_action.so -L<mujoco> -l:libmujoco.so.4.0.0 -Wl,-rpath,<mujoco> */
#include <mujoco/mujoco.h>
#include <string.h>
int go2_action(const mjModel* m, mjData** ds, const unsigned char* live, int n, const double* ctrl, const double* down,
                int trunk, const int* feet, int sub, float* xy, float* pos, float* fz, double* q, double* v, long* count) {
  mjtNum six[6];
  for (int i = 0; i < n; i++) {
    if (!live[i]) continue;
    mjData* d = ds[i];
    memcpy(d->ctrl, ctrl+12*i, 12*sizeof(double));
    d->xfrc_applied[6*trunk+2] = -down[i];
    for (int h = 0; h < 10; h++) {
      for (int s = 0; s < sub; s++) {
        mj_step(m, d);
        // MuJoCo can reset unstable states back to finite values. Preserve the first failing world.
        if (d->warning[mjWARN_BADQPOS].number || d->warning[mjWARN_BADQVEL].number ||
            d->warning[mjWARN_BADQACC].number || d->warning[mjWARN_BADCTRL].number)
          return 1 + (i*10+h)*sub+s;
        count[0] += d->solver_niter[0];
        count[1]++;
      }
      float* a = xy+2*(h*n+i);
      float* b = pos+2*(h*n+i);
      a[0] = (float)d->qvel[0]; a[1] = (float)d->qvel[1];
      b[0] = (float)d->qpos[0]; b[1] = (float)d->qpos[1];
      double f[4] = {0, 0, 0, 0};
      for (int j = 0; j < d->ncon; j++) {
        const mjContact* c = d->contact+j;
        int ka = -1, kb = -1;
        for (int k = 0; k < 4; k++) {
          if (c->geom[0] == feet[k]) ka = k;
          if (c->geom[1] == feet[k]) kb = k;
        }
        if (ka < 0 && kb < 0) continue;
        mj_contactForce(m, d, j, six);
        double z = six[0]*c->frame[2]+six[1]*c->frame[5]+six[2]*c->frame[8];
        if (kb >= 0) f[kb] += z; else f[ka] -= z;
      }
      for (int k = 0; k < 4; k++) fz[4*(h*n+i)+k] = (float)f[k];
    }
    memcpy(q+19*i, d->qpos, 19*sizeof(double));
    memcpy(v+18*i, d->qvel, 18*sizeof(double));
  }
  return 0;
}
