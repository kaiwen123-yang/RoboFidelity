/* One 20 ms action for n independent Go2 worlds: dedicated step while only feet touch the ground, MuJoCo C otherwise.
   Same arguments and readings as go2_action.c. Every 2 ms segment starts from a saved state. After the dedicated steps the
   engine's own collision routine looks at the end pose; any contact other than foot on floor, or a geometry that came
   within 1 mm of the plane, discards the segment and repeats it with mj_step. The world stays on mj_step until such
   contacts are gone. count: Newton iterations, steps, segments, segments done by mj_step. */
#include <mujoco/mujoco.h>
#include <string.h>
#include "go2_fast.h"
#include "go2_fast_fill.h"

static bool only_feet(const mjData* d, const int* feet, int floor) {
  for (int j = 0; j < d->ncon; j++) {
    const mjContact* c = d->contact+j;
    int a = c->geom[0], b = c->geom[1]; if (b == floor) { int t = a; a = b; b = t; }
    if (a != floor || (b != feet[0] && b != feet[1] && b != feet[2] && b != feet[3])) return false;
  }
  return true;
}

extern "C" void go2_lane(const mjModel* m, mjData** ds, const unsigned char* live, int n, const double* ctrl, const double* down, int trunk, const int* feet,
                         int sub, float* xy, float* pos, float* fz, double* q, double* v, long* count,
                         const double* model, const int* link, int nbox, int floor, unsigned char* general) {
  go2::Model<double> k; fill(k, model, link, nbox);
  go2::Options<double> o{m->opt.timestep, m->opt.tolerance, m->opt.iterations};
  mjtNum six[6];
  for (int i = 0; i < n; i++) {
    if (!live[i]) continue;
    mjData* d = ds[i];
    memcpy(d->ctrl, ctrl+12*i, 12*sizeof(double));
    d->xfrc_applied[6*trunk+2] = -down[i];
    for (int h = 0; h < 10; h++) {
      double load[4] = {0, 0, 0, 0};
      count[2]++;
      bool done = false;
      if (!general[i]) {
        go2::State<double> s; go2::Out<double> out; double low = 1e9;
        memcpy(s.q, d->qpos, sizeof s.q); memcpy(s.v, d->qvel, sizeof s.v); memcpy(s.warm, d->qacc_warmstart, sizeof s.warm);
        double q0[19]; memcpy(q0, s.q, sizeof q0);
        for (int j = 0; j < sub; j++) { go2::step(k, o, s, ctrl+12*i, down[i], out); count[0] += out.iterations; if (out.clearance < low) low = out.clearance; }
        memcpy(d->qpos, s.q, sizeof s.q);
        mj_kinematics(m, d); mj_comPos(m, d); mj_collision(m, d);
        bool finite = true; for (int j = 0; j < 19; j++) finite = finite && s.q[j]-s.q[j] == 0;
        if (finite && low > 1e-3 && only_feet(d, feet, floor)) {
          memcpy(d->qvel, s.v, sizeof s.v); memcpy(d->qacc_warmstart, s.warm, sizeof s.warm); d->time += sub*o.h;
          for (int j = 0; j < 4; j++) load[j] = out.foot_force[j];
          done = true;
        } else { memcpy(d->qpos, q0, sizeof q0); general[i] = 1; }
      }
      if (!done) {
        count[3]++;
        for (int j = 0; j < sub; j++) { mj_step(m, d); count[0] += d->solver_niter[0]; }
        for (int j = 0; j < d->ncon; j++) {
          const mjContact* c = d->contact+j;
          for (int f = 0; f < 4; f++) {
            if (c->geom[1] != feet[f] && c->geom[0] != feet[f]) continue;
            mj_contactForce(m, d, j, six);
            double z = six[0]*c->frame[2]+six[1]*c->frame[5]+six[2]*c->frame[8];
            if (c->geom[1] == feet[f]) load[f] += z; else load[f] -= z;
            break;
          }
        }
        if (only_feet(d, feet, floor)) general[i] = 0;
      }
      count[1] += sub;
      float *a = xy+2*(h*n+i), *b = pos+2*(h*n+i);
      a[0] = (float)d->qvel[0]; a[1] = (float)d->qvel[1]; b[0] = (float)d->qpos[0]; b[1] = (float)d->qpos[1];
      for (int f = 0; f < 4; f++) fz[4*(h*n+i)+f] = (float)load[f];
    }
    memcpy(q+19*i, d->qpos, 19*sizeof(double));
    memcpy(v+18*i, d->qvel, 18*sizeof(double));
  }
}
