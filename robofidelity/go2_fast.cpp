/* C interface of go2_fast.h for tests and for the CPU lane.
   Build: c++ -std=c++17 -O3 -march=native -ffp-contract=fast -fPIC -shared go2_fast.cpp -o go2_fast.so */
#include "go2_fast_fill.h"

template <class R> static void many(const double* model, const int* link, int nbox, double h, double tol, int iters, int n, int steps,
                                    double* q, double* v, double* warm, const double* ctrl, const double* down, double* force, double* clear, long* count) {
  go2::Model<R> m; fill(m, model, link, nbox);
  go2::Options<R> o{R(h), R(tol), iters};
  for (int w = 0; w < n; w++) {
    go2::State<R> s; go2::Out<R> out; R u[12]; double low = 1e9;
    for (int i = 0; i < 19; i++) s.q[i] = R(q[19*w+i]);
    for (int i = 0; i < 18; i++) { s.v[i] = R(v[18*w+i]); s.warm[i] = R(warm[18*w+i]); }
    for (int i = 0; i < 12; i++) u[i] = R(ctrl[12*w+i]);
    for (int k = 0; k < steps; k++) {
      go2::step(m, o, s, u, R(down[w]), out);
      if (out.clearance < low) low = out.clearance;
      count[0] += out.iterations; count[1]++; count[2] += out.contacts; count[3] += out.limits;
    }
    for (int i = 0; i < 19; i++) q[19*w+i] = s.q[i];
    for (int i = 0; i < 18; i++) { v[18*w+i] = s.v[i]; warm[18*w+i] = s.warm[i]; }
    for (int i = 0; i < 4; i++) force[4*w+i] = out.foot_force[i];
    clear[w] = low;
  }
}

extern "C" {
void go2_many_d(const double* model, const int* link, int nbox, double h, double tol, int iters, int n, int steps, double* q, double* v, double* warm,
                const double* ctrl, const double* down, double* force, double* clear, long* count) {
  many<double>(model, link, nbox, h, tol, iters, n, steps, q, v, warm, ctrl, down, force, clear, count);
}
void go2_many_f(const double* model, const int* link, int nbox, double h, double tol, int iters, int n, int steps, double* q, double* v, double* warm,
                const double* ctrl, const double* down, double* force, double* clear, long* count) {
  many<float>(model, link, nbox, h, tol, iters, n, steps, q, v, warm, ctrl, down, force, clear, count);
}
}
