/* One physics step of one Go2 world whose only contacts are feet on a plane.

   Same equations as MuJoCo 4.0.0 for this model: Euler with implicit joint damping, joint friction loss, joint limits,
   elliptic cones of dimension 3, Newton on the primal problem. What is different is the arithmetic. A foot touches the
   ground through its own leg, so the Newton matrix never couples two legs: four 3x3 blocks, one 6x6 base block and
   four 6x3 couplings. One factorisation costs a few hundred operations instead of a dense 18x18 one.

   The step is valid only while every other geometry stays clear of the plane and of the other links. clear() tests the plane.
   Compiles with a C++17 compiler for tests and with nvcc as the body of one thread per world. All state is private to a
   world, so step size, iteration limit and tolerance may differ between worlds of one launch. */
#pragma once
#ifndef __CUDACC_RTC__
#include <math.h>
#endif
#ifdef __CUDACC__
#define RF_HD __host__ __device__ inline
#else
#define RF_HD inline
#endif

namespace go2 {
constexpr int LEGS = 4, NV = 18, NQ = 19;

template <class R> struct Model {
  /* links: 0 trunk, 1+3*leg+k hip, thigh, calf (the welded foot is merged into the calf) */
  R offset[13][3], axis[13][3], mass[13], com[13][3], inertia[13][6];          // inertia about com, body frame: xx yy zz xy xz yz
  R foot[LEGS][3], radius[LEGS];                                               // foot centre in the calf frame
  R armature[12], damping[12], floss[12], invdof[12], lo[12], hi[12], ulo[12], uhi[12], fmax[12], kp, kd;
  R foot_invweight[LEGS], friction, impratio, gravity, plane;
  R con_ref[2], con_imp[5], dof_ref[2], dof_imp[5];
  R trunk_com[3], meaninertia;
  int nbox; R box[28][3], half[28][3], boxrot[28][9]; int boxlink[28];           // plane clearance of the other geometries
  R boxround[28];
};

template <class R> struct Options { R h, tolerance; int iterations; };
template <class R> struct State { R q[NQ], v[NV], warm[NV]; };
template <class R> struct Out { R foot_force[LEGS]; int iterations, contacts, limits; R clearance; };

template <class R> RF_HD R sq(R x) { return x*x; }
template <class R> RF_HD void cross(const R* a, const R* b, R* c) {
  c[0] = a[1]*b[2]-a[2]*b[1]; c[1] = a[2]*b[0]-a[0]*b[2]; c[2] = a[0]*b[1]-a[1]*b[0];
}
template <class R> RF_HD R dot(const R* a, const R* b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
template <class R> RF_HD void mul(const R* m, const R* x, R* y) { for (int i = 0; i < 3; i++) y[i] = m[3*i]*x[0]+m[3*i+1]*x[1]+m[3*i+2]*x[2]; }
template <class R> RF_HD void quat2mat(const R* q, R* m) {
  R w = q[0], x = q[1], y = q[2], z = q[3];
  m[0] = w*w+x*x-y*y-z*z; m[1] = 2*(x*y-w*z); m[2] = 2*(x*z+w*y);
  m[3] = 2*(x*y+w*z); m[4] = w*w-x*x+y*y-z*z; m[5] = 2*(y*z-w*x);
  m[6] = 2*(x*z-w*y); m[7] = 2*(y*z+w*x); m[8] = w*w-x*x-y*y+z*z;
}

/* Spatial quantities use world axes and the trunk origin as common reference point: [rotation, translation]. */
template <class R> struct Inertia { R m, h[3], I[6]; };                           // mass, mass times com, inertia about the reference
template <class R> RF_HD void apply(const Inertia<R>& J, const R* V, R* F) {
  R a[3], b[3];
  F[0] = J.I[0]*V[0]+J.I[3]*V[1]+J.I[4]*V[2]; F[1] = J.I[3]*V[0]+J.I[1]*V[1]+J.I[5]*V[2]; F[2] = J.I[4]*V[0]+J.I[5]*V[1]+J.I[2]*V[2];
  cross(J.h, V+3, a); cross(V, J.h, b);
  for (int i = 0; i < 3; i++) { F[i] += a[i]; F[3+i] = J.m*V[3+i]+b[i]; }
}
template <class R> RF_HD void add(Inertia<R>& a, const Inertia<R>& b) {
  a.m += b.m; for (int i = 0; i < 3; i++) a.h[i] += b.h[i]; for (int i = 0; i < 6; i++) a.I[i] += b.I[i];
}
template <class R> RF_HD R dot6(const R* a, const R* b) { return dot(a, b)+dot(a+3, b+3); }

/* Symmetric arrow matrix: B base 6x6, C[leg] base-by-leg 6x3, L[leg] 3x3. */
template <class R> struct Arrow { R B[6][6], C[LEGS][6][3], L[LEGS][3][3]; };

template <class R> RF_HD void times(const Arrow<R>& A, const R* x, R* y) {
  for (int i = 0; i < 6; i++) { R s = 0; for (int j = 0; j < 6; j++) s += A.B[i][j]*x[j]; y[i] = s; }
  for (int l = 0; l < LEGS; l++) {
    const R* u = x+6+3*l; R* w = y+6+3*l;
    for (int k = 0; k < 3; k++) w[k] = A.L[l][k][0]*u[0]+A.L[l][k][1]*u[1]+A.L[l][k][2]*u[2];
    for (int i = 0; i < 6; i++) {
      y[i] += A.C[l][i][0]*u[0]+A.C[l][i][1]*u[1]+A.C[l][i][2]*u[2];
      for (int k = 0; k < 3; k++) w[k] += A.C[l][i][k]*x[i];
    }
  }
}

/* Solve A x = b. Legs are eliminated first, then the base. Returns false when A is not positive definite. */
template <class R> RF_HD bool solve(const Arrow<R>& A, const R* b, R* x) {
  R S[6][6], r[6], G[LEGS][3][3], W[LEGS][6][3], z[LEGS][3];
  for (int i = 0; i < 6; i++) { r[i] = b[i]; for (int j = 0; j <= i; j++) S[i][j] = A.B[i][j]; }
  for (int l = 0; l < LEGS; l++) {
    const auto& L = A.L[l]; auto& g = G[l];
    if (!(L[0][0] > 0)) return false;
    g[0][0] = 1/sqrt(L[0][0]); g[1][0] = L[1][0]*g[0][0]; g[2][0] = L[2][0]*g[0][0];
    R d = L[1][1]-sq(g[1][0]); if (!(d > 0)) return false;
    g[1][1] = 1/sqrt(d); g[2][1] = (L[2][1]-g[2][0]*g[1][0])*g[1][1];
    d = L[2][2]-sq(g[2][0])-sq(g[2][1]); if (!(d > 0)) return false;
    g[2][2] = 1/sqrt(d);                                                       // diagonal holds reciprocals
    auto fwd = [&](R a0, R a1, R a2, R* o) { o[0] = a0*g[0][0]; o[1] = (a1-g[1][0]*o[0])*g[1][1]; o[2] = (a2-g[2][0]*o[0]-g[2][1]*o[1])*g[2][2]; };
    const R* f = b+6+3*l;
    fwd(f[0], f[1], f[2], z[l]);
    for (int i = 0; i < 6; i++) {
      fwd(A.C[l][i][0], A.C[l][i][1], A.C[l][i][2], W[l][i]);
      r[i] -= dot(W[l][i], z[l]);
      for (int j = 0; j <= i; j++) S[i][j] -= dot(W[l][i], W[l][j]);
    }
  }
  for (int i = 0; i < 6; i++) {
    for (int j = 0; j < i; j++) { R s = S[i][j]; for (int k = 0; k < j; k++) s -= S[i][k]*S[j][k]; S[i][j] = s*S[j][j]; r[i] -= S[i][j]*r[j]; }
    R d = S[i][i]; for (int k = 0; k < i; k++) d -= sq(S[i][k]);
    if (!(d > 0)) return false;
    S[i][i] = 1/sqrt(d); r[i] *= S[i][i];
  }
  for (int i = 5; i >= 0; i--) { R s = r[i]; for (int k = i+1; k < 6; k++) s -= S[k][i]*x[k]; x[i] = s*S[i][i]; }
  for (int l = 0; l < LEGS; l++) {
    R u[3] = {z[l][0], z[l][1], z[l][2]}; const auto& g = G[l]; R* y = x+6+3*l;
    for (int i = 0; i < 6; i++) for (int k = 0; k < 3; k++) u[k] -= W[l][i][k]*x[i];
    y[2] = u[2]*g[2][2]; y[1] = (u[1]-g[2][1]*y[2])*g[1][1]; y[0] = (u[0]-g[1][0]*y[1]-g[2][0]*y[2])*g[0][0];
  }
  return true;
}

template <class R> RF_HD R impedance(const R* s, R pos) {
  R dmin = s[0], dmax = s[1], width = s[2], mid = s[3], power = s[4], x = fabs(pos)/width;
  if (x <= 0) return dmin;
  if (x >= 1) return dmax;
  R y = x <= mid ? pow(x, power)/pow(mid, power-1) : 1-pow(1-x, power)/pow(1-mid, power-1);
  return dmin+y*(dmax-dmin);
}

/* Constraint cost along one direction. Rows: 12 friction losses, up to 12 limits (one per joint), up to 4 contacts. */
template <class R> struct Rows {
  R fD[12], fref[12]; R lD[12], lref[12]; int lsign[12];
  int on[LEGS]; R J[LEGS][3][9], cD[LEGS][3], cref[LEGS][3], mu;
};

template <class R> RF_HD R frictionrow(R D, R f, R x, R& force, R& hess) {
  R lim = f/D;
  if (x <= -lim) { force = f; hess = 0; return f*(-x-R(.5)*lim); }
  if (x >= lim) { force = -f; hess = 0; return f*(x-R(.5)*lim); }
  force = -D*x; hess = D; return R(.5)*D*x*x;
}

/* Elliptic contact: cost, force and, when H is given, the 3x3 Hessian in row space. */
template <class R> RF_HD R cone(const R* D, R mu, R fr, const R* x, R* force, R* H) {
  R N = x[0]*mu, U1 = x[1]*fr, U2 = x[2]*fr, T = sqrt(U1*U1+U2*U2);
  if (H) for (int i = 0; i < 9; i++) H[i] = 0;
  if (N >= mu*T || (T <= 0 && N >= 0)) { force[0] = force[1] = force[2] = 0; return 0; }
  if (mu*N+T <= 0 || (T <= 0 && N < 0)) {
    for (int i = 0; i < 3; i++) { force[i] = -D[i]*x[i]; if (H) H[4*i] = D[i]; }
    return R(.5)*(D[0]*x[0]*x[0]+D[1]*x[1]*x[1]+D[2]*x[2]*x[2]);
  }
  R Dm = D[0]/(mu*mu*(1+mu*mu)), g = N-mu*T;
  force[0] = -Dm*g*mu;
  force[1] = -force[0]/T*U1*fr; force[2] = -force[0]/T*U2*fr;
  if (H) {
    R t = mu*N/(T*T*T), e = mu*mu-mu*N/T;
    H[0] = Dm*mu*mu; H[1] = H[3] = -Dm*mu*fr*mu/T*U1; H[2] = H[6] = -Dm*mu*fr*mu/T*U2;
    H[4] = Dm*fr*fr*(t*U1*U1+e); H[8] = Dm*fr*fr*(t*U2*U2+e); H[5] = H[7] = Dm*fr*fr*t*U1*U2;
  }
  return R(.5)*Dm*g*g;
}

/* First and second derivative of the constraint cost at x+alpha*s, summed over all rows. */
template <class R> RF_HD void slope(const Model<R>& m, const Rows<R>& c, const R* xf, const R* sf, const R (*xc)[3], const R (*sc)[3], R a, R& d1, R& d2) {
  for (int j = 0; j < 12; j++) {
    R f, h; frictionrow(c.fD[j], m.floss[j], xf[j]-c.fref[j]+a*sf[j], f, h); d1 -= f*sf[j]; d2 += h*sf[j]*sf[j];
    if (c.lsign[j]) { R x = c.lsign[j]*(xf[j]+a*sf[j])-c.lref[j]; if (x < 0) { d1 += c.lD[j]*x*c.lsign[j]*sf[j]; d2 += c.lD[j]*sf[j]*sf[j]; } }
  }
  for (int l = 0; l < LEGS; l++) if (c.on[l]) {
    R x[3], f[3], H[9]; for (int i = 0; i < 3; i++) x[i] = xc[l][i]+a*sc[l][i];
    cone(c.cD[l], c.mu, m.friction, x, f, H);
    for (int i = 0; i < 3; i++) { d1 -= f[i]*sc[l][i]; for (int k = 0; k < 3; k++) d2 += sc[l][i]*H[3*i+k]*sc[l][k]; }
  }
}

template <class R> RF_HD void step(const Model<R>& m, const Options<R>& o, State<R>& s, const R* ctrl, R down, Out<R>& out) {
  R *q = s.q, *v = s.v;
  R nq = 1/sqrt(q[3]*q[3]+q[4]*q[4]+q[5]*q[5]+q[6]*q[6]);
  for (int i = 3; i < 7; i++) q[i] *= nq;
  /* kinematics, motion axes, velocities, inertias */
  R rot[13][9], r[13][3], S[NV][6], V[13][6], A[13][6], F[13][6]; Inertia<R> I[13], Ic[13];
  quat2mat(q+3, rot[0]); r[0][0] = r[0][1] = r[0][2] = 0;
  for (int k = 0; k < 3; k++) {
    for (int i = 0; i < 6; i++) S[k][i] = S[3+k][i] = 0;
    S[k][3+k] = 1; for (int i = 0; i < 3; i++) S[3+k][i] = rot[0][3*i+k];
  }
  R w0[3]; mul(rot[0], v+3, w0);
  for (int i = 0; i < 3; i++) { V[0][i] = w0[i]; V[0][3+i] = v[i]; A[0][i] = 0; }
  cross(v, w0, A[0]+3); A[0][5] += m.gravity;                                    // minus omega x v, gravity as upward acceleration
  for (int b = 0; b < 13; b++) {
    if (b) {
      int leg = (b-1)/3, k = (b-1)%3, p = k ? b-1 : 0, j = b-1;
      R ax[3], off[3], c = cos(q[7+j]), n = sin(q[7+j]); const R* a = m.axis[b];
      mul(rot[p], m.offset[b], off); mul(rot[p], a, ax);
      for (int i = 0; i < 3; i++) r[b][i] = r[p][i]+off[i];
      R t = 1-c, e[9] = {c+a[0]*a[0]*t, a[0]*a[1]*t-a[2]*n, a[0]*a[2]*t+a[1]*n, a[1]*a[0]*t+a[2]*n, c+a[1]*a[1]*t, a[1]*a[2]*t-a[0]*n,
                         a[2]*a[0]*t-a[1]*n, a[2]*a[1]*t+a[0]*n, c+a[2]*a[2]*t};
      for (int i = 0; i < 3; i++) for (int y = 0; y < 3; y++) rot[b][3*i+y] = rot[p][3*i]*e[y]+rot[p][3*i+1]*e[3+y]+rot[p][3*i+2]*e[6+y];
      R* sj = S[6+j]; for (int i = 0; i < 3; i++) sj[i] = ax[i];
      cross(r[b], ax, sj+3);
      R d[6], x1[3], x2[3], x3[3]; for (int i = 0; i < 6; i++) { d[i] = sj[i]*v[6+j]; V[b][i] = V[p][i]+d[i]; }
      cross(V[p], d, x1); cross(V[p], d+3, x2); cross(V[p]+3, d, x3);
      for (int i = 0; i < 3; i++) { A[b][i] = A[p][i]+x1[i]; A[b][3+i] = A[p][3+i]+x2[i]+x3[i]; }
      (void)leg;
    }
    R c[3]; mul(rot[b], m.com[b], c); for (int i = 0; i < 3; i++) c[i] += r[b][i];
    const R* J = m.inertia[b]; const R* Q = rot[b];
    R f[9] = {J[0], J[3], J[4], J[3], J[1], J[5], J[4], J[5], J[2]}, g[9];
    for (int i = 0; i < 3; i++) for (int y = 0; y < 3; y++) g[3*i+y] = Q[3*i]*f[y]+Q[3*i+1]*f[3+y]+Q[3*i+2]*f[6+y];
    auto w = [&](int i, int y) { return g[3*i]*Q[3*y]+g[3*i+1]*Q[3*y+1]+g[3*i+2]*Q[3*y+2]; };
    R M = m.mass[b], cc = dot(c, c); Inertia<R>& N = I[b];
    N.m = M; for (int i = 0; i < 3; i++) N.h[i] = M*c[i];
    N.I[0] = w(0, 0)+M*(cc-c[0]*c[0]); N.I[1] = w(1, 1)+M*(cc-c[1]*c[1]); N.I[2] = w(2, 2)+M*(cc-c[2]*c[2]);
    N.I[3] = w(0, 1)-M*c[0]*c[1]; N.I[4] = w(0, 2)-M*c[0]*c[2]; N.I[5] = w(1, 2)-M*c[1]*c[2];
    R P[6], x1[3], x2[3], x3[3];
    apply(N, V[b], P); apply(N, A[b], F[b]);
    cross(V[b], P, x1); cross(V[b]+3, P+3, x2); cross(V[b], P+3, x3);
    for (int i = 0; i < 3; i++) { F[b][i] += x1[i]+x2[i]; F[b][3+i] += x3[i]; }
    Ic[b] = N;
  }
  /* bias forces and mass matrix from the feet inwards */
  Arrow<R> M; R force[NV];
  for (int b = 12; b > 0; b--) {
    int leg = (b-1)/3, k = (b-1)%3, p = k ? b-1 : 0, j = b-1; R y[6];
    force[6+j] = -dot6(S[6+j], F[b]);
    apply(Ic[b], S[6+j], y);
    for (int i = 0; i <= k; i++) M.L[leg][k][i] = M.L[leg][i][k] = dot6(S[6+3*leg+i], y);
    M.L[leg][k][k] += m.armature[j];
    for (int i = 0; i < 6; i++) { M.C[leg][i][k] = dot6(S[i], y); F[p][i] += F[b][i]; }
    add(Ic[p], Ic[b]);
  }
  for (int i = 0; i < 6; i++) { R y[6]; force[i] = -dot6(S[i], F[0]); apply(Ic[0], S[i], y); for (int j = 0; j < 6; j++) M.B[j][i] = dot6(S[j], y); }
  /* servos, damping, load on the trunk */
  for (int j = 0; j < 12; j++) {
    R u = fmin(fmax(ctrl[j], m.ulo[j]), m.uhi[j]), f = m.kp*(u-q[7+j])-m.kd*v[6+j];
    force[6+j] += fmin(fmax(f, -m.fmax[j]), m.fmax[j])-m.damping[j]*v[6+j];
  }
  if (down != 0) {
    R c[3], f[3] = {0, 0, -down}, t[3]; mul(rot[0], m.trunk_com, c); cross(c, f, t);
    R w[6] = {t[0], t[1], t[2], 0, 0, -down}; for (int i = 0; i < 6; i++) force[i] += dot6(S[i], w);
  }
  R smooth[NV]; solve(M, force, smooth);
  /* constraint rows */
  Rows<R> c; out.contacts = out.limits = 0;
  auto KB = [&](const R* ref, const R* imp, R& K, R& B) {
    R tc = fmax(ref[0], 2*o.h); K = 1/(sq(imp[1])*sq(tc)*sq(ref[1])); B = 2/(imp[1]*tc);
  };
  R K, B; KB(m.dof_ref, m.dof_imp, K, B);
  for (int j = 0; j < 12; j++) {
    R im = m.dof_imp[0]; c.fD[j] = im/((1-im)*m.invdof[j]); c.fref[j] = -B*v[6+j];
    R low = q[7+j]-m.lo[j], high = m.hi[j]-q[7+j]; c.lsign[j] = low < 0 ? 1 : high < 0 ? -1 : 0;
    if (c.lsign[j]) {
      R pos = low < 0 ? low : high, g = impedance(m.dof_imp, pos);
      c.lD[j] = g/((1-g)*m.invdof[j]); c.lref[j] = -B*c.lsign[j]*v[6+j]-K*g*pos; out.limits++;
    }
  }
  KB(m.con_ref, m.con_imp, K, B); c.mu = m.friction*sqrt(1/m.impratio);
  for (int l = 0; l < LEGS; l++) {
    R p[3], f[3]; const int b = 3+3*l; mul(rot[b], m.foot[l], p); for (int i = 0; i < 3; i++) p[i] += r[b][i];
    R dist = p[2]+q[2]-m.plane-m.radius[l]; c.on[l] = dist < 0; out.foot_force[l] = 0;
    if (!c.on[l]) continue;
    out.contacts++; p[2] -= m.radius[l]+R(.5)*dist;
    R g = impedance(m.con_imp, dist), Rn = (1-g)/g*m.foot_invweight[l], Rt = Rn/m.impratio, vel[3] = {0, 0, 0};
    c.cD[l][0] = 1/Rn; c.cD[l][1] = c.cD[l][2] = 1/Rt;
    for (int k = 0; k < 9; k++) {
      const R* sk = S[k < 6 ? k : 3*l+k]; cross(sk, p, f);
      R at[3] = {sk[3]+f[0], sk[4]+f[1], sk[5]+f[2]};                             // velocity of the contact point
      c.J[l][0][k] = at[2]; c.J[l][1][k] = at[1]; c.J[l][2][k] = -at[0];         // the engine's frame: z, y, -x
      R vk = v[k < 6 ? k : 3*l+k]; for (int i = 0; i < 3; i++) vel[i] += c.J[l][i][k]*vk;
    }
    c.cref[l][0] = -B*vel[0]-K*g*dist; c.cref[l][1] = -B*vel[1]; c.cref[l][2] = -B*vel[2];
  }
  auto rowsof = [&](const R* a, R (*x)[3], bool ref) {
    for (int l = 0; l < LEGS; l++) if (c.on[l]) for (int i = 0; i < 3; i++) {
      R z = 0; for (int k = 0; k < 9; k++) z += c.J[l][i][k]*a[k < 6 ? k : 3*l+k]; x[l][i] = ref ? z-c.cref[l][i] : z;
    }
  };
  auto total = [&](const R* a) {
    R d[NV], Md[NV], x[LEGS][3], f[3], y, h, e = 0; for (int i = 0; i < NV; i++) d[i] = a[i]-smooth[i];
    times(M, d, Md); for (int i = 0; i < NV; i++) e += R(.5)*d[i]*Md[i];
    for (int j = 0; j < 12; j++) { e += frictionrow(c.fD[j], m.floss[j], a[6+j]-c.fref[j], y, h); if (c.lsign[j]) { y = c.lsign[j]*a[6+j]-c.lref[j]; if (y < 0) e += R(.5)*c.lD[j]*y*y; } }
    rowsof(a, x, true); for (int l = 0; l < LEGS; l++) if (c.on[l]) e += cone(c.cD[l], c.mu, m.friction, x[l], f, (R*)0);
    return e;
  };
  /* Newton with exact line search */
  R a[NV], cost = total(s.warm), other = total(smooth), con[NV]; bool warm = cost < other; if (!warm) cost = other;
  for (int i = 0; i < NV; i++) a[i] = warm ? s.warm[i] : smooth[i];
  const R scale = 1/(m.meaninertia*NV); out.iterations = 0;
  R x[LEGS][3], cf[LEGS][3];
  for (int it = 0;; it++) {
    Arrow<R> H = M; R d[NV], grad[NV], dir[NV], Hc[9];
    for (int i = 0; i < NV; i++) { d[i] = a[i]-smooth[i]; con[i] = 0; }
    times(M, d, grad);
    for (int j = 0; j < 12; j++) {
      R f, h; frictionrow(c.fD[j], m.floss[j], a[6+j]-c.fref[j], f, h); con[6+j] += f; H.L[j/3][j%3][j%3] += h;
      if (c.lsign[j]) { R y = c.lsign[j]*a[6+j]-c.lref[j]; if (y < 0) { con[6+j] -= c.lsign[j]*c.lD[j]*y; H.L[j/3][j%3][j%3] += c.lD[j]; } }
    }
    rowsof(a, x, true);
    for (int l = 0; l < LEGS; l++) if (c.on[l]) {
      cone(c.cD[l], c.mu, m.friction, x[l], cf[l], Hc);
      R HJ[3][9];
      for (int i = 0; i < 3; i++) for (int k = 0; k < 9; k++) HJ[i][k] = Hc[3*i]*c.J[l][0][k]+Hc[3*i+1]*c.J[l][1][k]+Hc[3*i+2]*c.J[l][2][k];
      for (int k = 0; k < 9; k++) {
        con[k < 6 ? k : 3*l+k] += c.J[l][0][k]*cf[l][0]+c.J[l][1][k]*cf[l][1]+c.J[l][2][k]*cf[l][2];
        for (int y = 0; y < 9; y++) {
          R z = c.J[l][0][k]*HJ[0][y]+c.J[l][1][k]*HJ[1][y]+c.J[l][2][k]*HJ[2][y];
          if (k < 6 && y < 6) H.B[k][y] += z; else if (k < 6) H.C[l][k][y-6] += z; else if (y >= 6) H.L[l][k-6][y-6] += z;
        }
      }
    }
    R gg = 0; for (int i = 0; i < NV; i++) { grad[i] -= con[i]; gg += grad[i]*grad[i]; grad[i] = -grad[i]; }
    if (it >= o.iterations || scale*sqrt(gg) < o.tolerance || !solve(H, grad, dir)) break;
    /* phi(t) = cost(a + t dir): quadratic part plus the rows. Newton on phi' with a bracket. */
    R Md[NV], q1 = 0, q2 = 0, sc[LEGS][3]; times(M, dir, Md); rowsof(dir, sc, false);
    R fall = 0;                                                                // slope at the start of the line
    for (int i = 0; i < NV; i++) { q1 += Md[i]*d[i]; q2 += Md[i]*dir[i]; fall += grad[i]*dir[i]; }
    R t = 1, left = 0, right = -1, wide = -1, d1, d2;
    bool good = false;
    for (int k = 0; k < 30 && !good; k++) {
      d1 = q1+t*q2; d2 = q2; slope(m, c, a+6, dir+6, x, sc, t, d1, d2);
      if (d1 < 0) left = t; else right = t;
      if (fabs(d1) <= R(1e-3)*fabs(fall)) { good = true; break; }
      R n = t-d1/d2;
      if (right < 0) { if (n <= left) n = 2*t; }
      else {
        /* Newton can jump between two kinks for ever. Halve whenever the bracket did not shrink by half. */
        if (n <= left || n >= right || (wide >= 0 && right-left > R(.5)*wide)) n = R(.5)*(left+right);
        wide = right-left;
      }
      if (n == t) break;
      t = n;
    }
    if (!good && left > 0) t = left;                                            // the slope is negative up to here, so the cost fell
    /* The cost is convex along the line and the search ends where its slope vanishes, so the gain follows from the slope.
       A difference of two costs would drown in single-precision rounding. */
    for (int i = 0; i < NV; i++) a[i] += t*dir[i];
    out.iterations++;
    R gain = scale*R(.5)*fabs(fall)*t;
    if (gain < o.tolerance) {
      /* forces must belong to the accepted point */
      for (int i = 0; i < NV; i++) con[i] = 0;
      for (int j = 0; j < 12; j++) { R f, h; frictionrow(c.fD[j], m.floss[j], a[6+j]-c.fref[j], f, h); con[6+j] += f; if (c.lsign[j]) { R y = c.lsign[j]*a[6+j]-c.lref[j]; if (y < 0) con[6+j] -= c.lsign[j]*c.lD[j]*y; } }
      rowsof(a, x, true);
      for (int l = 0; l < LEGS; l++) if (c.on[l]) { cone(c.cD[l], c.mu, m.friction, x[l], cf[l], (R*)0); for (int k = 0; k < 9; k++) con[k < 6 ? k : 3*l+k] += c.J[l][0][k]*cf[l][0]+c.J[l][1][k]*cf[l][1]+c.J[l][2][k]*cf[l][2]; }
      break;
    }
  }
  for (int l = 0; l < LEGS; l++) if (c.on[l]) out.foot_force[l] = cf[l][0];
  /* clearance of the other geometries, taken at the start of the step */
  out.clearance = R(1e3);
  for (int g = 0; g < m.nbox; g++) {
    const R* Q = rot[m.boxlink[g]]; R p[3], z[3]; mul(Q, m.box[g], p);
    for (int k = 0; k < 3; k++) z[k] = Q[6]*m.boxrot[g][k]+Q[7]*m.boxrot[g][3+k]+Q[8]*m.boxrot[g][6+k];
    R low = p[2]+r[m.boxlink[g]][2]+q[2]-m.plane-m.boxround[g]-fabs(z[0])*m.half[g][0]-fabs(z[1])*m.half[g][1]-fabs(z[2])*m.half[g][2];
    out.clearance = fmin(out.clearance, low);
  }
  /* Euler, joint damping implicit */
  Arrow<R> E = M; R acc[NV];
  for (int i = 0; i < NV; i++) force[i] += con[i];
  for (int j = 0; j < 12; j++) E.L[j/3][j%3][j%3] += o.h*m.damping[j];
  solve(E, force, acc);
  for (int i = 0; i < NV; i++) { s.warm[i] = a[i]; v[i] += o.h*acc[i]; }
  for (int i = 0; i < 3; i++) q[i] += o.h*v[i];
  R w = sqrt(sq(v[3])+sq(v[4])+sq(v[5])), half = R(.5)*o.h*w;
  if (w > 0) {
    R k = sin(half)/w, e[4] = {cos(half), k*v[3], k*v[4], k*v[5]}, p[4] = {q[3], q[4], q[5], q[6]};
    q[3] = p[0]*e[0]-p[1]*e[1]-p[2]*e[2]-p[3]*e[3]; q[4] = p[0]*e[1]+p[1]*e[0]+p[2]*e[3]-p[3]*e[2];
    q[5] = p[0]*e[2]-p[1]*e[3]+p[2]*e[0]+p[3]*e[1]; q[6] = p[0]*e[3]+p[1]*e[2]-p[2]*e[1]+p[3]*e[0];
  }
  for (int j = 0; j < 12; j++) q[7+j] += o.h*v[6+j];
}
}  // namespace go2
