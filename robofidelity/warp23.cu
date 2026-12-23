// Cooperative Go2 plane-contact action, using the original scalar equations and ABI.
// The reference and candidate compile in one translation unit with identical flags.
#include "go2_fast.cu"
namespace cooperative {
using namespace go2;
using R=float;
struct Temporary {
  R G[4][3][3], W[4][6][3], z[4][3], S[6][6], r[6];
};
struct World {
  State<R> s;
  R rot[13][9], r[13][3], S[NV][6], V[13][6], A[13][6], F[13][6];
  Inertia<R> Ic[13];
  Arrow<R> M,H;
  Rows<R> c;
  R force[NV],smooth[NV],a[NV],d[NV],grad[NV],dir[NV],con[NV],Md[NV];
  R x[4][3],cf[4][3],Hc[4][9],HJ[4][3][9],sc[4][3];
  R fz[4],clearance,alpha;
  int stop,steps;
  Temporary tmp;
};

// 4 independent 3x3 factors, 28 triangular RHS, then 21 Schur entries + 6 RHS.
// Every sum retains the scalar order. No atomic accumulation across constraints.
__device__ bool factor(const Arrow<R>& M, const R* b, R* x, Temporary& tmp, int i) {
  auto &G=tmp.G; auto &W=tmp.W; auto &z=tmp.z; auto &S=tmp.S; auto &r=tmp.r;
  bool ok=true;
  if(i<4) {
    auto &L=M.L[i]; auto &g=G[i];
    ok=L[0][0]>0;
    g[0][0]=1/sqrt(L[0][0]); g[1][0]=L[1][0]*g[0][0]; g[2][0]=L[2][0]*g[0][0];
    R d=L[1][1]-sq(g[1][0]); ok=ok && d>0;
    g[1][1]=1/sqrt(d); g[2][1]=(L[2][1]-g[2][0]*g[1][0])*g[1][1];
    d=L[2][2]-sq(g[2][0])-sq(g[2][1]); ok=ok && d>0;
    g[2][2]=1/sqrt(d);
  }
  if(!__all_sync(0xffffffffu,ok)) return false;
  __syncwarp();
  if(i<28) {
    int l=i/7,j=i%7;
    auto &g=G[l];
    const R* a=j==6?b+6+l*3:M.C[l][j];
    R* v=j==6?z[l]:W[l][j];
    v[0]=a[0]*g[0][0]; v[1]=(a[1]-g[1][0]*v[0])*g[1][1];
    v[2]=(a[2]-g[2][0]*v[0]-g[2][1]*v[1])*g[2][2];
  }
  __syncwarp();
  if(i<21) {
    int u=0, v=i;
    while(v>u) v-=++u;
    R t=M.B[u][v];
    for(int l=0;l<4;++l) t-=dot(W[l][u],W[l][v]);
    S[u][v]=t;
  } else if(i<27) {
    int u=i-21; R t=b[u];
    for(int l=0;l<4;++l) t-=dot(W[l][u],z[l]);
    r[u]=t;
  }
  __syncwarp();
  // Factor by columns; previous columns and the corresponding pivot are visible.
  for(int col=0;col<6;++col) {
    if(i==col) {
      R t=S[i][i];
      for(int k=0;k<i;++k) t-=sq(S[i][k]);
      ok=t>0;
      S[i][i]=1/sqrt(t);
      r[i]*=S[i][i];
    }
    if(!__all_sync(0xffffffffu,ok)) return false;
    __syncwarp();
    if(i>col && i<6) {
      R t=S[i][col];
      for(int k=0;k<col;++k) t-=S[i][k]*S[col][k];
      S[i][col]=t*S[col][col];
      r[i]-=S[i][col]*r[col];
    }
    __syncwarp();
  }
  if(!i) for(int u=5;u>=0;--u) {
    R t=r[u]; for(int k=u+1;k<6;++k)t-=S[k][u]*x[k];
    x[u]=t*S[u][u];
  }
  __syncwarp();
  if(i<4) {
    R u[3]={z[i][0],z[i][1],z[i][2]};auto &g=G[i];R* y=x+6+3*i;
    for(int j=0;j<6;++j)for(int k=0;k<3;++k) u[k]-=W[i][j][k]*x[j];
    y[2]=u[2]*g[2][2];y[1]=(u[1]-g[2][1]*y[2])*g[1][1];
    y[0]=(u[0]-g[1][0]*y[1]-g[2][0]*y[2])*g[0][0];
  }
  __syncwarp();
  return true;
}

__device__ R matvec(const Arrow<R>& m, const R* x, int i) {
  if(i<6){
    R t=0;for(int k=0;k<6;++k)t+=m.B[i][k]*x[k];
    for(int l=0;l<4;++l){auto *c=m.C[l][i]; const R* y=x+6+3*l;
      t+=c[0]*y[0]+c[1]*y[1]+c[2]*y[2];}
    return t;
  }
  int l=(i-6)/3,k=(i-6)%3;
  R t=dot(m.L[l][k],x+6+3*l);
  for(int a=0;a<6;++a)t+=m.C[l][a][k]*x[a];
  return t;
}

__device__ bool advance(const Model<R>& m, const Options<R>& o, World& w, const R* ctrl, R down, int lane) {
  auto &s=w.s; auto &rot=w.rot;auto &r=w.r;auto &S=w.S;
  auto &V=w.V;auto &A=w.A;auto &F=w.F;auto &Ic=w.Ic;auto &M=w.M;
  auto &force=w.force;auto &smooth=w.smooth;auto &c=w.c;
  R *q=s.q,*v=s.v;
  if(!lane) {
  R nq = 1/sqrt(q[3]*q[3]+q[4]*q[4]+q[5]*q[5]+q[6]*q[6]);
  for (int i = 3; i < 7; i++) q[i] *= nq;
  /* kinematics, motion axes, velocities, inertias */
  quat2mat(q+3, rot[0]); r[0][0] = r[0][1] = r[0][2] = 0;
  for (int k = 0; k < 3; k++) {
    for (int i = 0; i < 6; i++) S[k][i] = S[3+k][i] = 0;
    S[k][3+k] = 1; for (int i = 0; i < 3; i++) S[3+k][i] = rot[0][3*i+k];
  }
  R w0[3]; mul(rot[0], v+3, w0);
  for (int i = 0; i < 3; i++) { V[0][i] = w0[i]; V[0][3+i] = v[i]; A[0][i] = 0; }
  cross(v, w0, A[0]+3); A[0][5] += m.gravity;                                    // minus omega x v, gravity as upward acceleration
  }
  __syncwarp();
  if(lane<4) for(int b=1+3*lane;b<=3+3*lane;++b) {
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
  }
  __syncwarp();
  if(lane<13) {
    int b=lane;
    R c[3]; mul(rot[b], m.com[b], c); for (int i = 0; i < 3; i++) c[i] += r[b][i];
    const R* J = m.inertia[b]; const R* Q = rot[b];
    R f[9] = {J[0], J[3], J[4], J[3], J[1], J[5], J[4], J[5], J[2]}, g[9];
    for (int i = 0; i < 3; i++) for (int y = 0; y < 3; y++) g[3*i+y] = Q[3*i]*f[y]+Q[3*i+1]*f[3+y]+Q[3*i+2]*f[6+y];
    auto w = [&](int i, int y) { return g[3*i]*Q[3*y]+g[3*i+1]*Q[3*y+1]+g[3*i+2]*Q[3*y+2]; };
    R M = m.mass[b], cc = dot(c, c); Inertia<R>& N = Ic[b];
    N.m = M; for (int i = 0; i < 3; i++) N.h[i] = M*c[i];
    N.I[0] = w(0, 0)+M*(cc-c[0]*c[0]); N.I[1] = w(1, 1)+M*(cc-c[1]*c[1]); N.I[2] = w(2, 2)+M*(cc-c[2]*c[2]);
    N.I[3] = w(0, 1)-M*c[0]*c[1]; N.I[4] = w(0, 2)-M*c[0]*c[2]; N.I[5] = w(1, 2)-M*c[1]*c[2];
    R P[6], x1[3], x2[3], x3[3];
    apply(N, V[b], P); apply(N, A[b], F[b]);
    cross(V[b], P, x1); cross(V[b]+3, P+3, x2); cross(V[b], P+3, x3);
    for (int i = 0; i < 3; i++) { F[b][i] += x1[i]+x2[i]; F[b][3+i] += x3[i]; }

  }

  __syncwarp();
  if(lane<4)for(int b=3+3*lane;b>3*lane;--b){
    int leg = (b-1)/3, k = (b-1)%3, p = k ? b-1 : 0, j = b-1; R y[6];
    force[6+j] = -dot6(S[6+j], F[b]);
    apply(Ic[b], S[6+j], y);
    for (int i = 0; i <= k; i++) M.L[leg][k][i] = M.L[leg][i][k] = dot6(S[6+3*leg+i], y);
    M.L[leg][k][k] += m.armature[j];
    for (int i = 0; i < 6; i++) { M.C[leg][i][k] = dot6(S[i], y); if(p) F[p][i] += F[b][i]; }
    if(p) add(Ic[p], Ic[b]);
  }

  __syncwarp();
  if(!lane)for(int b=10;b>=1;b-=3) {
    for(int i=0;i<6;++i)F[0][i]+=F[b][i];
    add(Ic[0],Ic[b]);
  }
  __syncwarp();
  if(lane<6){int i=lane; R y[6]; force[i]=-dot6(S[i],F[0]); apply(Ic[0],S[i],y);
    for(int j=0;j<6;++j)M.B[j][i]=dot6(S[j],y);
  }
  if(lane<12){int j=lane;
    R u = fmin(fmax(ctrl[j], m.ulo[j]), m.uhi[j]), f = m.kp*(u-q[7+j])-m.kd*v[6+j];
    force[6+j] += fmin(fmax(f, -m.fmax[j]), m.fmax[j])-m.damping[j]*v[6+j];
  }
  __syncwarp();
  if (!lane && down != 0) {
    R c[3], f[3] = {0, 0, -down}, t[3]; mul(rot[0], m.trunk_com, c); cross(c, f, t);
    R w[6] = {t[0], t[1], t[2], 0, 0, -down}; for (int i = 0; i < 6; i++) force[i] += dot6(S[i], w);
  }
  __syncwarp();
  if(!factor(M,force,smooth,w.tmp,lane))return false;
  auto KB = [&](const R* ref, const R* imp, R& K, R& B) {
    R tc = fmax(ref[0], 2*o.h); K = 1/(sq(imp[1])*sq(tc)*sq(ref[1])); B = 2/(imp[1]*tc);
  };
  R K, B; KB(m.dof_ref, m.dof_imp, K, B);
  if(lane<12) {int j=lane;
    R im = m.dof_imp[0]; c.fD[j] = im/((1-im)*m.invdof[j]); c.fref[j] = -B*v[6+j];
    R low = q[7+j]-m.lo[j], high = m.hi[j]-q[7+j]; c.lsign[j] = low < 0 ? 1 : high < 0 ? -1 : 0;
    if (c.lsign[j]) {
      R pos = low < 0 ? low : high, g = impedance(m.dof_imp, pos);
      c.lD[j] = g/((1-g)*m.invdof[j]); c.lref[j] = -B*c.lsign[j]*v[6+j]-K*g*pos;
    }
  }
  KB(m.con_ref, m.con_imp, K, B); if(!lane)c.mu = m.friction*sqrt(1/m.impratio);
  if(lane<4) {int l=lane;
    R p[3], f[3]; const int b = 3+3*l; mul(rot[b], m.foot[l], p); for (int i = 0; i < 3; i++) p[i] += r[b][i];
    R dist = p[2]+q[2]-m.plane-m.radius[l]; c.on[l] = dist < 0; w.fz[l] = 0;
    if(c.on[l]) {
     p[2] -= m.radius[l]+R(.5)*dist;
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
  }
  __syncwarp();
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

  auto &a=w.a;auto &x=w.x;auto &con=w.con;auto &cf=w.cf;
  auto &H=w.H;auto &grad=w.grad;auto &dir=w.dir;auto &sc=w.sc;
  auto &d=w.d;auto &Md=w.Md;
  const R scale=1/(m.meaninertia*NV);
  if(!lane){
    bool warm=total(s.warm)<total(smooth);
    for(int i=0;i<NV;++i)a[i]=warm?s.warm[i]:smooth[i];
    w.stop=0;
  }
  __syncwarp();
  for(int it=0;;++it){
    // A gain stop requires one additional force evaluation at the accepted point.
    if(lane<NV){d[lane]=a[lane]-smooth[lane];con[lane]=0;}
    for(int i=lane;i<36;i+=32)H.B[i/6][i%6]=M.B[i/6][i%6];
    if(lane<24)for(int k=0;k<3;++k)H.C[lane/6][lane%6][k]=M.C[lane/6][lane%6][k];
    if(lane<12)for(int k=0;k<3;++k)H.L[lane/3][lane%3][k]=M.L[lane/3][lane%3][k];
    __syncwarp();
    if(lane<12){
      int j=lane;
      R f,h;frictionrow(c.fD[j],m.floss[j],a[6+j]-c.fref[j],f,h);
      con[6+j]+=f; H.L[j/3][j%3][j%3]+=h;
      if(c.lsign[j]){
        R y=c.lsign[j]*a[6+j]-c.lref[j];
        if(y<0){con[6+j]-=c.lsign[j]*c.lD[j]*y; H.L[j/3][j%3][j%3]+=c.lD[j];}
      }
    }
    if(lane<4 && c.on[lane]){
      int l=lane;
      for(int i=0;i<3;++i){
        R z=0;for(int k=0;k<9;++k)z+=c.J[l][i][k]*a[k<6?k:3*l+k];
        x[l][i]=z-c.cref[l][i];
      }
      cone(c.cD[l],c.mu,m.friction,x[l],cf[l],w.Hc[l]);
    }
    __syncwarp();
    if(lane<NV){
      grad[lane]=matvec(M,d,lane);
      for(int l=0;l<4;++l)if(c.on[l] && (lane<6 || lane/3==l+2)){
        int k=lane<6?lane:lane-3*l;
        con[lane]+=c.J[l][0][k]*cf[l][0]+c.J[l][1][k]*cf[l][1]+c.J[l][2][k]*cf[l][2];
      }
    }
    __syncwarp();
    if(w.stop)break;
    for(int l=0;l<4;++l)if(c.on[l]){
      if(lane<27){
        int i=lane/9,k=lane%9;
        R* hc=w.Hc[l];
        w.HJ[l][i][k]=hc[3*i]*c.J[l][0][k]+hc[3*i+1]*c.J[l][1][k]+hc[3*i+2]*c.J[l][2][k];
      }
      __syncwarp();
      for(int ij=lane;ij<81;ij+=32){
        int k=ij/9,y=ij%9;
        R z=c.J[l][0][k]*w.HJ[l][0][y]+c.J[l][1][k]*w.HJ[l][1][y]+c.J[l][2][k]*w.HJ[l][2][y];
        if(k<6 && y<6)H.B[k][y]+=z;
        else if(k<6)H.C[l][k][y-6]+=z;
        else if(y>=6)H.L[l][k-6][y-6]+=z;
      }
      __syncwarp();
    }
    if(!lane){
      R gg=0;
      for(int i=0;i<NV;++i){grad[i]-=con[i];gg+=grad[i]*grad[i];grad[i]=-grad[i];}
      w.stop=it>=o.iterations || scale*sqrt(gg)<o.tolerance;
    }
    __syncwarp();
    if(w.stop)break;
    if(!factor(H,grad,dir,w.tmp,lane))return false;
    if(lane<NV)Md[lane]=matvec(M,dir,lane);
    __syncwarp();
    if(!lane){
      R q1=0,q2=0;rowsof(dir,sc,false);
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

      w.alpha=t;
      w.steps++;
      w.stop=scale*R(.5)*fabs(fall)*t<o.tolerance;
    }
    __syncwarp();
    if(lane<NV)a[lane]+=w.alpha*dir[lane];
    __syncwarp();
  }
  if(lane<4 && c.on[lane])w.fz[lane]=cf[lane][0];
  R clearance=R(1e3);
  if(lane<m.nbox){
    int g=lane;
    const R* Q = rot[m.boxlink[g]]; R p[3], z[3]; mul(Q, m.box[g], p);
    for (int k = 0; k < 3; k++) z[k] = Q[6]*m.boxrot[g][k]+Q[7]*m.boxrot[g][3+k]+Q[8]*m.boxrot[g][6+k];
    R low = p[2]+r[m.boxlink[g]][2]+q[2]-m.plane-m.boxround[g]-fabs(z[0])*m.half[g][0]-fabs(z[1])*m.half[g][1]-fabs(z[2])*m.half[g][2];

    clearance=low;
  }
  for(int delta=16;delta;delta>>=1)clearance=fmin(clearance,__shfl_down_sync(0xffffffffu,clearance,delta));
  if(!lane)w.clearance=fmin(w.clearance,clearance);
  if(lane<NV)force[lane]+=con[lane];
  if(lane<12)M.L[lane/3][lane%3][lane%3]+=o.h*m.damping[lane];
  __syncwarp();
  if(!factor(M,force,grad,w.tmp,lane))return false;
  if(lane<NV){s.warm[lane]=a[lane];v[lane]+=o.h*grad[lane];}
  __syncwarp();
  if(!lane){
  for (int i = 0; i < 3; i++) q[i] += o.h*v[i];
  R w = sqrt(sq(v[3])+sq(v[4])+sq(v[5])), half = R(.5)*o.h*w;
  if (w > 0) {
    R k = sin(half)/w, e[4] = {cos(half), k*v[3], k*v[4], k*v[5]}, p[4] = {q[3], q[4], q[5], q[6]};
    q[3] = p[0]*e[0]-p[1]*e[1]-p[2]*e[2]-p[3]*e[3]; q[4] = p[0]*e[1]+p[1]*e[0]+p[2]*e[3]-p[3]*e[2];
    q[5] = p[0]*e[2]-p[1]*e[3]+p[2]*e[0]+p[3]*e[1]; q[6] = p[0]*e[3]+p[1]*e[2]-p[2]*e[1]+p[3]*e[0];
  }
  for (int j = 0; j < 12; j++) q[7+j] += o.h*v[6+j];
}

  __syncwarp();
  return true;
}

// Each block is exactly one warp. A robot stops independently of all other robots.
__global__ void warp_action(const Model<R>* m,Job j) {
  __shared__ World w;
  int id=blockIdx.x, lane=threadIdx.x;
  int sub=j.sub[id];
  if(!(sub==1||sub==2||sub==4||sub==5||sub==10)){
    if(!lane)j.newton[id]=-1;
    return;
  }
  if(lane<19)w.s.q[lane]=j.q[id*19+lane];
  if(lane<18){w.s.v[lane]=j.v[id*18+lane];w.s.warm[lane]=j.warm[id*18+lane];}
  if(!lane){w.steps=0;w.clearance=1e9f;}
  __syncwarp();
  const Options<R> opt{0.002f/sub,j.tolerance,j.limit};
  for(int h=0;h<10;++h){
    for(int k=0;k<sub;++k)if(!advance(*m,opt,w,j.ctrl+id*12,j.down[id],lane)){
      if(!lane){j.clear[id]=-1;j.newton[id]=-2;}
      return;
    }
    int i=h*j.n+id;
    if(lane<2){j.xy[2*i+lane]=w.s.v[lane];j.pos[2*i+lane]=w.s.q[lane];}
    if(lane<4)j.load[4*i+lane]=w.fz[lane];
    __syncwarp();
  }
  if(lane<19)j.q[id*19+lane]=w.s.q[lane];
  if(lane<18){j.v[id*18+lane]=w.s.v[lane];j.warm[id*18+lane]=w.s.warm[lane];}
  if(!lane){j.clear[id]=w.clearance;j.newton[id]=w.steps;}
}
}

extern "C" int rf_warp23(const void* model,int n,const int* sub,
    float* q,float* v,float* warm,const float* ctrl,const float* down,float* xy,
    float* pos,float* load,float* clear,int* it,void* stream) {
  if(!model || !sub || n<=0)return int(cudaErrorInvalidValue);
  Job j{n,30,1e-8f,1e-3f,sub,q,v,warm,ctrl,down,xy,pos,load,nullptr,nullptr,clear,it};
  cooperative::warp_action<<<n,32,0,(cudaStream_t)stream>>>((const go2::Model<float>*)model,j);
  return cudaGetLastError();
}
