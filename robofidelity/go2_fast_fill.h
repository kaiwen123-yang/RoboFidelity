/* Fill go2::Model from the flat array written by go2_fast.py::constants. The order here and there must stay the same. */
#pragma once
#include "go2_fast.h"

template <class R> struct Reader {
  const double* p;
  void operator()(R& x) { x = R(*p++); }
  template <class T, int N> void operator()(T (&x)[N]) { for (auto& y : x) (*this)(y); }
};

template <class R> static void fill(go2::Model<R>& m, const double* p, const int* link, int nbox) {
  Reader<R> r{p};
  r(m.offset); r(m.axis); r(m.mass); r(m.com); r(m.inertia); r(m.foot); r(m.radius);
  r(m.armature); r(m.damping); r(m.floss); r(m.invdof); r(m.lo); r(m.hi); r(m.ulo); r(m.uhi); r(m.fmax); r(m.kp); r(m.kd);
  r(m.foot_invweight); r(m.friction); r(m.impratio); r(m.gravity); r(m.plane); r(m.con_ref); r(m.con_imp); r(m.dof_ref); r(m.dof_imp);
  r(m.trunk_com); r(m.meaninertia); r(m.box); r(m.half); r(m.boxrot); r(m.boxround);
  m.nbox = nbox; for (int i = 0; i < nbox; i++) m.boxlink[i] = link[i];
}
