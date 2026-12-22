"""Constants of go2_fast.h read from a MuJoCo model, and a thin ctypes wrapper for tests and the CPU lane."""
import ctypes
from pathlib import Path
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent


def quat(q):
    w, x, y, z = q
    return np.array([[w*w+x*x-y*y-z*z, 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), w*w-x*x+y*y-z*z, 2*(y*z-w*x)], [2*(x*z-w*y), 2*(y*z+w*x), w*w-x*x-y*y+z*z]])


def constants(m):
    """Flat array in the order of go2_fast.cpp::fill. Refuses a model that breaks an assumption of the kernel."""
    import mujoco as mj
    legs = ("FL", "FR", "RL", "RR")
    names = ["trunk"]+[f"{leg}_{part}" for leg in legs for part in ("hip", "thigh", "calf")]
    ids = [m.body(k).id for k in names]
    foot = [m.body(k+"_foot").id for k in legs]
    ball = [m.geom(k).id for k in legs]
    floor = m.geom("floor").id
    assert m.nv == 18 and m.nu == 12 and m.opt.cone == mj.mjtCone.mjCONE_ELLIPTIC and m.opt.integrator == mj.mjtIntegrator.mjINT_EULER
    assert not m.opt.disableflags and not m.opt.enableflags and m.neq == m.ntendon == 0 and not m.jnt_stiffness.any() and not m.body_gravcomp.any()
    assert np.allclose(m.body_quat[ids[1:]], [1, 0, 0, 0]) and np.allclose(m.jnt_pos, 0) and np.allclose(m.body_quat[foot], [1, 0, 0, 0])
    assert [m.jnt_bodyid[1+j] for j in range(12)] == ids[1:] and list(m.actuator_trnid[:, 0]) == list(range(1, 13))
    assert all(m.body_parentid[f] == m.body(leg+"_calf").id for f, leg in zip(foot, legs)) and np.allclose(m.geom_quat[floor], [1, 0, 0, 0])
    mass, com, inertia = [], [], []
    for b in ids:
        parts = [(m.body_mass[b], m.body_ipos[b], quat(m.body_iquat[b]) @ np.diag(m.body_inertia[b]) @ quat(m.body_iquat[b]).T)]
        for f in foot:
            if m.body_parentid[f] == b:
                R = quat(m.body_iquat[f])
                parts.append((m.body_mass[f], m.body_pos[f]+m.body_ipos[f], R @ np.diag(m.body_inertia[f]) @ R.T))
        M = sum(p[0] for p in parts)
        c = sum(p[0]*p[1] for p in parts)/M
        J = sum(p[2]+p[0]*(((p[1]-c)@(p[1]-c))*np.eye(3)-np.outer(p[1]-c, p[1]-c)) for p in parts)
        mass.append(M)
        com.append(c)
        inertia.append([J[0, 0], J[1, 1], J[2, 2], J[0, 1], J[0, 2], J[1, 2]])
    axis = np.vstack([np.zeros(3), m.jnt_axis[1:]])
    offset = np.vstack([np.zeros(3), m.body_pos[ids[1:]]])
    centre = np.array([m.body_pos[f]+m.geom_pos[g] for f, g in zip(foot, ball)])
    box, half, rot, round_, link = [], [], [], [], []
    for g in range(m.ngeom):
        if g == floor or g in ball or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        kind, size = int(m.geom_type[g]), m.geom_size[g]
        BOX, CAPSULE, SPHERE = (int(k) for k in (mj.mjtGeom.mjGEOM_BOX, mj.mjtGeom.mjGEOM_CAPSULE, mj.mjtGeom.mjGEOM_SPHERE))
        link.append(ids.index(m.geom_bodyid[g]))
        box.append(m.geom_pos[g])
        rot.append(quat(m.geom_quat[g]).ravel())
        half.append(size if kind == BOX else [0, 0, size[1]] if kind == CAPSULE else [0, 0, 0])
        round_.append((0 if kind == BOX else size[0])+m.geom_margin[g])
        assert kind in (BOX, CAPSULE, SPHERE)
    n = len(link)
    assert n <= 28
    pad = lambda x, w: np.vstack([np.asarray(x, float).reshape(n, w), np.zeros((28-n, w))])
    d = slice(6, 18)
    fr = np.maximum(m.geom_friction[ball[0]], m.geom_friction[floor])
    assert m.geom_condim[ball[0]] == 3 and np.allclose(m.geom_solref[ball], m.geom_solref[floor]) and np.allclose(m.geom_solimp[ball], m.geom_solimp[floor])
    parts = [offset, axis, mass, com, inertia, centre, m.geom_size[ball, 0], m.dof_armature[d], m.dof_damping[d], m.dof_frictionloss[d], m.dof_invweight0[d],
             m.jnt_range[1:, 0], m.jnt_range[1:, 1], m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1], m.actuator_forcerange[:, 1],
             m.actuator_gainprm[0, 0], -m.actuator_biasprm[0, 2], m.body_invweight0[foot, 0], fr[0], m.opt.impratio, -m.opt.gravity[2], m.geom_pos[floor, 2],
             m.geom_solref[floor], m.geom_solimp[floor], m.dof_solref[6], m.dof_solimp[6], m.body_ipos[ids[0]], m.stat.meaninertia,
             pad(box, 3), pad(half, 3), pad(rot, 9), pad(round_, 1)]
    return np.concatenate([np.asarray(p, float).ravel() for p in parts]), np.array(link, np.int32)


def build(folder):
    import hashlib
    source = [HERE/"go2_fast.cpp", HERE/"go2_fast.h", HERE/"go2_fast_fill.h"]
    key = hashlib.sha256(b"".join(p.read_bytes() for p in source)).hexdigest()[:12]
    out = Path(folder)/f"go2_fast-{key}.so"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".partial")
        subprocess.run(["c++", "-std=c++17", "-O3", "-march=native", "-ffp-contract=fast", "-fPIC", "-shared", str(source[0]), "-o", str(tmp)], check=True)
        tmp.replace(out)
    return ctypes.CDLL(str(out))


def build_lane(folder):
    """go2_lane.cpp against the MuJoCo library of the running interpreter."""
    import hashlib
    import mujoco
    base = Path(mujoco.__file__).parent
    source = [HERE/"go2_lane.cpp", HERE/"go2_fast.h", HERE/"go2_fast_fill.h"]
    key = hashlib.sha256(b"".join(p.read_bytes() for p in source)).hexdigest()[:12]
    out = Path(folder)/f"go2_lane-{key}.so"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".partial")
        lib = next(base.glob("libmujoco.so.*"))
        subprocess.run(["c++", "-std=c++17", "-O3", "-march=native", "-ffp-contract=fast", "-fPIC", "-shared", f"-I{base/'include'}", f"-I{HERE}", str(source[0]),
                        "-o", str(tmp), f"-L{base}", f"-l:{lib.name}", f"-Wl,-rpath,{base}"], check=True)
        tmp.replace(out)
    return out


class Fast:
    def __init__(self, model, folder, single=False):
        self.lib = build(folder)
        self.run_ = self.lib.go2_many_f if single else self.lib.go2_many_d
        self.data, self.link = constants(model)
        self.count = np.zeros(4, np.int64)

    def run(self, q, v, warm, ctrl, down, h, steps=1, tolerance=1e-8, iterations=100):
        """Advances every world by `steps` steps. Returns the new state, the foot load of the last step and the smallest clearance."""
        n = len(q)
        q, v, warm = (np.ascontiguousarray(x, np.float64).copy() for x in (q, v, warm))
        ctrl, down = np.ascontiguousarray(ctrl, np.float64), np.ascontiguousarray(down, np.float64)
        force, clear = np.zeros((n, 4)), np.zeros(n)
        p = lambda a, t=ctypes.c_double: a.ctypes.data_as(ctypes.POINTER(t))
        self.run_(p(self.data), p(self.link, ctypes.c_int), len(self.link), ctypes.c_double(h), ctypes.c_double(tolerance), iterations, n, steps,
                  p(q), p(v), p(warm), p(ctrl), p(down), p(force), p(clear), p(self.count, ctypes.c_long))
        return q, v, warm, force, clear
