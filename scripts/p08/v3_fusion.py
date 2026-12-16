"""Fuse the dense constraint readout, gradient and squared norm.
Only used from v3_reduce.setting(fused=True) for the guarded Newton path.
"""
import ast,inspect
from functools import lru_cache
from threading import get_ident
from p07.common import check

@lru_cache(None)
def make():
    import warp as wp
    @wp.kernel(module='unique',enable_backward=False,grid_stride=False)
    def jt_grad(
        size:wp.array[int], jac:wp.array3d[float], force:wp.array2d[float],
        ma:wp.array2d[float], smooth:wp.array2d[float], done:wp.array[bool],
        qforce:wp.array2d[float], grad:wp.array2d[float], norm:wp.array[float],
        decrement:wp.array[float],scale:wp.array[float],unchanged:wp.array[bool]
    ):
        w,tid=wp.tid()
        if tid==0:
            unchanged[w]=False
        if done[w]:
            return
        s=float(0.0)
        if tid<18:
            q=float(0.0)
            for row in range(wp.min(jac.shape[1],size[w])):
                q+=jac[w,row,tid]*force[w,row]
            qforce[w,tid]=q
            g=ma[w,tid]-smooth[w,tid]-q
            grad[w,tid]=g
            s=g*g
        v=wp.tile_reduce(wp.add,wp.tile(s,preserve_type=True))
        if tid==0:
            norm[w]=v[0]
            decrement[w]=0.0
            scale[w]=1.0
    return jt_grad

def build(s):
    import warp as wp
    from mujoco_warp._src import types
    old=s._update_constraint
    owner=get_ident()
    def fused(m,d,ctx):
        check(m.nv==18 and m.opt.solver==types.SolverType.NEWTON and not m.is_sparse
              and m.opt.integrator==types.IntegratorType.EULER and m.opt.cone==types.ConeType.ELLIPTIC
              and isinstance(ctx,types.SolverContext) and not s._use_incremental(m),'dense Newton required')
        wp.launch_tiled(make(),dim=d.nworld,
             inputs=[d.nefc,d.efc.J,d.efc.force,d.efc.Ma,d.qfrc_smooth,ctx.done],
             outputs=[d.qfrc_constraint,ctx.grad,ctx.grad_dot,ctx.newton_decrement,
                      ctx.grad_scale,ctx.search_unchanged],block_dim=32)
    src=ast.parse(inspect.getsource(old))
    hits=0
    for node in ast.walk(src):
        if (isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)
            and node.func.attr=='launch' and node.args and isinstance(node.args[0],ast.Call)
            and getattr(node.args[0].func,'id','')=='_update_constraint_init_qfrc_constraint_dense'):
            node.func=ast.Name('fused',ast.Load())
            node.args=[ast.Name(x,ast.Load())for x in ('m','d','ctx')]
            node.keywords=[]
            hits+=1
    check(hits==1 and not src.body[0].decorator_list,'fused kernel dispatch')
    ns=dict(old.__globals__,fused=fused)
    exec(compile(ast.fix_missing_locations(src),'<p08-fused>','exec'),ns)
    def replace(m,d,ctx,track_changes=False,stable_fast=False):
        if get_ident()!=owner:return old(m,d,ctx,track_changes,stable_fast)
        check(not track_changes and not stable_fast,'no incremental path')
        return ns['_update_constraint'](m,d,ctx,track_changes,stable_fast)
    return replace
