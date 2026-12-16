"""Deterministic dense Newton reductions for the pinned, 18-DoF Go2.
One owner per triangular entry visits each world's ordered constraint rows.
The stock cone contraction and its coefficients are retained. This avoids
allocating global, per-atomic record buffers. No permutation of physical state.
"""
import ast,contextlib,hashlib,inspect,os,textwrap
from pathlib import Path
from functools import lru_cache
from threading import get_ident,Lock
from p07.common import check
_LOCK=Lock()
PIN='2c0c526b07cdd287f40c41e959728a032a99b7d89d079991d51ee3120ca0d761'

@lru_cache(None)
def _kernel():
    import warp as wp
    from mujoco_warp._src import types,solver,math

    @wp.kernel(module='unique',enable_backward=False)
    def cone_by_world(
        rows:wp.array[int], cols:wp.array[int], done:wp.array[bool],
        friction_count:wp.array[int], limit_count:wp.array[int], total:wp.array[int],
        idx:wp.array2d[int], state:wp.array2d[int], diag:wp.array2d[float],
        J:wp.array3d[float], residual:wp.array2d[float],
        inv_sqrt:wp.array[float], friction:wp.array[types.vec5],
        result:wp.array3d[float]
    ):
        w,u=wp.tid()
        if done[w]:
            return
        first=friction_count[w]+limit_count[w]
        stop=wp.min(total[w],idx.shape[1])
        if first>=stop:
            return
        a=rows[u]
        b=cols[u]
        value=result[w,a,b]
        for k in range(first,stop,3):
            if state[w,k]!=types.ConstraintState.CONE:
                continue
            f=friction[idx[w,k]]
            mu=f[0]*inv_sqrt[w%inv_sqrt.shape[0]]
            mm=mu*mu
            mass=math.safe_div(diag[w,k],mm*(1.0+mm))
            if mass==0.0:
                continue
            normal=mu*residual[w,k]
            norm=float(0.0)
            left=float(0.0)
            right=float(0.0)
            dot=float(0.0)
            for z in range(2):
                row=k+1+z
                if row>=stop:
                    continue
                vel=f[z]*residual[w,row]
                x=f[z]*J[w,row,a]
                y=f[z]*J[w,row,b]
                norm+=vel*vel
                left+=vel*x
                right+=vel*y
                dot+=x*y
            inv=math.safe_div(1.0,wp.max(wp.sqrt(norm),types.MJ_MINVAL))
            coeff=mu*normal*inv
            value+=solver._elliptic_hessian_entry_from_projections(
                mass,mu,coeff,mm-coeff,mu*J[w,k,a],mu*J[w,k,b],left*inv,right*inv,dot)
        result[w,a,b]=value
    return cone_by_world

@contextlib.contextmanager
def setting(cone=True,grad=True,*,fused=False):
    """Development only. Nest outside v3_solver hooks. Install before constructing Plant."""
    check(not fused or (cone and grad),'fused mode requires ordered Hessian and gradient')
    if not (cone or grad):
        yield
        return
    from p08.v3_scope import require_lab
    require_lab()
    from mujoco_warp._src import solver as s,types
    import warp as wp
    check(hashlib.sha256(Path(s.__file__).read_bytes()).hexdigest()==PIN,'solver drift')
    original=s._update_gradient
    src=inspect.getsource(original)
    tree=ast.parse(src)
    hooks={}
    if cone:hooks['_update_gradient_JTCJ_dense']='by_world'
    if grad:hooks['_update_gradient_grad']='by_tile'
    constraint=s._update_constraint
    if fused:
        from p08 import v3_fusion
        combined=v3_fusion.build(s)
        hooks['_update_gradient_zero_grad_dot']='already_done'
        hooks['_update_gradient_grad']='already_done'
    seen=[]
    class Edit(ast.NodeTransformer):
        def visit_Call(self,x):
            f=x.func
            if (isinstance(f,ast.Attribute) and f.attr=='launch' and x.args
                and isinstance(x.args[0],ast.Call) and isinstance(x.args[0].func,ast.Name)
                and x.args[0].func.id in hooks):
                name=x.args[0].func.id
                seen.append(name)
                if hooks[name]=='already_done':
                    return ast.copy_location(ast.Constant(None),x)
                return ast.copy_location(ast.parse(hooks[name]+'(m,d,ctx)',mode='eval').body,x)
            return self.generic_visit(x)
    new=Edit().visit(tree)
    check(sorted(seen)==sorted(hooks) and not tree.body[0].decorator_list,'incompatible gradient')
    def by_world(m,d,ctx):
        wp.launch(_kernel(),dim=(d.nworld,m.dof_tri_row.size),
            inputs=[m.dof_tri_row,m.dof_tri_col,ctx.done,d.nf,d.nl,d.nefc,d.efc.id,d.efc.state,
                    d.efc.D,d.efc.J,ctx.Jaref,m.opt.impratio_invsqrt,d.contact.friction],
            outputs=[ctx.h],block_dim=128,device=d.qacc.device)
    def by_tile(m,d,ctx):
        wp.launch_tiled(s._update_gradient_grad_tiled,dim=d.nworld,
            inputs=[m.nv,d.qfrc_smooth,d.qfrc_constraint,d.efc.Ma,ctx.done],
            outputs=[ctx.grad,ctx.grad_dot],block_dim=32)
    # Keep solver globals live for an optional surrounding tile hook.
    scope={}
    code='def bind(by_world,by_tile):\n'+textwrap.indent(ast.unparse(new),'    ')+'\n    return _update_gradient'
    exec(compile(code,'<local-go2-newton>','exec'),s.__dict__,scope)
    run=scope['bind'](by_world,by_tile)
    owner=get_ident()
    verified=[]
    def dispatch(m,d,ctx,compact=False):
        if get_ident()!=owner:return original(m,d,ctx,compact=compact)
        check(not fused or d.qacc.device.is_cuda,'fused gradient requires CUDA warp lanes')
        check(not compact and not m.is_sparse and not m.nflex and not m.ntendon and not m.neq and not m.npair
              and not m.flg_adhesion and m.nv==18 and m.ngeom==66 and m.nmaxcondim==3 and
              m.opt.integrator==types.IntegratorType.EULER and m.opt.solver==types.SolverType.NEWTON
              and m.opt.cone==types.ConeType.ELLIPTIC and m.dof_tri_row.size==171,'only pinned rigid Go2')
        check(m.callback.contactfilter is None and m.opt.run_collision_detection and
              d.contact.efc_address.shape[1]>=3,'contact model')
        if not any(x is m.geom_condim for x in verified):
            check(not d.qacc.device.is_cuda or not wp.get_stream(d.qacc.device).is_capturing,'first model use must precede capture')
            check((m.geom_condim.numpy()==3).all(),'mixed contact dimensions')
            verified.append(m.geom_condim)
        return run(m,d,ctx,compact=compact)
    check(_LOCK.acquire(blocking=False),'nested gradient settings')
    try:
        if fused:s._update_constraint=combined
        s._update_gradient=dispatch
        yield
    finally:
        s._update_gradient=original
        if fused:s._update_constraint=constraint
        _LOCK.release()
