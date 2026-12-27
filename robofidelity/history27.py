"""Causal rollout inputs and offline loss for a private, persistent high-fidelity roster."""
from __future__ import annotations

from robofidelity import exchange26 as ex
from tools.rf_pool import check

COLUMNS = ("energy", "metric")


def diagonal_energy(score, difference, weight, minibatch):
    """Expected sum of squared minibatch *sums* for one world under a uniform partition.

    Differences are [step, world, augmented hidden unit]. Scores are [step, world, action].
    `weight` is a nonnegative squared coordinate scale of shape [action, hidden unit].
    Never materialize a [step, world, action, hidden unit] tensor.
    """
    import torch as t
    steps, worlds, acts = score.shape
    n = steps*worlds
    check(n > 1 and 1 <= minibatch <= n and n % minibatch == 0, "partition")
    check(difference.shape[:2] == (steps, worlds) and weight.shape == (acts, difference.shape[-1])
          and bool((weight >= 0).all()), "metric")
    sample = ((score.square() @ weight)*difference.square()).sum((0, 2))
    aggregate = t.bmm(score.permute(1, 2, 0), difference.transpose(0, 1))
    rho = (minibatch-1)/(n-1)
    return (1-rho)*sample + rho*(weight*aggregate.square()).sum((1, 2))


def labels(net, high, low, noise):
    """Score changes on independently normalized complete branches, before later PPO steps.

    Raw-energy control matches exchange26. Neither label is an exact Adam trajectory or a
    theorem about behavior. The metric fixes the parent second moments and the high
    reference distribution. No reference branch, critic target or future action is used online.
    """
    import torch as t
    with t.no_grad():
        raw = ex.supervision(net, high, low, noise)[:, 0]
        def augmented(batch):
            x = net.actor[:-1](batch["x"])
            return t.cat((x, t.ones_like(x[:, :1])), 1).double()
        phi, other = augmented(high), augmented(low)
        change = other*low["adv"][:, None] - phi*high["adv"][:, None]
        sigma = net.logstd.double().exp()
        std_score = noise.double()/sigma
        second = [net.opt.state[p]["exp_avg_sq"] for p in net.actor[-1].parameters()]
        moment = t.cat((second[0], second[1][:, None]), 1).double()
        group = net.opt.param_groups[0]
        count = int(net.opt.state[net.actor[-1].weight]["step"])
        check(count > 0 and len(net.opt.param_groups) == 1, "parent Adam clock")
        denom = (moment/(1-group["betas"][1]**count)).sqrt()+group["eps"]
        metric = phi.square().mean(0)[None, :]/(sigma[:, None]*denom).square()
        cost = diagonal_energy(std_score, change.reshape(32, 512, -1), metric, 2048)
        out = t.stack((raw, cost), 1)
        check(out.shape == (512, 2) and bool(t.isfinite(out).all() & (out >= 0).all()), "target")
        return out


def fit(x, y):
    """Fit two matched within-window models, normalizing each loss by its own mean."""
    import torch as t
    check(x.shape[1:] == (512, len(ex.FEATURES)) and y.shape == (*x.shape[:2], 2), "parent rows")
    check(bool(t.isfinite(x).all() & t.isfinite(y).all() & (y >= 0).all()), "invalid training data")
    x = x.double()
    mean, sd = x.mean((0, 1)), x.flatten(0, 1).std(0).clamp_min(1e-6)
    z = ex.expand(((x.flatten(0, 1)-mean)/sd).clamp(-5., 5.)).reshape(len(x), 512, -1)
    z = (z-z.mean(1, keepdim=True)).flatten(0, 1)
    y = y.double()/y.double().mean(1, keepdim=True).clamp_min(1.e-14)
    y = (y-y.mean(1, keepdim=True)).flatten(0, 1)
    beta = t.linalg.solve(z.T@z/len(z)+.03*t.eye(z.shape[1], dtype=z.dtype), z.T@y/len(z))
    check(bool(t.isfinite(beta).all()), "coefficients")
    return dict(features=list(ex.FEATURES), columns=list(COLUMNS), mean=mean.tolist(),
                sd=sd.tolist(), beta=beta.tolist(), penalty=.03, windows=len(x))


def tensor_model(model, device):
    import torch as t
    check(model["columns"] == list(COLUMNS) and model["features"] == list(ex.FEATURES), "fit schema")
    return {k: t.tensor(model[k], device=device, dtype=t.float64) for k in ("mean", "sd", "beta")}


def first_action(net, env, lane, eps, age):
    import torch as t
    with t.no_grad():
        cmd = lane.command(env.plan, env.clock)
        action = (net.actor(env.observe(cmd))+eps*net.logstd.exp()).tanh()
        ctrl = lane.Q0[7:] + lane.SCALE*action
        ctrl[:, ::3] += env.plan[:, 6, None]
        return ex.features(env.q, env.v, ctrl.clamp(lane.LO, lane.HI), env.hist.hist, env.hist.last,
                           env.shape.held, cmd, env.clock, env.phase, env.gyro, env.plan[:, 6],
                           env.plan[:, 5], env.last, action, lane.JL, lane.JH, eps, age)
