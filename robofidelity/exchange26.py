"""Private full-rollout precision decisions. The supervisor averages over unseen continuations."""
from __future__ import annotations

from tools.rf_pool import check
from robofidelity import value26

OUTPUTS = ("energy", "exchange")
FEATURES = (*value26.NAMES, "forward", "turn", "turn_abs", "last_contact", "yaw_error",
            "phase_sin", "phase_cos", "heading_error", "vertical_speed", "bias_abs", "down",
            "tilt_rate", "load_sd", "load_total", "a_delta", "max_noise", "near_limit",
            "pair_imbalance")


def exposure(n, minibatch, worlds, high):
    """One equal-size random partition and a random completion of either exchanged pair."""
    check(n >= worlds >= 3 and n % worlds == 0 and 1 <= minibatch <= n and n % minibatch == 0,
          "invalid random partition")
    check(0 < high < worlds, "no exchange")
    return (minibatch - 1) / (n - 1), (worlds - high - 1) / (worlds - 2)


def targets(sample_energy, summed, n, minibatch, high):
    """Supports NumPy and Torch. Raw sample directions are used only during offline calibration."""
    rho, c = exposure(n, minibatch, len(sample_energy), high)
    check(summed.ndim == 2 and sample_energy.shape == (summed.shape[0],), "shape")
    self_dot = (summed * summed).sum(1)
    own = (1 - rho) * sample_energy + rho * self_dot
    cross = (summed * (summed.sum(0) - summed)).sum(1)
    return own, own + (2 * rho * c) * cross


def supervision(net, high, low, noise):
    """Difference of the raw-advantage mean-head policy score, before normalization or Adam."""
    import torch as t
    with t.no_grad():
        check(noise.shape == (32, 512, 12), "world clock")
        weights = net.actor[:-1]
        # The same Gaussian noise multiplies both branch scores even after their states diverge.
        def weighted(b):
            h = weights(b["x"])
            phi = t.cat([h, t.ones_like(h[:, :1])], 1)
            return (phi * (b["value"] - b["old"])[:, None]).reshape(32, 512, -1).double()
        hidden = weighted(low) - weighted(high)
        score = noise.double() / net.logstd.detach().exp().double()
        squares = (score.square().sum(2) * hidden.square().sum(2)).sum(0)
        total = t.bmm(score.permute(1, 2, 0), hidden.transpose(0, 1)).flatten(1)
        y = t.stack(targets(squares, total, 16384, 2048, 128), 1)
        check(bool(t.isfinite(y).all() and (y[:, 0] >= 0).all()), "nonfinite supervision")
        return y


def features(q, v, ctrl, hist, last, held, cmd, clock, phase, gyro, bias, down, previous,
             current, jlo, jhi, z, age):
    """At the first action only. Never use future commands, draws, or simulation outcomes."""
    import torch as t
    base = value26.fields(q, v, ctrl, hist, last, held, cmd, clock, age, 0, z)
    load = hist[-1].clamp(0, 450)
    angles = q[:, 7:]
    extra = t.stack((cmd[:, 0], cmd[:, 1], cmd[:, 1].abs(), (last != 0).float(),
                     v[:, 5] - cmd[:, 1], phase.sin(), phase.cos(), gyro.abs(), v[:, 2].abs(),
                     bias.abs(), down, v[:, 3:5].norm(dim=1), load.std(dim=1), load.sum(1),
                     (current-previous).norm(dim=1), z.abs().amax(1),
                     t.minimum(angles-jlo, jhi-angles).amin(1),
                     (load[:, 0]+load[:, 3]-load[:, 1]-load[:, 2]).abs()), 1)
    x = t.cat((base.float(), extra.float()), 1)
    check(x.shape == (q.shape[0], len(FEATURES)), "input shape")
    return x


def expand(x):
    import torch as t
    return t.cat((x, x.square(), x[:, :1]*x, x[:, 10:11]*x, x[:, 5:6]*x, x[:, 34:35]*x), 1)


def tensor_model(model, device):
    import torch as t
    check(tuple(model["features"]) == FEATURES and tuple(model["columns"]) == OUTPUTS, "schema")
    return {k: t.tensor(model[k], device=device, dtype=t.float64) for k in ("mean", "sd", "beta")}


def predict(x, model):
    """Fix the reduction width at one policy. A partner can never influence the score arithmetic."""
    import torch as t
    check(x.ndim == 2 and x.shape[0] % 512 == 0 and x.shape[1] == len(FEATURES), "complete parents")
    norm = ((x.double()-model["mean"])/model["sd"]).clamp(-5., 5.)
    z = expand(norm)
    return t.cat([row @ model["beta"] for row in z.split(512)])


def score_mask(scores, high=128):
    """Fixed ties by original world ID. A single row is always one policy."""
    check(scores.ndim == 2 and scores.shape[1] == 512 and 0 < high < 512, "scores")
    return value26.select(scores, quota=high)


def fit(x, y):
    """Fit equally weighted parent means. The scale of a label is fixed over all four continuations."""
    import torch as t
    check(x.ndim == 3 and x.shape[1:] == (512, len(FEATURES)), "parent features")
    check(y.shape == (len(x), 4, 512, 2), "four independent suffixes")
    check(bool(t.isfinite(y).all() and t.isfinite(x).all()), "invalid features or targets")
    check(bool((y[..., 0] >= 0).all()), "negative energy")
    scale = y[..., 0].mean((1, 2)).clamp_min(1.e-14)
    target = y.mean(1)/scale[:, None, None]
    data = x.flatten(0, 1).double()
    mean, sd = data.mean(0), data.std(0).clamp_min(1.e-6)
    z = expand(((data-mean)/sd).clamp(-5., 5.)).view(len(x), 512, -1)
    # Only within-parent differences determine equal-quota selection.
    z = (z-z.mean(1, keepdim=True)).flatten(0, 1)
    target = (target-target.mean(1, keepdim=True)).flatten(0, 1).double()
    penalty = .03
    beta = t.linalg.solve(z.T@z/len(z)+penalty*t.eye(z.shape[1], dtype=z.dtype),
                          z.T@target/len(z))
    check(bool(t.isfinite(beta).all()), "fit")
    return dict(features=list(FEATURES), columns=list(OUTPUTS), mean=mean.tolist(),
                sd=sd.tolist(), beta=beta.tolist(), penalty=penalty, n_worlds=len(data))
