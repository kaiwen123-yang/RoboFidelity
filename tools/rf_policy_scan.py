"""Compare all twelve verified actors on identical observations, without training."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/"data/rf_policy_scan.json"
sys.path[:0] = [str(ROOT/d) for d in ("tools", "scripts", "studies/adaptive", ".")]
from tools import rf_long_inputs as weights
from tools.rf_long_eval import MATRIX
from robofidelity.rf_train import inputs, require


def gaussian_moments(mu, sigma, order):
    """Integrate tanh of independent Normal proposals using Gauss–Hermite."""
    import numpy as np
    x, w = np.polynomial.hermite.hermgauss(order)
    mean = np.zeros_like(mu, dtype="f8")
    second = mean.copy()
    for node, weight in zip(x, w / np.sqrt(np.pi)):
        y = np.tanh(mu + math.sqrt(2)*node*sigma)
        mean += weight*y
        second += weight*y*y
    return mean, np.maximum(0., second-mean*mean)


def initial(model, initial_state):
    from p03 import cmd_eval, cmd_common
    from p04.e12_eval import schedule, verify_matrix
    with patch.object(cmd_eval, "PLAN", ROOT/"data/restart_cross"):
        x = schedule("straight")
        q = x["q0"] = np.tile(initial_state[:19], (384, 1))
        v = x["v0"] = np.tile(initial_state[19:], (384, 1))
        v[:, 1] += x["vy0"].astype("f4")
        require(verify_matrix(x, "straight") == MATRIX, "initial state or schedule")
    cmd = np.stack([x[key][0] for key in ("request", "omega", "cue")], axis=1)
    obs = cmd_common.observation(torch.zeros(384, 12), torch.tensor(v[:, 6:]), torch.tensor(v[:, 3:6]),
                                 torch.zeros(384), torch.zeros(384, 12), torch.Tensor(cmd),
                                 torch.Tensor(x["phases"]), "track")
    require(np.array_equal(q[:, 7:], np.tile(initial_state[7:19], (384, 1))), "joint offset")
    require([model.actuator(j).name for j in (2, 5)] == ["FL_calf", "FR_calf"], "joint mapping")
    return obs, x


def proportions(mu, sigma, a, sample):
    result = {}
    normal = torch.distributions.Normal(0., 1.)
    for threshold in (.95, .99):
        edge = math.atanh(threshold)
        # P(X > edge) + P(X < -edge) before tanh.
        p = normal.cdf(torch.tensor((mu-edge)/sigma)) + normal.cdf(torch.tensor((-mu-edge)/sigma))
        result[str(threshold)] = dict(deterministic=float((abs(a) > threshold).mean()),
                                      training=float(p.mean()), sample=float((abs(sample) > threshold).mean()))
    return result


def rms(data):
    return float(np.sqrt((data**2).mean()))


def scan(mu, sigma, noise, scale, nominal, limits, bias):
    a = np.tanh(mu)
    sample = np.tanh(mu + sigma * noise)
    mean, variance = gaussian_moments(mu, sigma, 32)
    other, _ = gaussian_moments(mu, sigma, 64)
    shift = (mean-a)*scale
    request = nominal + scale*a
    request[:, ::3] += bias[:, None]
    clipped = np.clip(request, *limits)
    return dict(n=len(mu), saturation=proportions(mu, sigma, a, sample),
                raw_rms=rms(mu), deterministic_rms=rms(a), sample_rms=rms(sample),
                raw_abs_peak=float(abs(mu).max()), tanh_min=float(a.min()), tanh_max=float(a.max()),
                clipped_coordinates=int((request != clipped).sum()),
                changed_mean_rms_rad=rms(shift), sample_minus_deterministic_rms_rad=rms((sample-a)*scale),
                predicted_noise_rms_rad=float(np.sqrt(np.mean(variance*scale**2))),
                total_rms_rad=float(np.sqrt(np.mean(variance*scale**2 + shift**2))),
                max_quadrature_change_rad=float(np.abs((other-mean)*scale).max()),
                deterministic_joint_mean_rad=clipped.mean(axis=0).tolist(),
                deterministic_joint_min_rad=clipped.min(axis=0).tolist(),
                deterministic_joint_max_rad=clipped.max(axis=0).tolist(),
                training_mean_shift_rad=shift.mean(axis=0).tolist(),
                training_sd_rms_rad=(np.sqrt(variance.mean(axis=0))*scale).tolist(),
                joint_saturation95=(abs(a) > .95).mean(axis=0).tolist())


def analyze():
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", CODEX_HOOK="0", PROBE_POLICY="coupled",
                      RF_FIXTURE_ROOT=str(ROOT/"assets/go2"))
    global torch, np
    import torch
    import numpy as np
    from torch import nn
    from assets import MANIFEST, verify_installed
    from collect import fresh
    cfg, _ = inputs(ROOT/"assets/go2")
    manifest = weights.read(weights.TABLE)
    weights.validate(manifest)
    verify_installed("learning-panels.zip")
    torch.set_num_threads(1)
    m, state = fresh()
    obs, matrix = initial(m, state)
    scale, neutral, limits = np.array(cfg["action_scale"]), state[7:19], m.actuator_ctrlrange.T
    require(np.all(neutral-scale-.015 > limits[0]) and np.all(neutral+scale+.015 < limits[1]),
            "squashed targets could clip")
    panels = {"initial": (obs, matrix["bias"][0])}
    hashes = {}
    for key in ("sync", "check"):
        file = "sensitivity_"+key+".npz"
        hashes[key] = MANIFEST["bundles"]["learning-panels.zip"]["members"][file][1]
        with np.load(ROOT/"assets/panels"/file, allow_pickle=False) as z:
            require(z["obs"].shape == (320, 32, 45) and not z["Hterm"].any(), "panel identity")
            panels[key] = (torch.from_numpy(z["obs"].reshape(-1, 45)), np.tile(z["plan"][:, 6], 320))
    report = dict(schema="rf.actor.scan.v1", schedule=MATRIX, numpy=np.__version__, torch=str(torch.__version__),
                  panel_sha256=hashes, noise_seed=170481, joints=[m.actuator(i).name for i in range(12)],
                  scale=scale.tolist(), neutral=neutral.tolist(), models={}, paired={})
    rng = np.random.default_rng(report["noise_seed"])
    noises = {k: rng.standard_normal((len(batch), 12)) for k, (batch, _) in panels.items()}
    report["sample_sha256"] = {k: hashlib.sha256(x.tobytes()).hexdigest() for k, x in noises.items()}
    actions = {}
    for row in manifest["models"]:
        name = row["name"]
        path = weights.OUT/row["file"]
        require(weights.verified(row, torch) == row, name)
        cp = torch.load(path, map_location="cpu", weights_only=True)
        net = nn.Sequential(nn.Linear(45, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 12))
        net.load_state_dict(cp["actor"])
        net.eval()
        sigma = cp["logstd"].exp().double().numpy()
        require(sigma.shape == (12,) and np.all(np.isfinite(sigma)) and np.min(sigma) > 0, "invalid std")
        info = dict(checkpoint=row["checkpoint"], actor=row["actor"], sigma=sigma.tolist(),
                    mean_sigma=float(sigma.mean()), panels={})
        for key, (batch, bias) in panels.items():
            with torch.no_grad():
                mu = net(batch).double().numpy()
            info["panels"][key] = scan(mu, sigma, noises[key], scale, neutral, limits, bias)
            actions[name, key] = np.tanh(mu)*scale
        report["models"][name] = info
    for s in weights.SEEDS:
        report["paired"][str(s)] = {}
        for key in panels:
            diff = actions[f"fixed-{s}", key] - actions[f"stock-{s}", key]
            report["paired"][str(s)][key] = dict(rms_rad=rms(diff), signed_mean_rad=diff.mean(axis=0).tolist(),
                                                 rmse_by_joint_rad=np.sqrt((diff**2).mean(axis=0)).tolist())
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--save", action="store_true")
    args = p.parse_args()
    result = analyze()
    if args.save:
        with OUTPUT.open("x", encoding="utf8", newline="\n") as stream:
            json.dump(result, stream, indent=1, allow_nan=False)
            stream.write("\n")
    else:
        from replay import compare
        compare(result, json.loads(OUTPUT.read_bytes()))
    for key, row in result["models"].items():
        print(key, round(row["mean_sigma"], 5),
              [round(r["changed_mean_rms_rad"], 5) for r in row["panels"].values()])
