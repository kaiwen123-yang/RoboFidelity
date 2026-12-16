"""CPU reference for the original 32-nearest-neighbour TD risk baseline.

The estimator sees high and low outcomes only in calibration. It takes
pre-action features alone at inference. Offline upper-level experiments
and actor-gradient weighting live in studies/adaptive.
"""
import torch


def features(z):
    """Shape [time, world, channel]. raw is sampled before the physical step."""
    o = z["obs"]
    return torch.cat([
        z["kin"][:, :, :, 0].float().clamp(-.01, .05) / .015,
        z["kin"][:, :, :, 1].float().clamp(-2, 2),
        z["prev_force"].clamp(0, 450) / 50, z["hist_mean"] / 50, z["hist_min"] / 50,
        z["held"][:, :, None] / 101, z["stop"][:, :, None],
        z["last_sign"][:, :, None].float(), z["speed0"][:, :, None] * 4,
        o[:, :, 42:44], z["raw"].tanh() - o[:, :, 28:40], o[:, :, :12], z["cue"][:, :, None],
    ], dim=2)


class TDRisk:
    """Predict absolute one-step TD disagreement, not downstream task harm."""

    def __init__(self, dev_features, dev_td_difference, neighbours=32):
        self.x = dev_features.flatten(0, 1).contiguous()
        self.y = dev_td_difference.abs().flatten().contiguous()
        if len(self.y) != len(self.x) or not 0 < neighbours <= len(self.x):
            raise ValueError("incompatible calibration data or K")
        if not self.x.isfinite().all() or not self.y.isfinite().all():
            raise ValueError("non-finite calibration")
        self.neighbours = neighbours

    @torch.no_grad()
    def predict(self, query):
        if query.ndim != 3 or query.shape[2] != self.x.shape[1] or not query.isfinite().all():
            raise ValueError("invalid query features")
        out = []
        for block in query.flatten(0, 1).split(256):
            idx = torch.cdist(block, self.x).topk(self.neighbours, largest=False, sorted=True).indices
            out.append(self.y[idx].mean(1))
        return torch.cat(out).reshape(query.shape[:2])
