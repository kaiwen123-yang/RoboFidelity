"""A private CUDA graph for the fixed-size hand PPO gradient. Adam runs on its original path."""
from __future__ import annotations

import torch as t
from torch import nn

from robofidelity import dex26 as h
from tools.rf_pool import check


class Agent(h.Agent):
    """Prepare advantages and draw each permutation outside the graph, preserving policy-local RNG."""
    def __init__(self, device, seed):
        super().__init__(device, seed)
        self.graph = None
        self.calls = 0
        self.replays = 0
        self.stream = t.cuda.Stream() if device.type == "cuda" else None

    def gradient(self, x, raw, score, advantage, valid, returns, ids):
        current = self.actor(x[ids])
        lp = -.5*((raw[ids]-current)/h.STD).square().sum(1)
        ratio = (lp-score[ids]).exp()
        w = advantage[ids]
        policy = -t.minimum(w*ratio, w*ratio.clamp(.8, 1.2))
        actor = (policy*valid[ids]).sum()/valid[ids].sum().clamp_min(1)
        value_loss = (self.critic(x[ids]).squeeze(1)-returns[ids]).square().mean()
        loss = actor+.5*value_loss
        # Replaying writes all gradients into their original buffers. Adam only reads them.
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.params, 1., error_if_nonfinite=False)
        return actor.detach(), value_loss.detach(), norm.detach()

    def minibatch(self, tensors, ids):
        if self.stream is None:
            return self.gradient(*tensors, ids)
        if self.calls == 0:
            self.inputs = [v.clone() for v in tensors]
            self.ids = t.empty_like(ids)
        elif self.calls % 16 == 0:
            for v, src in zip(self.inputs, tensors, strict=True):
                check(v.dtype == src.dtype and v.shape == src.shape, "gradient geometry")
                v.copy_(src)
        self.ids.copy_(ids)
        self.calls += 1
        if self.calls <= 2:
            self.stream.wait_stream(t.cuda.current_stream())
            with t.cuda.stream(self.stream):
                result = self.gradient(*self.inputs, self.ids)
            t.cuda.current_stream().wait_stream(self.stream)
            return result
        if self.graph is None:
            t.cuda.synchronize()
            self.graph = t.cuda.CUDAGraph()
            with t.cuda.graph(self.graph, stream=self.stream):
                self.output = self.gradient(*self.inputs, self.ids)
            self.storage = [(p.data_ptr(), p.grad.data_ptr()) for p in self.params]
        self.graph.replay()
        self.replays += 1
        return self.output

    def update(self, batch):
        x, raw, logp, value, reward, lost, done, boot, live, goal, yaw, off, effort, near, limited = batch
        a = t.zeros_like(value)
        trace = t.zeros_like(value[0])
        for j in reversed(range(h.ROLLOUT)):
            trace = reward[j]+.99*boot[j]*(~lost[j])-value[j]+.99*.95*trace*(~done[j])
            a[j] = trace
        returns = (a+value).reshape(-1)
        advantage = ((a-a[live].mean())/(a[live].std(unbiased=False)+1.e-8)).flatten()
        x, raw = x.flatten(0, 1), raw.flatten(0, 1)
        score, valid = logp.flatten(), live.flatten()
        check(bool(valid.any() & t.isfinite(returns).all()), "invalid rollout")
        tensors = (x, raw, score, advantage, valid, returns)
        stats = []
        for _ in range(4):
            order = t.randperm(len(x), device=self.device, generator=self.gen)
            for ids in order.chunk(4):
                actor, critic, norm = self.minibatch(tensors, ids)
                check(bool(t.isfinite(norm)), "invalid norm before optimizer")
                self.opt.step()
                # Materialize each report before the next graph overwrites its output buffers.
                stats.append(t.stack([actor, critic, norm]))
        if self.stream is not None:
            check(self.calls % 16 == 0 and self.replays == self.calls-2 and self.graph is not None,
                  "graph replay count")
            check(self.storage == [(p.data_ptr(), p.grad.data_ptr()) for p in self.params], "state moved")
        self.updates += 1
        return dict(update=self.updates, reward=float(reward.mean()), drops=int(lost.sum()), goals=int(goal.sum()),
                    signed_turn=float((yaw*live).sum()), limited=int(limited.sum()), valid=int(live.sum()),
                    losses=t.stack(stats).mean(0).cpu().tolist())
