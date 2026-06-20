"""Post-training one cell of the sweep: train the looped controller on the gym, then evaluate
the depth-vs-success curve. Writes a JSON result. Run as `python -m loopagent.train --tier hard ...`.

Objective (DESIGN thesis):
  - behavior cloning on the oracle action (CE on the correct tool);
  - INTERMEDIATE-DEPTH supervision: decode the action at every loop step and supervise each, so
    loop t learns to refine -> "more loops = better" becomes monotone, not noisy;
  - halt loss: the per-step halt head learns to fire once depth >= the step's hop-count;
  - the model is trained at full depth t_max; eval sweeps T to draw the curve.
The gym makes a step solvable only at loop depth T >= its hop-count, so accuracy rises with T.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .gym import ToolGym, TIERS
from .model import LoopController, param_count


class StepEncoder(nn.Module):
    """Embed a gym observation [s0, P[0..n-1]] (n+1 ints in [0,n)) -> ctx tokens (B, n+1, d).

    Stands in for the frozen-LLM context encoder; trained end-to-end on the synthetic gym so we
    can validate the depth-vs-success thesis before wiring a real LLM.
    """

    def __init__(self, n_actions: int, d: int):
        super().__init__()
        self.val_emb = nn.Embedding(n_actions, d)
        self.pos_emb = nn.Parameter(torch.randn(1, n_actions + 1, d) * 0.02)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:   # obs: (B, n+1) long
        return self.val_emb(obs) + self.pos_emb


def make_batch(gym: ToolGym, tier: str, B: int, device: str):
    steps = [gym.sample_step(gym.rng.choice(TIERS[tier])) for _ in range(B)]
    obs = torch.tensor([s.observation() for s in steps], dtype=torch.long, device=device)
    y = torch.tensor([s.correct_action for s in steps], dtype=torch.long, device=device)
    dep = torch.tensor([s.hop_depth for s in steps], dtype=torch.long, device=device)
    tgt = torch.tensor([s.loop_targets for s in steps], dtype=torch.long, device=device)  # (B, max_hops)
    return obs, y, dep, tgt


@dataclass
class Config:
    tier: str = "hard"
    seed: int = 0
    intermediate: int = 1
    contraction: int = 1
    n_actions: int = 16
    d: int = 256
    heads: int = 8
    d_ff: int = 1024
    n_latent: int = 8
    t_max: int = 16
    steps: int = 1500
    batch: int = 256
    lr: float = 3e-4
    halt_w: float = 0.3
    device: str = "cpu"
    eval_n: int = 4000
    out: str = ""


def train_and_eval(cfg: Config) -> dict:
    torch.manual_seed(cfg.seed)
    dev = cfg.device
    gym = ToolGym(n_actions=cfg.n_actions, max_hops=cfg.t_max, seed=cfg.seed)
    enc = StepEncoder(cfg.n_actions, cfg.d).to(dev)
    model = LoopController(d=cfg.d, n_heads=cfg.heads, d_ff=cfg.d_ff, n_latent=cfg.n_latent,
                           n_actions=cfg.n_actions, t_max=cfg.t_max,
                           contractive=bool(cfg.contraction)).to(dev)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(model.parameters()), lr=cfg.lr)

    t0 = time.time()
    model.train(); enc.train()
    for step in range(cfg.steps):
        obs, y, dep, tgt = make_batch(gym, cfg.tier, cfg.batch, dev)
        ctx = enc(obs)
        if cfg.intermediate:
            out = model(ctx, T=cfg.t_max, return_traj=True)
            traj = out["traj"]
            wsum, act_loss, halt_loss = 0.0, 0.0, 0.0
            for t, h in enumerate(traj):
                w = (t + 1) / len(traj)                       # weight later loops more
                wsum += w
                # supervise loop t against the t-hop intermediate target (advance one hop per loop)
                act_loss = act_loss + w * F.cross_entropy(h["action_logits"], tgt[:, t])
                ht = (torch.full_like(y, t + 1) >= dep).float()    # halt once depth reached
                halt_loss = halt_loss + F.binary_cross_entropy(h["halt"].clamp(1e-5, 1 - 1e-5), ht)
            loss = act_loss / wsum + cfg.halt_w * halt_loss / len(traj)
        else:
            out = model(ctx, T=cfg.t_max)                    # terminal-only supervision (ablation)
            loss = F.cross_entropy(out["action_logits"], y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(model.parameters()), 1.0)
        opt.step()
    train_s = time.time() - t0

    # ---- eval: the depth-vs-success curve on a fresh held-out set ----
    model.eval(); enc.eval()
    eval_gym = ToolGym(n_actions=cfg.n_actions, max_hops=cfg.t_max, seed=cfg.seed + 9999)
    obs, y, dep, _ = make_batch(eval_gym, cfg.tier, cfg.eval_n, dev)
    sweep = [1, 2, 4, 8, 16]
    with torch.no_grad():
        ctx = enc(obs)
        curve, norms = {}, {}
        for T in sweep:
            o = model(ctx, T=T)
            curve[T] = (o["action_logits"].argmax(-1) == y).float().mean().item()
            norms[T] = o["h_mean_norm"].mean().item()
        # per-hop-depth accuracy at max depth (shows the diagonal: deeper hops need deeper loops)
        o = model(ctx, T=cfg.t_max)
        pred = o["action_logits"].argmax(-1)
        per_depth = {int(d): ((pred[dep == d] == y[dep == d]).float().mean().item())
                     for d in sorted(set(dep.tolist()))}
        # adaptive halting: accuracy + mean effective depth (the Pareto point)
        ad = model.act_adaptive(ctx)
        adaptive = {"acc": (ad["action_logits"].argmax(-1) == y).float().mean().item(),
                    "mean_depth": ad["effective_depth"].mean().item()}

    result = {"config": asdict(cfg), "params": param_count(model) + param_count(enc),
              "curve": curve, "h_norm": norms, "per_depth": per_depth,
              "adaptive": adaptive, "train_sec": round(train_s, 1)}
    if cfg.out:
        with open(cfg.out, "w") as f:
            json.dump(result, f, indent=2)
    return result


def main():
    p = argparse.ArgumentParser()
    for f, default in asdict(Config()).items():
        p.add_argument(f"--{f}", type=type(default), default=default)
    cfg = Config(**vars(p.parse_args()))
    r = train_and_eval(cfg)
    c = r["curve"]
    print(f"[{cfg.tier} seed{cfg.seed} inter={cfg.intermediate} contr={cfg.contraction}] "
          f"curve(T1->16)= " + " ".join(f"{c[T]:.2f}" for T in [1, 2, 4, 8, 16]) +
          f"  adaptive={r['adaptive']['acc']:.2f}@d={r['adaptive']['mean_depth']:.1f}"
          f"  ({r['train_sec']}s)")


if __name__ == "__main__":
    main()
