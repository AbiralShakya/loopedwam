"""Train + eval one cell of the graph value-iteration sweep. `python -m loopagent.graph_train ...`.

Supervise the next-hop prediction at EVERY loop toward the SAME correct answer (fixed point), so
harder steps (goal farther) only become correct once depth >= their distance -> the depth curve
rises. Halt head learns to fire once depth >= dist. Writes a JSON result.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, asdict

import torch
import torch.nn.functional as F

from .graphgym import GraphToolGym, TIERS
from .graph_model import GraphLoopController, GraphUnshared, param_count


def make_batch(gym: GraphToolGym, tier: str, B: int, device: str):
    steps = [gym.sample_step(tier) for _ in range(B)]
    feats = torch.tensor([s.node_feats() for s in steps], dtype=torch.float32, device=device)
    mask = torch.tensor([s.adj_mask() for s in steps], dtype=torch.float32, device=device)
    cur = torch.tensor([s.current_succ_mask() for s in steps], dtype=torch.float32, device=device)
    cidx = torch.tensor([s.current for s in steps], dtype=torch.long, device=device)
    y = torch.tensor([s.correct_action for s in steps], dtype=torch.long, device=device)
    dep = torch.tensor([s.dist_c for s in steps], dtype=torch.long, device=device)
    return feats, mask, cur, cidx, y, dep


@dataclass
class Config:
    tier: str = "hard"
    seed: int = 0
    intermediate: int = 1
    contraction: int = 1
    model: str = "looped"        # looped | unshared (non-looped, fixed depth, no test-time scaling)
    depth: int = 8               # fixed forward depth for the unshared baseline (depth=1 => reactive)
    train_depth: int = 0         # looped: cap training unroll (0 => t_max); >0 tests depth extrapolation
    train_tier: str = ""         # tier to TRAIN on (default = --tier); set != eval for OOD-depth extrapolation
    eval_tiers: str = ""         # comma-sep tiers to ALSO eval (default = --tier); fills result["extrap"]
    n_nodes: int = 16
    out_degree: int = 2
    d: int = 128
    heads: int = 4
    d_ff: int = 512
    t_max: int = 12
    steps: int = 2500
    batch: int = 256
    lr: float = 5e-4
    halt_w: float = 0.3
    device: str = "cpu"
    eval_n: int = 4000
    out: str = ""


def train_and_eval(cfg: Config) -> dict:
    torch.manual_seed(cfg.seed)
    dev = cfg.device
    gym = GraphToolGym(n_nodes=cfg.n_nodes, out_degree=cfg.out_degree, seed=cfg.seed)
    if cfg.model == "unshared":
        model = GraphUnshared(d=cfg.d, n_heads=cfg.heads, d_ff=cfg.d_ff, depth=cfg.depth,
                              contractive=bool(cfg.contraction)).to(dev)
        td = cfg.depth                                       # fixed depth; T is ignored at eval
    else:
        model = GraphLoopController(d=cfg.d, n_heads=cfg.heads, d_ff=cfg.d_ff, t_max=cfg.t_max,
                                    contractive=bool(cfg.contraction)).to(dev)
        td = cfg.train_depth if cfg.train_depth > 0 else cfg.t_max   # cap train unroll for extrapolation
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    t0 = time.time()
    model.train()
    for _ in range(cfg.steps):
        feats, mask, cur, cidx, y, dep = make_batch(gym, cfg.train_tier or cfg.tier, cfg.batch, dev)
        if cfg.intermediate:
            out = model(feats, mask, cur, cidx, T=td, return_traj=True)
            traj = out["traj"]
            wsum, act, halt = 0.0, 0.0, 0.0
            for t, h in enumerate(traj):
                w = (t + 1) / len(traj)
                wsum += w
                act = act + w * F.cross_entropy(h["action_logits"], y)   # same fixed target every loop
                ht = (torch.full_like(y, t + 1) >= dep).float()
                halt = halt + F.binary_cross_entropy(h["halt"].clamp(1e-5, 1 - 1e-5), ht)
            loss = act / wsum + cfg.halt_w * halt / len(traj)
        else:
            out = model(feats, mask, cur, cidx, T=td)
            loss = F.cross_entropy(out["action_logits"], y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    train_s = time.time() - t0

    model.eval()
    eval_gym = GraphToolGym(n_nodes=cfg.n_nodes, out_degree=cfg.out_degree, seed=cfg.seed + 9999)
    sweep = sorted({1, 2, 4, 8, 12, max(1, cfg.t_max // 2), cfg.t_max})  # include t_max for high-T stress
    eval_tier_list = [t.strip() for t in cfg.eval_tiers.split(",") if t.strip()] or [cfg.tier]
    if cfg.tier not in eval_tier_list:
        eval_tier_list = [cfg.tier] + eval_tier_list

    @torch.no_grad()
    def curve_on(tier):
        pack = make_batch(eval_gym, tier, cfg.eval_n, dev)
        f, m, cu, ci, yy, dd = pack
        cc = {T: (model(f, m, cu, ci, T=T)["action_logits"].argmax(-1) == yy).float().mean().item()
              for T in sweep}
        return cc, pack

    with torch.no_grad():
        extrap = {}
        primary = None
        for et in eval_tier_list:
            cc, pack = curve_on(et)
            extrap[et] = cc
            if et == cfg.tier:
                primary = pack
        curve = extrap[cfg.tier]
        feats, mask, cur, cidx, y, dep = primary
        norms = {T: model(feats, mask, cur, cidx, T=T)["h_mean_norm"].mean().item() for T in sweep}
        pred = model(feats, mask, cur, cidx, T=max(sweep))["action_logits"].argmax(-1)
        per_dist = {int(d): ((pred[dep == d] == y[dep == d]).float().mean().item())
                    for d in sorted(set(dep.tolist()))}
        ad = model.act_adaptive(feats, mask, cur, cidx)
        eff = ad["effective_depth"].float()
        adaptive = {"acc": (ad["action_logits"].argmax(-1) == y).float().mean().item(),
                    "mean_depth": eff.mean().item()}
        depth_p90 = float(torch.quantile(eff, 0.9).item())
        # block-unit (compute) + wall-clock ledger -- the fairness accounting
        eval_bu = float(cfg.depth) if cfg.model == "unshared" else float(adaptive["mean_depth"])
        if dev.startswith("cuda"):
            torch.cuda.synchronize()
        tt = time.time()
        for _ in range(3):
            model(feats, mask, cur, cidx, T=cfg.t_max)
        if dev.startswith("cuda"):
            torch.cuda.synchronize()
        ms_per_inst = (time.time() - tt) / 3 / cfg.eval_n * 1000.0

    result = {"config": asdict(cfg), "params": param_count(model), "curve": curve,
              "h_norm": norms, "per_dist": per_dist, "adaptive": adaptive, "extrap": extrap,
              "depth_p90": depth_p90, "eval_bu": eval_bu, "ms_per_inst": ms_per_inst,
              "train_sec": round(train_s, 1)}
    if cfg.out:
        os.makedirs(os.path.dirname(cfg.out) or ".", exist_ok=True)
        with open(cfg.out, "w") as f:
            json.dump(result, f, indent=2)
    return result


def main():
    p = argparse.ArgumentParser()
    for f, d in asdict(Config()).items():
        p.add_argument(f"--{f}", type=type(d), default=d)
    cfg = Config(**vars(p.parse_args()))
    r = train_and_eval(cfg)
    c = r["curve"]
    print(f"[{cfg.tier} seed{cfg.seed} inter={cfg.intermediate} contr={cfg.contraction}] "
          f"curve(T1->12)= " + " ".join(f"{c[T]:.2f}" for T in [1, 2, 4, 8, 12]) +
          f"  adaptive={r['adaptive']['acc']:.2f}@d={r['adaptive']['mean_depth']:.1f}  ({r['train_sec']}s)")


if __name__ == "__main__":
    main()
