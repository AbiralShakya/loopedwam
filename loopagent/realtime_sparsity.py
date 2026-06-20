"""Real-time and sparsity profile for the looped graph planner.   `python -m loopagent.realtime_sparsity`

Two questions, both MEASURED on the box (cuda), no hand-waving:

(A) REAL-TIME -- how fast is one plan?
    Wall-clock ms/plan and plans/sec at fixed loop depths {1,2,4,8,12} and for the adaptive
    (ACT-halt) policy, on a single graph step (batch=1, the real online-agent regime) and at a
    serving batch. Headline metric: PLANNING FPS = 1000 / (ms per plan). Plus a CUDA-graph-vs-eager
    note: at d=128, N=16 the kernels are tiny and the loop is dominated by Python/launch overhead,
    so we capture the whole T-loop into a CUDA graph and report the eager->graph speedup -- this is
    the launch-bound regime where capturing the loop matters most.

(B) SPARSITY -- where is the compute, and how much of it is dead? Three independent kinds, all
    measured on real sampled graphs (no trained weights needed; structure + dynamics are the point):

    (i)  STRUCTURAL    -- adjacency-mask density = mean(mask). Each node attends to out_degree
                          successors + itself, so density ~= (out_degree+1)/N. The attention is
                          (1 - density) sparse: that fraction of the NxN score matrix is masked to
                          -inf and contributes nothing. This is the graph the planner sees.

    (ii) TEMPORAL/HALT -- adaptive effective_depth / t_max. The fraction of the maximum loop-compute
                          that the ACT halt head SKIPS on average: 1 - mean(effective_depth)/t_max.
                          Easy steps converge early; the loop is the test-time-compute knob.

    (iii) CONTRACTION DELTA-SPARSITY -- the headline. Run forward(return_traj=True). At each loop t
                          look at the per-latent-dim change |h_t - h_{t-1}| and count dims already
                          BELOW eps (converged -> their value is settled, recomputing them is wasted
                          work). Because A_bar in (0,1)^d is contractive, this fraction RISES with t:
                          late loops only move a handful of dims. We print that curve and the
                          headline 'X% of late-loop compute is on already-converged dims -> skippable'.

Runs on cuda if present, else cpu (it self-reports the device and skips the CUDA-graph block off-gpu).
"""

from __future__ import annotations

import argparse
import statistics
import time
from dataclasses import dataclass, field
from typing import Dict, List

import torch

from .graphgym import GraphToolGym
from .graph_model import GraphLoopController, param_count


# ----------------------------------------------------------------------------------------------- #
# input construction (matches graph_train.make_batch exactly)
# ----------------------------------------------------------------------------------------------- #
def make_inputs(gym: GraphToolGym, tier: str, B: int, device: str):
    """Return (feats, mask, cur_succ, current_idx) for B sampled graph steps -- the planner inputs."""
    steps = [gym.sample_step(tier) for _ in range(B)]
    feats = torch.tensor([s.node_feats() for s in steps], dtype=torch.float32, device=device)
    mask = torch.tensor([s.adj_mask() for s in steps], dtype=torch.float32, device=device)
    cur = torch.tensor([s.current_succ_mask() for s in steps], dtype=torch.float32, device=device)
    cidx = torch.tensor([s.current for s in steps], dtype=torch.long, device=device)
    return feats, mask, cur, cidx


def _sync(device: str):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


# ----------------------------------------------------------------------------------------------- #
# (A) real-time
# ----------------------------------------------------------------------------------------------- #
@torch.no_grad()
def _time_call(fn, n_iter: int, n_warm: int, device: str) -> Dict[str, float]:
    """Median ms over n_iter timed calls (each call = one full plan over the batch)."""
    for _ in range(n_warm):
        fn()
    _sync(device)
    samples = []
    for _ in range(n_iter):
        t0 = time.perf_counter()
        fn()
        _sync(device)
        samples.append((time.perf_counter() - t0) * 1000.0)
    samples.sort()
    med = statistics.median(samples)
    return {"ms_median": med, "ms_min": samples[0],
            "ms_p90": samples[min(len(samples) - 1, int(0.9 * len(samples)))]}


@torch.no_grad()
def realtime(model: GraphLoopController, inputs, device: str, depths: List[int],
             n_iter: int, n_warm: int, B: int) -> Dict[str, dict]:
    """ms/plan, plans/sec, planning-fps at each fixed depth + adaptive, per-instance and per-batch."""
    feats, mask, cur, cidx = inputs
    rows: Dict[str, dict] = {}

    def record(label: str, fn):
        t = _time_call(fn, n_iter, n_warm, device)
        ms_batch = t["ms_median"]
        ms_plan = ms_batch / B                       # one plan = one graph step in the batch
        rows[label] = {
            "ms_per_batch": ms_batch,
            "ms_per_plan": ms_plan,
            "plans_per_sec": 1000.0 / ms_plan if ms_plan > 0 else float("inf"),
            "planning_fps": 1000.0 / ms_batch if ms_batch > 0 else float("inf"),  # batched-call fps
            "ms_min_batch": t["ms_min"],
            "ms_p90_batch": t["ms_p90"],
        }

    for T in depths:
        record(f"T={T}", lambda T=T: model(feats, mask, cur, cidx, T=T))
    record("adaptive", lambda: model.act_adaptive(feats, mask, cur, cidx))
    return rows


@torch.no_grad()
def cuda_graph_note(model: GraphLoopController, inputs, device: str,
                    T: int, n_iter: int, n_warm: int) -> Dict[str, object]:
    """Capture the full T-loop forward into a CUDA graph; report eager-vs-graph speedup.

    Regime: at d=128, N=16 each kernel is microseconds; the T-loop is a Python loop of tiny
    launches -> launch-bound. Capturing the whole loop removes per-iter launch + Python overhead,
    which is exactly the win you expect in this regime. Returns reason='cpu'/'unsupported' off-gpu.
    """
    if not device.startswith("cuda"):
        return {"available": False, "reason": "cpu (CUDA graphs are a cuda-only API)"}
    feats, mask, cur, cidx = inputs
    try:
        # static input buffers the graph replays against (must copy_ new data in for real use).
        sf = feats.clone(); sm = mask.clone(); sc = cur.clone(); si = cidx.clone()

        # eager baseline on identical buffers
        eager = _time_call(lambda: model(sf, sm, sc, si, T=T), n_iter, n_warm, device)

        # warm capture on a side stream (required by torch.cuda.graph)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                model(sf, sm, sc, si, T=T)
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            static_out = model(sf, sm, sc, si, T=T)["action_logits"]

        for _ in range(n_warm):
            g.replay()
        _sync(device)
        samples = []
        for _ in range(n_iter):
            t0 = time.perf_counter()
            g.replay()
            _sync(device)
            samples.append((time.perf_counter() - t0) * 1000.0)
        samples.sort()
        graph_ms = statistics.median(samples)
        eager_ms = eager["ms_median"]
        _ = static_out  # graph writes here on replay; copy_ out for real serving
        return {"available": True, "T": T,
                "eager_ms_per_batch": eager_ms, "graph_ms_per_batch": graph_ms,
                "speedup_x": eager_ms / graph_ms if graph_ms > 0 else float("inf")}
    except Exception as exc:  # capture can fail (e.g. dynamic shapes); report, don't crash
        return {"available": False, "reason": f"capture failed: {type(exc).__name__}: {exc}"}


# ----------------------------------------------------------------------------------------------- #
# (B) sparsity
# ----------------------------------------------------------------------------------------------- #
@torch.no_grad()
def structural_sparsity(mask: torch.Tensor) -> Dict[str, float]:
    """adjacency density = mean(mask); fraction of the NxN attention matrix that is masked out."""
    N = mask.size(-1)
    density = mask.mean().item()                      # = (mean out_degree + 1) / N
    return {"N": N, "density": density, "sparsity": 1.0 - density,
            "mean_active_per_row": density * N}


@torch.no_grad()
def temporal_sparsity(model: GraphLoopController, inputs, eps: float) -> Dict[str, float]:
    """adaptive effective_depth/t_max; fraction of max loop-compute skipped by the halt head."""
    feats, mask, cur, cidx = inputs
    out = model.act_adaptive(feats, mask, cur, cidx, eps=eps)
    eff = out["effective_depth"].float()
    t_max = float(model.t_max)
    mean_depth = eff.mean().item()
    return {"t_max": t_max, "mean_effective_depth": mean_depth,
            "p90_effective_depth": float(torch.quantile(eff, 0.9).item()),
            "depth_fraction": mean_depth / t_max,
            "compute_skipped": 1.0 - mean_depth / t_max}


@torch.no_grad()
def contraction_delta_sparsity(model: GraphLoopController, inputs, eps: float) -> Dict[str, object]:
    """Per-loop fraction of latent dims with |h_t - h_{t-1}| < eps (converged -> skippable).

    Recompute h_t from the SAME update rule the model uses (h = a_bar*h + e + block(h,mask)) so we
    can diff successive latents directly. Reports the converged-fraction curve over t (should rise)
    and the late-loop average. eps is on the per-dim per-step delta in latent units.
    """
    feats, mask, cur, cidx = inputs
    e = model.in_proj(feats)
    a_bar = model.a_bar()
    h = e
    t_max = model.t_max
    fracs: List[float] = []                            # converged fraction per loop
    mean_abs: List[float] = []                         # mean |delta| per loop (for context)
    for _ in range(t_max):
        h_new = a_bar * h + e + model.block(h, mask)
        delta = (h_new - h).abs()                      # (B, N, d) per-latent-dim change this loop
        fracs.append((delta < eps).float().mean().item())
        mean_abs.append(delta.mean().item())
        h = h_new
    half = max(1, t_max // 2)
    late_frac = sum(fracs[half:]) / len(fracs[half:])
    early_frac = sum(fracs[:half]) / len(fracs[:half])
    return {"eps": eps, "per_loop_converged_frac": fracs, "per_loop_mean_abs_delta": mean_abs,
            "early_converged_frac": early_frac, "late_converged_frac": late_frac,
            "last_loop_converged_frac": fracs[-1]}


# ----------------------------------------------------------------------------------------------- #
# driver
# ----------------------------------------------------------------------------------------------- #
@dataclass
class Config:
    device: str = "cuda"
    tier: str = "hard"
    n_nodes: int = 16
    out_degree: int = 2
    d: int = 128
    heads: int = 4
    d_ff: int = 512
    t_max: int = 12
    seed: int = 0
    batch: int = 256          # serving batch for throughput
    n_iter: int = 50          # timed iters per measurement
    n_warm: int = 10          # warmup iters (kernel autotune / cache warm)
    eps_halt: float = 0.05    # ACT cumulative-halt threshold (matches act_adaptive default)
    eps_delta: float = 1e-2   # per-dim converged threshold for delta-sparsity
    ckpt: str = ""            # optional state_dict; default = fresh init (timing/sparsity-structure)
    depths: List[int] = field(default_factory=lambda: [1, 2, 4, 8, 12])


def run(cfg: Config) -> dict:
    if cfg.device.startswith("cuda") and not torch.cuda.is_available():
        print("[warn] cuda requested but not available -> falling back to cpu")
        cfg.device = "cpu"
    dev = cfg.device
    torch.manual_seed(cfg.seed)

    gym = GraphToolGym(n_nodes=cfg.n_nodes, out_degree=cfg.out_degree, seed=cfg.seed)
    model = GraphLoopController(d=cfg.d, n_heads=cfg.heads, d_ff=cfg.d_ff,
                               t_max=cfg.t_max, contractive=True).to(dev).eval()
    if cfg.ckpt:
        sd = torch.load(cfg.ckpt, map_location=dev)
        model.load_state_dict(sd.get("model", sd) if isinstance(sd, dict) else sd)
        print(f"[ckpt] loaded {cfg.ckpt}")

    batch_inputs = make_inputs(gym, cfg.tier, cfg.batch, dev)
    single_inputs = make_inputs(gym, cfg.tier, 1, dev)

    rt_batch = realtime(model, batch_inputs, dev, cfg.depths, cfg.n_iter, cfg.n_warm, cfg.batch)
    rt_single = realtime(model, single_inputs, dev, cfg.depths, cfg.n_iter, cfg.n_warm, 1)
    cg = cuda_graph_note(model, single_inputs, dev, cfg.t_max, cfg.n_iter, cfg.n_warm)

    struct = structural_sparsity(batch_inputs[1])
    temporal = temporal_sparsity(model, batch_inputs, cfg.eps_halt)
    delta = contraction_delta_sparsity(model, batch_inputs, cfg.eps_delta)

    result = {
        "config": {k: getattr(cfg, k) for k in vars(cfg)},
        "device": dev,
        "params": param_count(model),
        "realtime_batch": rt_batch,
        "realtime_single": rt_single,
        "cuda_graph": cg,
        "structural_sparsity": struct,
        "temporal_sparsity": temporal,
        "contraction_delta_sparsity": delta,
    }
    _print_report(cfg, result)
    return result


def _print_report(cfg: Config, r: dict) -> None:
    dev = r["device"]
    gpu = torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu"
    bar = "=" * 78
    print("\n" + bar)
    print(f"LOOPED PLANNER -- REAL-TIME & SPARSITY   device={dev} ({gpu})")
    print(f"  GraphLoopController d={cfg.d} heads={cfg.heads} d_ff={cfg.d_ff} t_max={cfg.t_max} "
          f"contractive=True  params={r['params']:,}")
    print(f"  task: tier={cfg.tier} N={cfg.n_nodes} out_degree={cfg.out_degree}  "
          f"serving batch={cfg.batch}  timed iters={cfg.n_iter} (warm {cfg.n_warm})")
    print(bar)

    # ---- (A) real-time ----
    print("\n(A) REAL-TIME  -- ms/plan, plans/sec, planning fps (1000/ms)")
    print(f"  BATCHED (B={cfg.batch}; one batched call = {cfg.batch} plans):")
    print(f"    {'depth':>9} | {'ms/batch':>9} | {'ms/plan':>9} | {'plans/sec':>11} | {'batch fps':>9}")
    print(f"    {'-'*9}-+-{'-'*9}-+-{'-'*9}-+-{'-'*11}-+-{'-'*9}")
    for label in [f"T={T}" for T in cfg.depths] + ["adaptive"]:
        m = r["realtime_batch"][label]
        print(f"    {label:>9} | {m['ms_per_batch']:9.3f} | {m['ms_per_plan']:9.4f} | "
              f"{m['plans_per_sec']:11.0f} | {m['planning_fps']:9.1f}")
    print(f"\n  SINGLE (B=1; the online per-step agent regime):")
    print(f"    {'depth':>9} | {'ms/plan':>9} | {'plans/sec':>11} | {'planning fps':>12}")
    print(f"    {'-'*9}-+-{'-'*9}-+-{'-'*11}-+-{'-'*12}")
    for label in [f"T={T}" for T in cfg.depths] + ["adaptive"]:
        m = r["realtime_single"][label]
        print(f"    {label:>9} | {m['ms_per_plan']:9.3f} | {m['plans_per_sec']:11.0f} | "
              f"{m['planning_fps']:12.1f}")

    cg = r["cuda_graph"]
    print("\n  CUDA-graph vs eager (full T-loop, B=1, launch-bound regime):")
    if cg.get("available"):
        print(f"    eager  {cg['eager_ms_per_batch']:.3f} ms  ->  graph {cg['graph_ms_per_batch']:.3f} ms"
              f"   speedup {cg['speedup_x']:.2f}x  (T={cg['T']})")
        print("    note: tiny d=128/N=16 kernels => Python+launch overhead dominates; capturing the")
        print("          whole loop into one graph removes per-iter launch cost -- the expected win here.")
    else:
        print(f"    n/a -- {cg.get('reason')}")
        print("    note: on cuda this captures the full T-loop into one CUDAGraph; the d=128/N=16")
        print("          kernels are launch-bound, so graph replay removes per-iter launch overhead.")

    # ---- (B) sparsity ----
    print("\n(B) SPARSITY  -- three measured kinds")

    s = r["structural_sparsity"]
    print(f"\n  (i) STRUCTURAL (adjacency-mask density):")
    print(f"      N={s['N']}  density=mean(mask)={s['density']:.4f}  "
          f"mean active/row={s['mean_active_per_row']:.2f}")
    print(f"      -> attention is {100*s['sparsity']:.1f}% sparse "
          f"({100*s['sparsity']:.1f}% of the NxN score matrix is masked to -inf).")

    t = r["temporal_sparsity"]
    print(f"\n  (ii) TEMPORAL / adaptive-halt (effective_depth / t_max):")
    print(f"      mean effective_depth={t['mean_effective_depth']:.2f} / t_max={t['t_max']:.0f}  "
          f"(p90={t['p90_effective_depth']:.1f})")
    print(f"      -> halt head SKIPS {100*t['compute_skipped']:.1f}% of max loop-compute on average "
          f"(uses {100*t['depth_fraction']:.1f}%).")

    d = r["contraction_delta_sparsity"]
    print(f"\n  (iii) CONTRACTION DELTA-SPARSITY (frac of dims with |h_t - h_(t-1)| < {d['eps']}):")
    print(f"      {'loop t':>7} | {'converged frac':>14} | {'mean |delta|':>12}")
    print(f"      {'-'*7}-+-{'-'*14}-+-{'-'*12}")
    for i, (fr, ad) in enumerate(zip(d["per_loop_converged_frac"], d["per_loop_mean_abs_delta"]), 1):
        print(f"      {i:>7} | {fr:14.3f} | {ad:12.4e}")
    print(f"      early-half avg={d['early_converged_frac']:.3f}  "
          f"late-half avg={d['late_converged_frac']:.3f}  last-loop={d['last_loop_converged_frac']:.3f}")

    # ---- headline ----
    print("\n" + bar)
    print(f"  HEADLINE: {100*d['late_converged_frac']:.1f}% of late-loop compute is on "
          f"already-converged dims -> skippable.")
    print(f"            (+ {100*t['compute_skipped']:.1f}% of loops skipped by adaptive halt, "
          f"+ {100*s['sparsity']:.1f}% of attention masked by graph structure.)")
    print(bar + "\n")


def main():
    base = Config()
    p = argparse.ArgumentParser(description=__doc__)
    for k in vars(base):
        if k == "depths":
            p.add_argument("--depths", type=int, nargs="+", default=base.depths)
        else:
            v = getattr(base, k)
            p.add_argument(f"--{k}", type=type(v), default=v)
    cfg = Config(**vars(p.parse_args()))
    run(cfg)


if __name__ == "__main__":
    main()
