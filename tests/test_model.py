"""Smoke + property tests for the looped latent controller.

Proves the three load-bearing claims of "latent test-time compute" (no tokens involved):
  1. it runs at every depth T and the outputs are well-formed;
  2. the recurrent dynamics are CONTRACTION-STABLE (A_bar in (0,1), hidden norm bounded,
     the per-step latent change SATURATES -- the Parcae curve shape);
  3. latent depth actually CHANGES the decision (T=1 differs from T=t_max),
     and the halt head yields a per-step effective depth (the deliberation meter).

Run (needs torch; CPU is fine):  python tests/test_model.py
"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loopagent.model import LoopController, param_count  # noqa: E402

_passed = 0
_failed = 0


def check(name, cond, detail=""):
    global _passed, _failed
    if cond:
        _passed += 1
        print(f"  PASS  {name}")
    else:
        _failed += 1
        print(f"  FAIL  {name}  {detail}")


def main() -> int:
    torch.manual_seed(0)
    B, M, d, n_actions, t_max = 4, 12, 256, 16, 16
    model = LoopController(d=d, n_heads=8, d_ff=1024, n_latent=8,
                           n_actions=n_actions, t_max=t_max).eval()
    ctx = torch.randn(B, M, d)
    print(f"[arch] params={param_count(model)/1e6:.2f}M  (weight-shared block reused T times)")

    print("\n[1] runs at every depth, outputs well-formed")
    depths = [1, 2, 4, 8, 16]
    outs = {}
    with torch.no_grad():
        for T in depths:
            o = model(ctx, T=T)
            outs[T] = o
            check(f"T={T}: finite outputs",
                  all(torch.isfinite(o[k]).all() for k in ("action_logits", "value", "halt")))
    check("action_logits shape (B, n_actions)", tuple(outs[1]["action_logits"].shape) == (B, n_actions))
    check("value shape (B,)", tuple(outs[1]["value"].shape) == (B,))
    check("halt in [0,1]", bool((outs[8]["halt"] >= 0).all() and (outs[8]["halt"] <= 1).all()))

    print("\n[2] contraction stability (the Parcae property)")
    ab = model.a_bar()
    check("A_bar strictly in (0,1)^d", bool((ab > 0).all() and (ab < 1).all()),
          f"min={ab.min():.3f} max={ab.max():.3f}")
    with torch.no_grad():
        traj = model(ctx, T=t_max, return_traj=True)["traj"]
    norms = [h["h_mean_norm"].mean().item() for h in traj]
    check("hidden norm stays finite & bounded (no explosion)",
          all(n == n and n < 1e3 for n in norms), f"norms={[round(n,1) for n in norms]}")
    print(f"     norm(T)         = {[round(n,1) for n in norms]}")
    # per-step change in the action decision should SATURATE (converge) -> the depth-curve shape
    logits = [h["action_logits"] for h in traj]
    deltas = [(logits[t] - logits[t - 1]).norm().item() for t in range(1, len(logits))]
    early = sum(deltas[:3]) / 3
    late = sum(deltas[-3:]) / 3
    print(f"     delta_logits(T) = {[round(x,3) for x in deltas]}")
    print(f"     early-avg={early:.3f}  late-avg={late:.3f}  (saturating if late < early)")
    check("per-step change saturates with depth (late < early)", late < early,
          f"early={early:.3f} late={late:.3f}")

    print("\n[3] latent depth changes the decision; halt gives effective depth")
    d1_16 = (outs[16]["action_logits"] - outs[1]["action_logits"]).norm().item()
    check("T=1 decision differs from T=16 (depth does work)", d1_16 > 1e-3, f"||delta||={d1_16:.4f}")
    with torch.no_grad():
        ad = model.act_adaptive(ctx)
    eff = ad["effective_depth"]
    check("adaptive effective depth in [1, t_max]",
          bool((eff >= 1).all() and (eff <= t_max).all()), f"depths={eff.tolist()}")
    print(f"     adaptive effective depth per item = {eff.tolist()}")

    print(f"\n==== {_passed} passed, {_failed} failed ====")
    return 1 if _failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
