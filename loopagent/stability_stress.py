"""High-T contraction stress: does Parcae's negative-diagonal gate actually keep deep unrolls
stable? Train looped controllers with contraction ON vs OFF at t_max=32 and eval the hidden-norm
and accuracy out to T=32. ON should stay bounded with accuracy flat-after-saturation; OFF (a_bar=1,
e re-injected every loop) should see the latent norm grow and accuracy degrade at high T.
8 cells = {ON, OFF} x 4 seeds, one B300 each. Run: `python -m loopagent.stability_stress`.
"""

import json
import os
import subprocess
import sys

COMMON = ["--tier", "hard", "--n_nodes", "24", "--out_degree", "2", "--t_max", "32", "--steps", "2000"]
CELLS = [(f"{'on' if c else 'off'}.s{s}", ["--contraction", str(c), "--seed", str(s)])
         for c in (1, 0) for s in range(4)]
SHOW = [1, 4, 8, 16, 32]


def launch():
    os.makedirs("results_stab", exist_ok=True)
    procs = []
    for i, (label, args) in enumerate(CELLS):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i))
        cmd = ([sys.executable, "-m", "loopagent.graph_train", "--device", "cuda", "--model", "looped",
                "--out", f"results_stab/cell_{i}.json"] + COMMON + args)
        print(f"  GPU{i}  {label}")
        procs.append(subprocess.Popen(cmd, env=env))
    for p in procs:
        p.wait()


def load():
    return {lab: (json.load(open(f"results_stab/cell_{i}.json"))
                  if os.path.exists(f"results_stab/cell_{i}.json") else None)
            for i, (lab, _) in enumerate(CELLS)}


def at(d, t):
    d = d or {}
    return d.get(str(t), d.get(t))


def ms(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    if not xs:
        return float("nan"), float("nan")
    m = sum(xs) / len(xs)
    return m, (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5


def aggregate(res):
    print("\n" + "=" * 70)
    print("CONTRACTION STRESS @ t_max=32  (Parcae on vs off, 4 seeds each)")
    print("=" * 70)
    for grp, name in (("on", "contraction ON "), ("off", "contraction OFF")):
        cells = [res.get(f"{grp}.s{s}") for s in range(4)]
        cells = [c for c in cells if c]
        if not cells:
            continue
        print(f"\n  {name} (mean over {len(cells)} seeds)")
        print("    T:        " + "  ".join(f"{t:>8d}" for t in SHOW))
        acc = [ms([at(c["curve"], t) for c in cells])[0] for t in SHOW]
        nrm = [ms([at(c["h_norm"], t) for c in cells])[0] for t in SHOW]
        print("    accuracy: " + "  ".join(f"{a:8.3f}" for a in acc))
        print("    h_norm:   " + "  ".join(f"{n:8.2g}" for n in nrm))
    on = [res.get(f"on.s{s}") for s in range(4)]
    off = [res.get(f"off.s{s}") for s in range(4)]
    on = [c for c in on if c]; off = [c for c in off if c]
    if on and off:
        on_acc32 = ms([at(c["curve"], 32) for c in on])[0]
        off_acc32 = ms([at(c["curve"], 32) for c in off])[0]
        on_n32 = ms([at(c["h_norm"], 32) for c in on])[0]
        off_n32 = ms([at(c["h_norm"], 32) for c in off])[0]
        on_n4 = ms([at(c["h_norm"], 4) for c in on])[0]
        off_n4 = ms([at(c["h_norm"], 4) for c in off])[0]
        print("\n  >>> VERDICT @ T=32:")
        print(f"      norm growth T4->T32:  ON x{on_n32/on_n4:.1f}   OFF x{off_n32/off_n4:.1f}   "
              f"(OFF/ON norm ratio at T=32 = {off_n32/on_n32:.1f}x)")
        print(f"      accuracy @ T=32:      ON {on_acc32:.3f}   OFF {off_acc32:.3f}   "
              f"(delta {on_acc32 - off_acc32:+.3f} in favor of contraction)")
        verdict = ("contraction keeps deep unrolls stable; OFF degrades/explodes"
                   if (off_n32 / max(on_n32, 1e-12) > 2 or on_acc32 - off_acc32 > 0.03)
                   else "ON and OFF still comparable even at T=32 — report honestly, do not overclaim")
        print(f"      => {verdict}")
    print("=" * 70)


if __name__ == "__main__":
    if "--aggregate-only" not in sys.argv:
        launch()
    aggregate(load())
