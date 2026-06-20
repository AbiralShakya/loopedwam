"""Run the 8-cell experiment sweep -- one training+eval cell per B300 -- and aggregate into the
depth-vs-success money plot + ablation matrix. Run inside the container: `python -m loopagent.sweep`.

A 0.86M model does not need 8 GPUs for data-parallel; instead each GPU runs an INDEPENDENT cell
(seeds for error bars, difficulty tiers, ablations), which is the right way to saturate the box
and produce a robust curve. Cell i -> GPU i via CUDA_VISIBLE_DEVICES.
"""

import json
import os
import subprocess
import sys

# (label, extra args) -- cell i runs on GPU i
CELLS = [
    ("hard.s0", ["--tier", "hard", "--seed", "0", "--intermediate", "1", "--contraction", "1"]),
    ("hard.s1", ["--tier", "hard", "--seed", "1", "--intermediate", "1", "--contraction", "1"]),
    ("hard.s2", ["--tier", "hard", "--seed", "2", "--intermediate", "1", "--contraction", "1"]),
    ("hard.s3", ["--tier", "hard", "--seed", "3", "--intermediate", "1", "--contraction", "1"]),
    ("med.s0", ["--tier", "med", "--seed", "0", "--intermediate", "1", "--contraction", "1"]),
    ("easy.s0", ["--tier", "easy", "--seed", "0", "--intermediate", "1", "--contraction", "1"]),
    ("abl.terminal_only", ["--tier", "hard", "--seed", "0", "--intermediate", "0", "--contraction", "1"]),
    ("abl.no_contraction", ["--tier", "hard", "--seed", "0", "--intermediate", "1", "--contraction", "0"]),
]
SWEEP = [1, 2, 4, 8, 16]


def launch():
    os.makedirs("results", exist_ok=True)
    procs = []
    for i, (label, args) in enumerate(CELLS):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i))
        out = f"results/cell_{i}.json"
        cmd = [sys.executable, "-m", "loopagent.train", "--device", "cuda", "--out", out] + args
        print(f"  GPU{i}  {label:22s} -> {out}")
        procs.append((label, out, subprocess.Popen(cmd, env=env)))
    for label, _, p in procs:
        p.wait()
    return procs


def load():
    res = {}
    for i, (label, _) in enumerate(CELLS):
        path = f"results/cell_{i}.json"
        if os.path.exists(path):
            res[label] = json.load(open(path))
        else:
            res[label] = None
    return res


def mean_std(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return float("nan"), float("nan")
    m = sum(xs) / len(xs)
    v = sum((x - m) ** 2 for x in xs) / len(xs)
    return m, v ** 0.5


def row(label, curve):
    return f"  {label:22s} " + "  ".join(f"{curve[str(T)] if str(T) in curve else curve[T]:.2f}"
                                          for T in SWEEP)


def aggregate(res):
    def curve(label):
        r = res.get(label)
        return None if r is None else {int(k): v for k, v in r["curve"].items()}

    print("\n" + "=" * 64)
    print("DEPTH-vs-SUCCESS MONEY PLOT   (success rate at latent depth T)")
    print("=" * 64)
    print(f"  {'cell':22s} " + "  ".join(f" T={T:<2d}" for T in SWEEP))
    print("  " + "-" * 60)

    print("  -- MAIN: hard tier, mean +/- std over 4 seeds --")
    seeds = [curve(f"hard.s{s}") for s in range(4)]
    for T in SWEEP:
        m, sd = mean_std([c[T] for c in seeds if c])
        print(f"    T={T:<2d}: {m:.3f} +/- {sd:.3f}", end="   ")
    print()
    chance = 1.0 / 16
    print(f"    (chance = {chance:.3f}); rising+saturating curve => latent depth buys success")

    print("\n  -- DIFFICULTY: harder tiers need more depth (seed 0) --")
    for label in ("easy.s0", "med.s0", "hard.s0"):
        c = curve(label)
        if c:
            print(row(label, {T: c[T] for T in SWEEP}))

    print("\n  -- ABLATIONS (hard, seed 0) --")
    for label in ("hard.s0", "abl.terminal_only", "abl.no_contraction"):
        c = curve(label)
        if c:
            print(row(label, {T: c[T] for T in SWEEP}))
    print("    hard.s0 = full (intermediate sup + contraction);")
    print("    terminal_only = no intermediate-depth supervision; no_contraction = A_bar=1 (Parcae off)")

    print("\n  -- ADAPTIVE HALT (the Pareto point): match deep success at lower MEAN depth --")
    for label in ("hard.s0", "med.s0", "easy.s0"):
        r = res.get(label)
        if r:
            a = r["adaptive"]
            full = r["curve"]["16"] if "16" in r["curve"] else r["curve"][16]
            print(f"    {label:10s} adaptive acc={a['acc']:.3f} @ mean_depth={a['mean_depth']:.1f}"
                  f"   (vs fixed T=16 acc={full:.3f})")

    print("\n  -- per-hop-depth accuracy (hard.s0) [the diagonal: deeper hops, more loops] --")
    r = res.get("hard.s0")
    if r:
        pd = r["per_depth"]
        print("    " + "  ".join(f"d={k}:{v:.2f}" for k, v in sorted(pd.items(), key=lambda x: int(x[0]))))
    print("=" * 64)


if __name__ == "__main__":
    if "--aggregate-only" not in sys.argv:
        launch()
    aggregate(load())
