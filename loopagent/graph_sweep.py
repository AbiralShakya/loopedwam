"""8-cell graph value-iteration sweep, one B300 per cell, aggregated to the money plot.
`python -m loopagent.graph_sweep`  (inside the CUDA-13 container with --gpus all).
"""

import json
import os
import subprocess
import sys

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
SWEEP = [1, 2, 4, 8, 12]


def launch():
    os.makedirs("results_graph", exist_ok=True)
    procs = []
    for i, (label, args) in enumerate(CELLS):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i))
        out = f"results_graph/cell_{i}.json"
        cmd = [sys.executable, "-m", "loopagent.graph_train", "--device", "cuda", "--out", out] + args
        print(f"  GPU{i}  {label:22s}")
        procs.append(subprocess.Popen(cmd, env=env))
    for p in procs:
        p.wait()


def load():
    return {label: (json.load(open(f"results_graph/cell_{i}.json"))
                    if os.path.exists(f"results_graph/cell_{i}.json") else None)
            for i, (label, _) in enumerate(CELLS)}


def mean_std(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return float("nan"), float("nan")
    m = sum(xs) / len(xs)
    return m, (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5


def curve_of(res, label):
    r = res.get(label)
    return None if r is None else {int(k): v for k, v in r["curve"].items()}


def row(label, c):
    return f"  {label:22s} " + "  ".join(f"{c[T]:.2f}" for T in SWEEP)


def aggregate(res):
    print("\n" + "=" * 66)
    print("DEPTH-vs-SUCCESS MONEY PLOT  (graph value-iteration; success at latent depth T)")
    print("=" * 66)
    print(f"  {'cell':22s} " + "  ".join(f" T={T:<2d}" for T in SWEEP))
    print("  " + "-" * 60)
    print("  -- MAIN: hard tier, mean +/- std over 4 seeds --")
    seeds = [curve_of(res, f"hard.s{s}") for s in range(4)]
    for T in SWEEP:
        m, sd = mean_std([c[T] for c in seeds if c])
        print(f"    T={T:<2d}: {m:.3f} +/- {sd:.3f}", end="   ")
    print("\n    (chance ~ 1/out_degree = 0.50 on 2 successors); rising => latent depth buys success")
    print("\n  -- DIFFICULTY: farther goal needs more depth (seed 0) --")
    for label in ("easy.s0", "med.s0", "hard.s0"):
        c = curve_of(res, label)
        if c:
            print(row(label, c))
    print("\n  -- ABLATIONS (hard, seed 0) --")
    for label in ("hard.s0", "abl.terminal_only", "abl.no_contraction"):
        c = curve_of(res, label)
        if c:
            print(row(label, c))
    print("    full = intermediate-sup + contraction; terminal_only = no intermediate sup;")
    print("    no_contraction = A_bar=1 (Parcae off -> expect instability at high T)")
    print("\n  -- ADAPTIVE HALT (Pareto): match deep success at lower MEAN depth --")
    for label in ("hard.s0", "med.s0", "easy.s0"):
        r = res.get(label)
        if r:
            a = r["adaptive"]
            full = r["curve"].get("12") or r["curve"].get(12)
            print(f"    {label:10s} adaptive acc={a['acc']:.3f} @ mean_depth={a['mean_depth']:.1f}"
                  f"   (vs fixed T=12 acc={full:.3f})")
    print("\n  -- per-distance accuracy (hard.s0) [farther current node => needs deeper loops] --")
    r = res.get("hard.s0")
    if r:
        print("    " + "  ".join(f"d={k}:{v:.2f}" for k, v in sorted(r["per_dist"].items(),
                                                                     key=lambda x: int(x[0]))))
    print("=" * 66)


if __name__ == "__main__":
    if "--aggregate-only" not in sys.argv:
        launch()
    aggregate(load())
