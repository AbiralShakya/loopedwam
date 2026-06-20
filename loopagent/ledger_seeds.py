"""Seed-replicated fairness ledger across all 8 B300s -> error bars on BOTH sides of the
head-to-head. L (looped) x4 seeds, non-looped d4 x2, d12 x1, reactive x1. Run:
`python -m loopagent.ledger_seeds`.
"""

import json
import os
import subprocess
import sys

COMMON = ["--tier", "hard", "--n_nodes", "24", "--out_degree", "2", "--t_max", "12", "--steps", "2500"]
CELLS = [
    ("L.s0", ["--model", "looped", "--seed", "0"]),
    ("L.s1", ["--model", "looped", "--seed", "1"]),
    ("L.s2", ["--model", "looped", "--seed", "2"]),
    ("L.s3", ["--model", "looped", "--seed", "3"]),
    ("D4.s0", ["--model", "unshared", "--depth", "4", "--seed", "0"]),
    ("D4.s1", ["--model", "unshared", "--depth", "4", "--seed", "1"]),
    ("D12.s0", ["--model", "unshared", "--depth", "12", "--seed", "0"]),
    ("react.s0", ["--model", "unshared", "--depth", "1", "--seed", "0"]),
]
SWEEP = [1, 2, 4, 8, 12]


def launch():
    os.makedirs("results_ledger", exist_ok=True)
    procs = []
    for i, (lab, args) in enumerate(CELLS):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i))
        cmd = [sys.executable, "-m", "loopagent.graph_train", "--device", "cuda",
               "--out", f"results_ledger/cell_{i}.json"] + COMMON + args
        print(f"  GPU{i}  {lab}")
        procs.append(subprocess.Popen(cmd, env=env))
    for p in procs:
        p.wait()


def load():
    return {lab: (json.load(open(f"results_ledger/cell_{i}.json"))
                  if os.path.exists(f"results_ledger/cell_{i}.json") else None)
            for i, (lab, _) in enumerate(CELLS)}


def ms(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    if not xs:
        return float("nan"), float("nan")
    m = sum(xs) / len(xs)
    return m, (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5


def at(c, t):
    c = c or {}
    return c.get(str(t), c.get(t))


def aggregate(res):
    print("\n" + "=" * 70)
    print("SEED-REPLICATED LEDGER (hard tier) — mean +/- std, both sides")
    print("=" * 70)
    Ls = [res.get(f"L.s{s}") for s in range(4)]; Ls = [c for c in Ls if c]
    if Ls:
        print(f"\n  L looped (ours), {len(Ls)} seeds, {Ls[0]['params']/1e6:.2f}M params:")
        for t in SWEEP:
            m, sd = ms([at(c["curve"], t) for c in Ls])
            print(f"    T={t:<2d}: {m:.3f} +/- {sd:.3f}", end="")
        print()
        am, asd = ms([c["adaptive"]["acc"] for c in Ls])
        dm, dsd = ms([c["adaptive"]["mean_depth"] for c in Ls])
        print(f"    adaptive: {am:.3f} +/- {asd:.3f}  @ mean_depth {dm:.1f} +/- {dsd:.1f}")
    D4 = [res.get(f"D4.s{s}") for s in range(2)]; D4 = [c for c in D4 if c]
    if D4:
        m, sd = ms([at(c["curve"], 4) for c in D4])
        print(f"\n  non-looped d4, {len(D4)} seeds, {D4[0]['params']/1e6:.2f}M params (4x): {m:.3f} +/- {sd:.3f}  (flat, no scaling)")
    for lab, name in (("D12.s0", "non-looped d12"), ("react.s0", "reactive d1")):
        r = res.get(lab)
        if r:
            print(f"  {name}, {r['params']/1e6:.2f}M: {at(r['curve'], 12):.3f}  (flat)")
    if Ls and D4:
        lm = ms([at(c["curve"], 4) for c in Ls])[0]
        d4m = ms([at(c["curve"], 4) for c in D4])[0]
        print(f"\n  >>> @ depth 4 (matched compute): L {lm:.3f} vs non-looped-d4 {d4m:.3f}, "
              f"~{D4[0]['params']/Ls[0]['params']:.0f}x fewer params; L also scales/adapts, d4 cannot.")
    print("=" * 70)


if __name__ == "__main__":
    if "--aggregate-only" not in sys.argv:
        launch()
    aggregate(load())
