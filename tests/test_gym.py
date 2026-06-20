"""Tests for the synthetic tool-use gym: correctness, non-triviality, and the depth knob.

The key property: a depth-k-bounded policy is correct ONLY on steps whose hop_depth == k, so
shallow reasoning provably fails on deep steps -> latent depth must scale with difficulty.
Pure stdlib. Run:  python3 tests/test_gym.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from loopagent.gym import (  # noqa: E402
    ToolGym, TIERS, oracle_action, k_hop_policy, policy_accuracy,
)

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


def all_steps(gym, n=400, length=6, tier="med"):
    return [s for ep in gym.batch(n, length, tier) for s in ep.steps]


def main() -> int:
    gym = ToolGym(n_actions=16, seed=0)

    print("[1] correctness: correct_action == P^d(s0); oracle is perfect")
    steps = all_steps(gym, 300)
    ok = True
    for s in steps:
        cur = s.s0
        for _ in range(s.hop_depth):
            cur = s.table[cur]
        if cur != s.correct_action:
            ok = False
            break
    check("correct_action equals the d-hop pointer target", ok)
    check("oracle policy is 100% accurate", policy_accuracy(steps, oracle_action) == 1.0)
    check("observation is [s0] + permutation table", steps[0].observation() == [steps[0].s0] + steps[0].table)
    check("traps are wrong actions only", all(s.correct_action not in s.trap_actions for s in steps))

    print("\n[2] non-triviality: a depth-bounded policy fails on deeper steps")
    # 1-hop policy: perfect on d==1, should miss most d>1 steps
    d1 = [s for s in steps if s.hop_depth == 1]
    deep = [s for s in steps if s.hop_depth >= 3]
    acc1_on_d1 = policy_accuracy(d1, lambda s: k_hop_policy(s, 1))
    acc1_on_deep = policy_accuracy(deep, lambda s: k_hop_policy(s, 1))
    print(f"     1-hop policy: acc on d==1 = {acc1_on_d1:.2f}   acc on d>=3 = {acc1_on_deep:.2f}")
    check("1-hop policy perfect on d==1", acc1_on_d1 == 1.0)
    check("1-hop policy fails most d>=3 steps (depth needed)", acc1_on_deep < 0.4, f"acc={acc1_on_deep:.2f}")

    # a depth-k policy matches exactly the steps of hop_depth==k -> the per-depth diagonal
    print("     depth-k policy accuracy by true hop-depth (diagonal => depth-bounded):")
    for k in (1, 2, 4):
        sk = [s for s in steps if s.hop_depth == k]
        if sk:
            a = policy_accuracy(sk, lambda s, kk=k: k_hop_policy(s, kk))
            print(f"       k={k} on d=={k}: {a:.2f}")
            check(f"depth-{k} policy solves its own depth", a == 1.0)

    print("\n[3] the difficulty knob: tiers shift mean hop-depth")
    means = {}
    for tier in ("easy", "med", "hard"):
        st = all_steps(ToolGym(seed=1), 300, tier=tier)
        means[tier] = sum(s.hop_depth for s in st) / len(st)
    print(f"     mean hop-depth: easy={means['easy']:.2f}  med={means['med']:.2f}  hard={means['hard']:.2f}")
    check("easy < med < hard mean hop-depth", means["easy"] < means["med"] < means["hard"], str(means))

    print("\n[4] irreversibility: traps cause episode failure")
    s = steps[0]
    a_trap = s.trap_actions[0]
    check("taking a trap action is a failure", s.is_failure(a_trap))
    check("taking the correct action is not a failure", not s.is_failure(s.correct_action))

    print(f"\n==== {_passed} passed, {_failed} failed ====")
    return 1 if _failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
