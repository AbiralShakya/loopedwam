"""A synthetic tool-use gym with CONTROLLABLE per-step difficulty -- the data oracle.

The lesson carried from the robot project: engineer difficulty so the depth curve is provably
non-flat, and get unlimited perfectly-labeled trajectories. Here difficulty is *reasoning hops*.

Each step is a pointer-chasing decision: the observation encodes a permutation table `P` over
the action set plus a start pointer `s0`. The correct tool is `P^d(s0)` -- following `d` pointers.
Computing it is inherently SEQUENTIAL (you must take one hop at a time), so a model with latent
depth `T` can only solve steps whose hop-depth `d <= ~T`. That makes latent recurrent depth
*necessary*, exactly the agent analog of VIN's "depth ~ path length", and gives a ground-truth
difficulty label `d` per step for the halt head.

Some wrong actions are IRREVERSIBLE traps: taking one ends the episode in failure. So a long
horizon compounds (you must be right every step) and "look before you act" matters -- the
simulate-before-act story. Pure stdlib so it runs anywhere.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import List, Dict, Tuple


@dataclass
class Step:
    s0: int                     # start pointer
    table: List[int]            # the permutation P over [0, n_actions)
    n_actions: int
    hop_depth: int              # d -- ground-truth reasoning hops (the difficulty label)
    correct_action: int         # y* = P^d(s0)
    trap_actions: List[int]     # wrong actions that END the episode if taken (irreversible)
    loop_targets: List[int] = field(default_factory=list)  # per-loop target P^min(t,d)(s0), t=1..max_hops

    def observation(self) -> List[int]:
        """The flat integer observation the encoder consumes: [s0, P[0], P[1], ...]."""
        return [self.s0] + list(self.table)

    def is_failure(self, action: int) -> bool:
        return action != self.correct_action and action in self.trap_actions


@dataclass
class Episode:
    steps: List[Step]
    goal_id: int = 0

    def __len__(self) -> int:
        return len(self.steps)


TIERS: Dict[str, List[int]] = {
    # hop-depth menu sampled uniformly per step
    "easy": [1, 1, 2],
    "med": [1, 2, 3, 4],
    "hard": [1, 2, 4, 6, 8, 8],
}


class ToolGym:
    def __init__(self, n_actions: int = 16, max_hops: int = 8, trap_frac: float = 0.25, seed: int = 0):
        assert n_actions >= 4
        self.n_actions = n_actions
        self.max_hops = max_hops
        self.trap_frac = trap_frac
        self.rng = random.Random(seed)

    def sample_step(self, hop_depth: int) -> Step:
        n = self.n_actions
        table = list(range(n))
        self.rng.shuffle(table)                 # a random permutation P
        s0 = self.rng.randrange(n)
        path = []                               # path[t-1] = P^t(s0), for t = 1..max_hops
        cur = s0
        for _ in range(self.max_hops):
            cur = table[cur]
            path.append(cur)
        correct = path[hop_depth - 1]           # y* = P^d(s0)
        # per-loop target: advance one hop per loop, then clamp at the answer (P^min(t,d))
        loop_targets = [path[min(t, hop_depth) - 1] for t in range(1, self.max_hops + 1)]
        wrong = [a for a in range(n) if a != correct]
        k = max(1, int(round(self.trap_frac * len(wrong))))
        traps = self.rng.sample(wrong, k)
        return Step(s0=s0, table=table, n_actions=n, hop_depth=hop_depth,
                    correct_action=correct, trap_actions=traps, loop_targets=loop_targets)

    def sample_episode(self, length: int = 6, tier: str = "med") -> Episode:
        menu = TIERS[tier]
        steps = [self.sample_step(self.rng.choice(menu)) for _ in range(length)]
        return Episode(steps=steps, goal_id=self.rng.randrange(1000))

    def batch(self, n_episodes: int, length: int = 6, tier: str = "med") -> List[Episode]:
        return [self.sample_episode(length, tier) for _ in range(n_episodes)]


# ---- reference policies (to prove the gym is non-trivial / depth-bounded) ----
def oracle_action(step: Step) -> int:
    """Ground truth -- always correct (used as the teacher for behavior cloning)."""
    return step.correct_action


def k_hop_policy(step: Step, k: int) -> int:
    """A depth-k-bounded policy: follows exactly k pointers. Correct iff step.hop_depth == k.

    This is the litmus test: a depth-bounded reasoner CANNOT solve steps deeper than its budget,
    which is precisely why latent loop depth has to scale with difficulty.
    """
    cur = step.s0
    for _ in range(k):
        cur = step.table[cur]
    return cur


def policy_accuracy(steps: List[Step], policy) -> float:
    if not steps:
        return 0.0
    return sum(1 for s in steps if policy(s) == s.correct_action) / len(steps)
