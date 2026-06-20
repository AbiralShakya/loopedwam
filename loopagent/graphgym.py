"""Graph value-iteration gym -- the architecture-MATCHED task (contraction fits fixed points).

A tool-dependency graph: nodes = tools, edge i->j means "tool i can hand off to tool j". Given a
goal tool `g`, the current tool `c`, the agent must pick the next tool on a SHORTEST path c->g.
The answer is the successor of c with minimum distance-to-goal -- a property of the distance field
`dist(., g)`, which is the FIXED POINT of value iteration. Computing it needs ~dist(c,g) rounds of
local propagation from the goal, so a model with latent depth T solves steps with dist <= ~T:
depth must scale with difficulty, and (unlike pointer-chasing) it converges to a fixed point, so a
Parcae-contractive loop is the right tool. Difficulty = dist(c, g). Pure stdlib.
"""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass
from typing import List, Dict

TIERS: Dict[str, List[int]] = {        # allowed current->goal distances per tier
    "easy": [1, 2],
    "med": [2, 3],
    "hard": [3, 4, 5],
    "xhard": [5, 6, 7],                 # OOD-depth: goals farther than any train distance
    "easymed": [1, 2, 3],              # train-shallow set for the extrapolation kill-shot
}


@dataclass
class GStep:
    n_nodes: int
    succ: List[List[int]]      # succ[i] = successors of node i (out-edges)
    current: int
    goal: int
    dist_c: int                # dist(current, goal) -- the difficulty label
    correct_action: int        # successor of current with min dist-to-goal

    def node_feats(self) -> List[List[float]]:
        """Per-node [is_goal, is_current] -- the only input marks; structure is in the mask."""
        return [[1.0 if i == self.goal else 0.0, 1.0 if i == self.current else 0.0]
                for i in range(self.n_nodes)]

    def adj_mask(self) -> List[List[int]]:
        """(N,N): node i attends to its successors + itself (self-loop avoids all-(-inf) rows)."""
        m = [[0] * self.n_nodes for _ in range(self.n_nodes)]
        for i in range(self.n_nodes):
            m[i][i] = 1
            for j in self.succ[i]:
                m[i][j] = 1
        return m

    def current_succ_mask(self) -> List[int]:
        """(N,): the candidate next-tools = successors of the current node."""
        m = [0] * self.n_nodes
        for j in self.succ[self.current]:
            m[j] = 1
        return m


def _bfs_dist(succ: List[List[int]], goal: int, n: int):
    radj = [[] for _ in range(n)]
    for i in range(n):
        for j in succ[i]:
            radj[j].append(i)
    dist = [None] * n
    dist[goal] = 0
    q = deque([goal])
    while q:
        u = q.popleft()
        for w in radj[u]:
            if dist[w] is None:
                dist[w] = dist[u] + 1
                q.append(w)
    return dist


class GraphToolGym:
    def __init__(self, n_nodes: int = 16, out_degree: int = 2, seed: int = 0):
        self.n = n_nodes
        self.k = out_degree
        self.rng = random.Random(seed)

    def _graph(self):
        n = self.n
        return [self.rng.sample([j for j in range(n) if j != i], self.k) for i in range(n)]

    def sample_step(self, tier: str = "med", max_tries: int = 300) -> GStep:
        allowed = TIERS[tier]
        for _ in range(max_tries):
            succ = self._graph()
            goal = self.rng.randrange(self.n)
            dist = _bfs_dist(succ, goal, self.n)
            cands = [i for i in range(self.n) if dist[i] in allowed]
            if not cands:
                continue
            cur = self.rng.choice(cands)
            sd = [((dist[s] if dist[s] is not None else 10 ** 9), s) for s in succ[cur]]
            correct = min(sd)[1]
            return GStep(self.n, succ, cur, goal, dist[cur], correct)
        # fallback: any reachable non-goal node, use its actual distance
        cur = next(i for i in range(self.n) if dist[i] not in (None, 0))
        sd = [((dist[s] if dist[s] is not None else 10 ** 9), s) for s in succ[cur]]
        return GStep(self.n, succ, cur, goal, dist[cur], min(sd)[1])

    def batch(self, n: int, tier: str = "med") -> List[GStep]:
        return [self.sample_step(tier) for _ in range(n)]


if __name__ == "__main__":
    gym = GraphToolGym(seed=0)
    ok = True
    for tier in ("easy", "med", "hard"):
        steps = gym.batch(500, tier)
        # correctness: correct_action is a successor of current with minimum dist-to-goal
        for s in steps:
            d = _bfs_dist(s.succ, s.goal, s.n_nodes)
            best = min((d[x] if d[x] is not None else 10 ** 9) for x in s.succ[s.current])
            if (d[s.correct_action] if d[s.correct_action] is not None else 10 ** 9) != best:
                ok = False
        md = sum(s.dist_c for s in steps) / len(steps)
        print(f"{tier:5s} mean dist_c={md:.2f}  correct-is-mindist={ok}")
    print("OK" if ok else "FAIL")
