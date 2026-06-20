"""LoopAgent solving MiniGrid DoorKey with the LOOPED WORLD-MODEL PLANNER (not BFS).

Train a GraphLoopController on random 8x8 grid value-iteration mazes, then drive the agent through
the long-horizon DoorKey task (key -> open door -> goal) by, at each step, running the looped model
to value-iterate over the current grid at ADAPTIVE latent depth and moving toward the highest-value
successor. The model's value field IS the plan; loop depth is the test-time compute. Built on the
BFS-validated env loop (minigrid_solve_check). Run: PYTHONPATH=/work/pydeps python -m
loopagent.minigrid_loop_demo --device cuda.
"""

from __future__ import annotations

import argparse
import collections
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import gymnasium as gym
import minigrid  # noqa: F401  registers envs

from .graph_model import GraphLoopController, param_count

W = H = 8
N = W * H
DIRS = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}


def nid(x, y):
    return y * W + x


# --------------------------------------------------------------------------- grid value-iteration gym
class GridMazeGym:
    def __init__(self, seed=0, wall_frac=0.22):
        self.rng = np.random.default_rng(seed)
        self.wf = wall_frac

    def _bfs(self, g, goal):
        dist = -np.ones((H, W), int)
        dist[goal[1], goal[0]] = 0
        q = collections.deque([goal])
        while q:
            x, y = q.popleft()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < W and 0 <= ny < H and g[ny, nx] and dist[ny, nx] < 0:
                    dist[ny, nx] = dist[y, x] + 1
                    q.append((nx, ny))
        return dist

    def _maze(self):
        while True:
            g = np.zeros((H, W), bool)
            g[1:H - 1, 1:W - 1] = True
            for y in range(1, H - 1):
                for x in range(1, W - 1):
                    if self.rng.random() < self.wf:
                        g[y, x] = False
            free = [(x, y) for y in range(H) for x in range(W) if g[y, x]]
            if len(free) < 6:
                continue
            cur = free[self.rng.integers(len(free))]
            goal = free[self.rng.integers(len(free))]
            if cur == goal:
                continue
            dist = self._bfs(g, goal)
            if dist[cur[1], cur[0]] <= 0:
                continue
            return g, cur, goal, dist

    def batch(self, B, dev):
        feats = torch.zeros(B, N, 2); mask = torch.zeros(B, N, N); cur_succ = torch.zeros(B, N)
        cidx = torch.zeros(B, dtype=torch.long); y = torch.zeros(B, dtype=torch.long); dd = torch.zeros(B, dtype=torch.long)
        for b in range(B):
            g, cur, goal, dist = self._maze()
            for i in range(N):
                mask[b, i, i] = 1
            for yy in range(H):
                for x in range(W):
                    if not g[yy, x]:
                        continue
                    i = nid(x, yy)
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nx, ny = x + dx, yy + dy
                        if 0 <= nx < W and 0 <= ny < H and g[ny, nx]:
                            mask[b, i, nid(nx, ny)] = 1
            feats[b, nid(*goal), 0] = 1; feats[b, nid(*cur), 1] = 1
            cidx[b] = nid(*cur)
            best, bestd = None, 1e9
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cur[0] + dx, cur[1] + dy
                if 0 <= nx < W and 0 <= ny < H and g[ny, nx]:
                    cur_succ[b, nid(nx, ny)] = 1
                    if 0 <= dist[ny, nx] < bestd:
                        bestd = dist[ny, nx]; best = nid(nx, ny)
            y[b] = best if best is not None else nid(*cur)
            dd[b] = max(1, int(dist[cur[1], cur[0]]))
        return (feats.to(dev), mask.to(dev), cur_succ.to(dev), cidx.to(dev), y.to(dev), dd.to(dev))


def train(dev, steps=1800, t_max=12):
    torch.manual_seed(0)
    gym_ = GridMazeGym(seed=0)
    m = GraphLoopController(d=128, n_heads=4, d_ff=512, t_max=t_max, contractive=True).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-4)
    m.train()
    for _ in range(steps):
        feats, mask, cur_succ, cidx, y, dd = gym_.batch(128, dev)
        out = m(feats, mask, cur_succ, cidx, T=t_max, return_traj=True)
        traj = out["traj"]; wsum = act = halt = 0.0
        for t, h in enumerate(traj):
            w = (t + 1) / len(traj); wsum += w
            act = act + w * F.cross_entropy(h["action_logits"], y)
            ht = (torch.full_like(y, t + 1) >= dd).float()
            halt = halt + F.binary_cross_entropy(h["halt"].clamp(1e-5, 1 - 1e-5), ht)
        loss = act / wsum + 0.3 * halt / len(traj)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval()
    return m


# --------------------------------------------------------------------------- DoorKey rollout (model-driven)
def rollout(m, dev, seed, t_max=12, save=False, cap=None):
    env = gym.make("MiniGrid-DoorKey-8x8-v0", render_mode="rgb_array", tile_size=40)
    env.reset(seed=seed); u = env.unwrapped
    frames = [env.render()]; rec = {"rew": 0.0, "term": False, "steps": 0, "depths": []}
    tele = {"value": None, "depth": 0.0, "leg": "start"}
    if cap is not None:
        cap.append({"rgb": frames[0], "agent": tuple(u.agent_pos), "dir": int(u.agent_dir),
                    "value": None, "depth": 0.0, "leg": "start"})

    def cell_free(x, y):
        if not (0 <= x < W and 0 <= y < H):
            return False
        o = u.grid.get(x, y)
        if o is None or o.type == "goal":
            return True
        if o.type == "door":
            return o.is_open
        return False

    def find(t):
        for y in range(H):
            for x in range(W):
                o = u.grid.get(x, y)
                if o and o.type == t:
                    return (x, y)
        return None

    def step(a):
        _, r, term, trunc, _ = env.step(a); frames.append(env.render())
        rec["steps"] += 1; rec["rew"] = max(rec["rew"], r); rec["term"] = rec["term"] or term
        if cap is not None:
            cap.append({"rgb": frames[-1], "agent": tuple(u.agent_pos), "dir": int(u.agent_dir),
                        "value": tele["value"], "depth": tele["depth"], "leg": tele["leg"]})
        return term or trunc

    def face(dx, dy):
        for _ in range(3):
            if u.agent_dir == DIRS[(dx, dy)]:
                return
            step(1)

    @torch.no_grad()
    def model_next(target):
        """Value-iterate over the current grid (goal=target) at adaptive depth; return best free
        successor of the agent + the latent depth used."""
        ax, ay = u.agent_pos
        feats = torch.zeros(1, N, 2, device=dev); mask = torch.zeros(1, N, N, device=dev); cs = torch.zeros(1, N, device=dev)
        passable = lambda x, y: cell_free(x, y) or (x, y) == target
        for i in range(N):
            mask[0, i, i] = 1
        for yy in range(H):
            for x in range(W):
                if not passable(x, yy):
                    continue
                i = nid(x, yy)
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = x + dx, yy + dy
                    if passable(nx, ny):
                        mask[0, i, nid(nx, ny)] = 1
        feats[0, nid(*target), 0] = 1; feats[0, nid(ax, ay), 1] = 1
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = ax + dx, ay + dy
            if cell_free(nx, ny):
                cs[0, nid(nx, ny)] = 1
        if cs.sum() == 0:
            return None, 0
        out = m.act_adaptive(feats, mask, cs, torch.tensor([nid(ax, ay)], device=dev))
        choice = int(out["action_logits"].argmax(-1).item())
        d = float(out["effective_depth"].item()); rec["depths"].append(d)
        tele["value"] = out["value"][0].detach().cpu().numpy().reshape(H, W)
        tele["depth"] = d
        return (choice % W, choice // W), out

    def goto(target, stop_adjacent, leg=""):
        """Drive the agent toward target via the model's value field until at/adjacent to it."""
        tele["leg"] = leg
        for _ in range(40):
            ax, ay = u.agent_pos
            if stop_adjacent and abs(ax - target[0]) + abs(ay - target[1]) == 1:
                return True
            if not stop_adjacent and (ax, ay) == target:
                return True
            nc, _ = model_next(target)
            if nc is None or nc == (ax, ay):
                return False
            face(nc[0] - ax, nc[1] - ay)
            if step(2):
                return True
        return False

    key, door, goal = find("key"), find("door"), find("goal")
    if goto(key, True, "reach the key"):
        face(key[0] - u.agent_pos[0], key[1] - u.agent_pos[1]); step(3)        # pickup
    if goto(door, True, "open the door"):
        face(door[0] - u.agent_pos[0], door[1] - u.agent_pos[1]); step(5)      # toggle open
    goto(goal, False, "reach the goal")                                        # walk onto goal

    if save:
        os.makedirs("results_minigrid", exist_ok=True)
        try:
            from PIL import Image
            idxs = sorted(set([0, len(frames) // 3, 2 * len(frames) // 3, len(frames) - 1]))
            for i, k in enumerate(idxs):
                Image.fromarray(frames[k]).save(f"results_minigrid/loop_doorkey_{i}.png")
        except Exception as e:
            print("  (render save skipped:", e, ")")
    env.close()
    md = float(np.mean(rec["depths"])) if rec["depths"] else 0.0
    return (rec["term"] and rec["rew"] > 0), rec["steps"], md


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda"); p.add_argument("--steps", type=int, default=1800)
    a = p.parse_args()
    dev = a.device
    t0 = time.time()
    m = train(dev, steps=a.steps)
    print(f"[train] grid looped world-model trained in {time.time()-t0:.1f}s  ({param_count(m)/1e6:.2f}M params)")
    n_ok = 0
    for s in range(5):
        ok, steps, md = rollout(m, dev, s, save=(s == 0))
        n_ok += ok
        print(f"  DoorKey seed {s}: solved={ok}  env_steps={steps}  mean_latent_depth={md:.1f}")
    print(f"==== LoopAgent (looped world-model planner) solved {n_ok}/5 DoorKey via latent-depth planning ====")


if __name__ == "__main__":
    main()
