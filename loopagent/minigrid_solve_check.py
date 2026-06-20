"""Validate the MiniGrid DoorKey env loop with a pure-BFS planner (no model): extract grid ->
plan legs (key -> door -> goal) -> execute turn/forward/pickup/toggle -> render. If this solves +
renders, the looped planner just replaces BFS for path-planning. Run inside the container with
PYTHONPATH=/work/pydeps. Saves frames to results_minigrid/."""

import os
from collections import deque

import gymnasium as gym
import minigrid  # noqa: F401  -- registers the MiniGrid-* envs with gymnasium on import

DIRS = {(1, 0): 0, (0, 1): 1, (-1, 0): 2, (0, -1): 3}   # vec -> MiniGrid agent_dir


def solve(seed, save=False):
    env = gym.make("MiniGrid-DoorKey-8x8-v0", render_mode="rgb_array")
    env.reset(seed=seed)
    u = env.unwrapped
    W, H = u.grid.width, u.grid.height
    frames = [env.render()]
    done = {"term": False, "rew": 0.0, "steps": 0}

    def obj(x, y):
        return u.grid.get(x, y)

    def find(t):
        for y in range(H):
            for x in range(W):
                o = obj(x, y)
                if o and o.type == t:
                    return (x, y)
        return None

    def trav(x, y):
        if not (0 <= x < W and 0 <= y < H):
            return False
        o = obj(x, y)
        if o is None or o.type == "goal":
            return True
        if o.type == "door":
            return o.is_open
        return False

    def bfs(start, goals):
        q = deque([start]); prev = {start: None}
        while q:
            c = q.popleft()
            if c in goals:
                path = []
                while c is not None:
                    path.append(c); c = prev[c]
                return path[::-1]
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (c[0] + dx, c[1] + dy)
                if n not in prev and trav(*n):
                    prev[n] = c; q.append(n)
        return None

    def step(a):
        _, r, term, trunc, _ = env.step(a)
        frames.append(env.render()); done["steps"] += 1
        done["rew"] = max(done["rew"], r); done["term"] = done["term"] or term
        return term or trunc

    def face(dx, dy):
        want = DIRS[(dx, dy)]
        for _ in range(3):
            if u.agent_dir == want:
                return
            step(1)  # turn right until facing

    def walk(path):
        for i in range(1, len(path)):
            cx, cy = u.agent_pos; nx, ny = path[i]
            face(nx - cx, ny - cy); step(2)  # forward

    def adj(target):
        return {(target[0] + dx, target[1] + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if trav(target[0] + dx, target[1] + dy)}

    key, door, goal = find("key"), find("door"), find("goal")
    # leg 1: go adjacent to key, face it, pick up
    p = bfs(tuple(u.agent_pos), adj(key))
    if p:
        walk(p); face(key[0] - u.agent_pos[0], key[1] - u.agent_pos[1]); step(3)
    # leg 2: go adjacent to door, face it, toggle (opens with key)
    p = bfs(tuple(u.agent_pos), adj(door))
    if p:
        walk(p); face(door[0] - u.agent_pos[0], door[1] - u.agent_pos[1]); step(5)
    # leg 3: navigate to goal (door now open)
    p = bfs(tuple(u.agent_pos), {goal})
    if p:
        walk(p)

    if save:
        os.makedirs("results_minigrid", exist_ok=True)
        try:
            from PIL import Image
            for i, idx in enumerate(sorted(set([0, len(frames) // 3, 2 * len(frames) // 3, len(frames) - 1]))):
                Image.fromarray(frames[idx]).save(f"results_minigrid/doorkey_seed{seed}_{i}.png")
            saved = "PNGs saved"
        except Exception as e:
            saved = f"no PIL ({e})"
    else:
        saved = "(no save)"
    env.close()
    return done, saved


if __name__ == "__main__":
    n_ok = 0
    for s in range(5):
        d, saved = solve(s, save=(s == 0))
        ok = d["term"] and d["rew"] > 0
        n_ok += ok
        print(f"seed {s}: solved={ok}  reward={d['rew']:.2f}  steps={d['steps']}  {saved if s==0 else ''}")
    print(f"==== BFS env-loop validation: {n_ok}/5 DoorKey solved ====")
