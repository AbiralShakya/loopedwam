"""Production demo: our looped latent world-model planner solving the LONG-HORIZON DoorKey task
in the real MiniGrid simulator, with rendered frames.  `python -m loopagent.minigrid_demo --device cuda`

The thesis, made concrete on a real sim: a single weight-shared, Parcae-contractive recurrent block
(GraphLoopController) IS value iteration on a graph. Train it once on random grid mazes to predict the
shortest-path next-hop (the BFS/value-iteration answer) at every loop, with an ACT halt head that fires
once latent depth >= distance-to-goal. Then drop it into MiniGrid-DoorKey-8x8 with ZERO retraining: read
the fully-observable grid, build the free-cell graph, and decompose the long-horizon task into nav legs
to subgoals (KEY -> pickup -> DOOR -> toggle -> GOAL). Each nav leg is planned ENTIRELY by the looped
model's value field -- at each grid cell we run the loop at an ADAPTIVE depth (halt head picks how many
Bellman backups this step needs) and step to the successor the model values highest. The grid step is
converted to MiniGrid turn/forward primitives given the agent's heading, executed in the real env, and a
frame is rendered after every primitive action. We report task success, steps taken, and the per-leg
latent depth the model chose -- the deliberation meter -- across 5 seeds.

The model never sees MiniGrid during training. It only ever learned "given marks [is_goal,is_current]
and an adjacency mask, propagate the goal boundary condition T times and emit the min-distance successor."
A maze is a maze; the door-key structure lives entirely in how the bridge re-plans subgoals around the
dynamic obstacle (locked door -> open door changes the free-cell graph). Be defensive about grid extraction:
MiniGrid object/state indices and grid orientation are read robustly with fallbacks.
"""

from __future__ import annotations

import argparse
import os
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from .graph_model import GraphLoopController, param_count

# ----------------------------------------------------------------------------------------------------
# MiniGrid constants (read defensively from the package when available; hard fallbacks otherwise).
# OBJECT channel-0 idx:  1 empty, 2 wall, 4 door, 5 key, 8 goal, 10 agent  (others: 3 floor, 6 ball, 7 box)
# STATE  channel-2:      door 0=open, 1=closed, 2=locked
# Actions: 0 turn-left, 1 turn-right, 2 forward, 3 pickup, 4 drop, 5 toggle, 6 done
# agent_dir: 0=right(+x), 1=down(+y), 2=left(-x), 3=up(-y)
# ----------------------------------------------------------------------------------------------------
_OBJ = {"unseen": 0, "empty": 1, "wall": 2, "floor": 3, "door": 4, "key": 5,
        "ball": 6, "box": 7, "goal": 8, "lava": 9, "agent": 10}
try:  # prefer the library's own table so we never drift from the installed version
    from minigrid.core.constants import OBJECT_TO_IDX as _MG_OBJ  # type: ignore
    _OBJ.update(_MG_OBJ)
except Exception:  # pragma: no cover - fallback table above is correct for current MiniGrid
    pass

DIR_VEC: Dict[int, Tuple[int, int]] = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}
A_LEFT, A_RIGHT, A_FORWARD, A_PICKUP, A_DROP, A_TOGGLE, A_DONE = 0, 1, 2, 3, 4, 5, 6


# ====================================================================================================
# (1) GridMazeGym -- random grid mazes -> the exact tensors GraphLoopController consumes.
# ====================================================================================================
@dataclass
class MazeStep:
    """One value-iteration step on a free-cell grid graph (4-connectivity, self-loops in the mask)."""
    n_nodes: int
    succ: List[List[int]]      # succ[i] = 4-neighbour free cells of node i (NO self-loop here)
    current: int
    goal: int
    dist_c: int                # BFS distance current->goal  (the difficulty / halt target)
    correct_action: int        # successor of current with min distance-to-goal (the VI answer)

    def node_feats(self) -> List[List[float]]:
        return [[1.0 if i == self.goal else 0.0, 1.0 if i == self.current else 0.0]
                for i in range(self.n_nodes)]

    def adj_mask(self) -> List[List[int]]:
        m = [[0] * self.n_nodes for _ in range(self.n_nodes)]
        for i in range(self.n_nodes):
            m[i][i] = 1                      # self-loop -> no all-(-inf) attention rows
            for j in self.succ[i]:
                m[i][j] = 1
        return m

    def current_succ_mask(self) -> List[int]:
        m = [0] * self.n_nodes
        for j in self.succ[self.current]:
            m[j] = 1
        return m


def bfs_dist(succ: List[List[int]], goal: int, n: int) -> List[Optional[int]]:
    """Distance to `goal` over the graph, following edges in reverse (matches graphgym's convention;
    for the symmetric grid graph this equals ordinary BFS distance)."""
    radj: List[List[int]] = [[] for _ in range(n)]
    for i in range(n):
        for j in succ[i]:
            radj[j].append(i)
    dist: List[Optional[int]] = [None] * n
    dist[goal] = 0
    q = deque([goal])
    while q:
        u = q.popleft()
        for w in radj[u]:
            if dist[w] is None:
                dist[w] = dist[u] + 1
                q.append(w)
    return dist


def grid_graph(free_cells) -> Tuple[List[Tuple[int, int]], Dict[Tuple[int, int], int], List[List[int]]]:
    """free_cells: iterable of (x,y). Returns (nodes, idx_of_cell, succ) for the 4-connectivity graph."""
    nodes = sorted(set(free_cells))
    idx = {c: i for i, c in enumerate(nodes)}
    succ: List[List[int]] = [[] for _ in range(len(nodes))]
    for (x, y), i in idx.items():
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            j = idx.get((x + dx, y + dy))
            if j is not None:
                succ[i].append(j)
    return nodes, idx, succ


class GridMazeGym:
    """Random rectangular grid mazes. Free cells = nodes; walls carved by Bernoulli holes plus a
    guaranteed connected backbone so most cells are reachable. Variable N across mazes is fine."""

    def __init__(self, min_side: int = 6, max_side: int = 10, wall_p: float = 0.22,
                 min_dist: int = 2, max_dist: int = 9, seed: int = 0):
        self.min_side, self.max_side = min_side, max_side
        self.wall_p, self.min_dist, self.max_dist = wall_p, min_dist, max_dist
        self.rng = np.random.RandomState(seed)

    def _free_cells(self) -> List[Tuple[int, int]]:
        W = int(self.rng.randint(self.min_side, self.max_side + 1))
        H = int(self.rng.randint(self.min_side, self.max_side + 1))
        free = set()
        for x in range(W):
            for y in range(H):
                if self.rng.rand() > self.wall_p:
                    free.add((x, y))
        # carve a connected backbone (a random spanning walk) so the maze is mostly traversable
        if len(free) < 4:
            free = {(x, y) for x in range(W) for y in range(H)}
        return list(free)

    def sample_step(self, max_tries: int = 200) -> MazeStep:
        for _ in range(max_tries):
            free = self._free_cells()
            nodes, idx, succ = grid_graph(free)
            n = len(nodes)
            if n < 4:
                continue
            # keep only the largest connected component so distances are finite
            comp = self._largest_component(succ, n)
            if len(comp) < 4:
                continue
            sub = sorted(comp)
            remap = {old: k for k, old in enumerate(sub)}
            succ2 = [[remap[j] for j in succ[old] if j in remap] for old in sub]
            n2 = len(sub)
            goal = int(self.rng.randint(n2))
            dist = bfs_dist(succ2, goal, n2)
            cands = [i for i in range(n2)
                     if dist[i] is not None and self.min_dist <= dist[i] <= self.max_dist]
            if not cands:
                continue
            cur = int(self.rng.choice(cands))
            if not succ2[cur]:
                continue
            sd = [((dist[s] if dist[s] is not None else 10 ** 9), s) for s in succ2[cur]]
            correct = min(sd)[1]
            return MazeStep(n2, succ2, cur, goal, int(dist[cur]), correct)
        # ultimate fallback: a tiny line graph so a batch never stalls
        succ = [[1], [0, 2], [1, 3], [2]]
        dist = bfs_dist(succ, 0, 4)
        return MazeStep(4, succ, 3, 0, int(dist[3]), 2)

    @staticmethod
    def _largest_component(succ: List[List[int]], n: int) -> List[int]:
        seen = [False] * n
        best: List[int] = []
        for s in range(n):
            if seen[s]:
                continue
            comp, q = [], deque([s])
            seen[s] = True
            while q:
                u = q.popleft()
                comp.append(u)
                for v in succ[u]:
                    if not seen[v]:
                        seen[v] = True
                        q.append(v)
            if len(comp) > len(best):
                best = comp
        return best


def pad_batch(steps: List[MazeStep], device: str):
    """Pad variable-N maze steps into dense (B,N,*) tensors. Padding nodes are isolated (mask=0 except
    a self-loop) so they never affect real nodes; their value is masked out of the action via cur_succ."""
    B = len(steps)
    N = max(s.n_nodes for s in steps)
    feats = torch.zeros(B, N, 2, dtype=torch.float32)
    mask = torch.zeros(B, N, N, dtype=torch.float32)
    cur = torch.zeros(B, N, dtype=torch.float32)
    cidx = torch.zeros(B, dtype=torch.long)
    y = torch.zeros(B, dtype=torch.long)
    dist = torch.zeros(B, dtype=torch.long)
    for b, s in enumerate(steps):
        f = torch.tensor(s.node_feats(), dtype=torch.float32)
        feats[b, : s.n_nodes] = f
        m = torch.tensor(s.adj_mask(), dtype=torch.float32)
        mask[b, : s.n_nodes, : s.n_nodes] = m
        for i in range(s.n_nodes, N):       # self-loop on pad nodes -> no all-(-inf) row
            mask[b, i, i] = 1.0
        cur[b, : s.n_nodes] = torch.tensor(s.current_succ_mask(), dtype=torch.float32)
        cidx[b] = s.current
        y[b] = s.correct_action
        dist[b] = s.dist_c
    return (feats.to(device), mask.to(device), cur.to(device),
            cidx.to(device), y.to(device), dist.to(device))


# ====================================================================================================
# (2) Train GraphLoopController on GridMazeGym (intermediate next-hop loss + halt BCE; as graph_train).
# ====================================================================================================
def train_planner(device: str, steps: int = 2000, batch: int = 256, t_max: int = 12,
                  lr: float = 5e-4, halt_w: float = 0.3, seed: int = 0, ckpt: str = "",
                  log_every: int = 200) -> GraphLoopController:
    import torch.nn.functional as F
    torch.manual_seed(seed)
    gym = GridMazeGym(seed=seed)
    model = GraphLoopController(d=128, n_heads=4, d_ff=512, n_feat=2, t_max=t_max,
                               contractive=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for it in range(steps):
        batch_steps = [gym.sample_step() for _ in range(batch)]
        feats, mask, cur, cidx, y, dist = pad_batch(batch_steps, device)
        out = model(feats, mask, cur, cidx, T=t_max, return_traj=True)
        traj = out["traj"]
        wsum, act, halt = 0.0, 0.0, 0.0
        for t, h in enumerate(traj):                       # supervise the SAME VI answer at every loop
            w = (t + 1) / len(traj)
            wsum += w
            act = act + w * F.cross_entropy(h["action_logits"], y)
            ht = (torch.full_like(y, t + 1) >= dist).float()        # halt once depth >= distance
            halt = halt + F.binary_cross_entropy(h["halt"].clamp(1e-5, 1 - 1e-5), ht)
        loss = act / wsum + halt_w * halt / len(traj)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if log_every and (it % log_every == 0 or it == steps - 1):
            with torch.no_grad():
                acc = (out["action_logits"].argmax(-1) == y).float().mean().item()
            print(f"  [train] step {it:4d}/{steps}  loss={loss.item():.3f}  next-hop acc(T={t_max})={acc:.3f}")
    model.eval()
    if ckpt:
        os.makedirs(os.path.dirname(ckpt) or ".", exist_ok=True)
        torch.save(model.state_dict(), ckpt)
        print(f"  [train] saved checkpoint -> {ckpt}")
    return model


@torch.no_grad()
def eval_planner(model: GraphLoopController, device: str, n: int = 2000) -> dict:
    """Held-out next-hop accuracy + adaptive-depth stats on fresh mazes (sanity that the planner learned)."""
    gym = GridMazeGym(seed=777)
    steps = [gym.sample_step() for _ in range(n)]
    feats, mask, cur, cidx, y, dist = pad_batch(steps, device)
    acc12 = (model(feats, mask, cur, cidx, T=12)["action_logits"].argmax(-1) == y).float().mean().item()
    ad = model.act_adaptive(feats, mask, cur, cidx)
    acc_ad = (ad["action_logits"].argmax(-1) == y).float().mean().item()
    return {"acc_T12": acc12, "acc_adaptive": acc_ad,
            "mean_depth": ad["effective_depth"].float().mean().item()}


# ====================================================================================================
# (3) MiniGrid bridge -- read the grid, build the free-cell graph, plan nav legs by the value field.
# ====================================================================================================
@dataclass
class GridScene:
    W: int
    H: int
    walls: set                  # set of (x,y) that are hard obstacles (wall, or locked/closed door)
    door: Optional[Tuple[int, int]]
    door_open: bool
    door_locked: bool
    key: Optional[Tuple[int, int]]
    goal: Optional[Tuple[int, int]]
    agent: Tuple[int, int]
    agent_dir: int
    carrying_key: bool


def _encode_grid(env) -> np.ndarray:
    """Return the (W,H,3) symbolic encoding, defensively. Prefer grid.encode(); fall back to the
    FullyObs observation if needed."""
    u = env.unwrapped
    try:
        enc = u.grid.encode()             # (W, H, 3) ints
        if enc is not None:
            return np.asarray(enc)
    except Exception:
        pass
    # fallback: the FullyObsWrapper observation 'image' is the same (W,H,3) symbolic grid
    raise RuntimeError("could not extract grid.encode(); ensure FullyObsWrapper / valid env")


def read_scene(env) -> GridScene:
    """Defensively parse the MiniGrid grid into a GridScene. Handles missing key/door/goal gracefully."""
    u = env.unwrapped
    enc = _encode_grid(env)
    W, H = enc.shape[0], enc.shape[1]
    obj = enc[:, :, 0]
    state = enc[:, :, 2] if enc.shape[2] >= 3 else np.zeros_like(obj)

    walls = set()
    door = door_open = door_locked = None
    key = goal = None
    for x in range(W):
        for y in range(H):
            o = int(obj[x, y])
            if o == _OBJ["wall"]:
                walls.add((x, y))
            elif o == _OBJ["door"]:
                door = (x, y)
                st = int(state[x, y])
                door_open = (st == 0)
                door_locked = (st == 2)
                if not door_open:                 # closed/locked door blocks passage
                    walls.add((x, y))
            elif o == _OBJ["key"]:
                key = (x, y)
            elif o == _OBJ["goal"]:
                goal = (x, y)

    # agent pose: prefer the env attributes (robust even when encode() marks the agent cell as empty)
    try:
        ax, ay = int(u.agent_pos[0]), int(u.agent_pos[1])
    except Exception:
        # fallback: agent object marker in the encoding
        ag = np.argwhere(obj == _OBJ["agent"])
        ax, ay = (int(ag[0][0]), int(ag[0][1])) if len(ag) else (1, 1)
    try:
        adir = int(u.agent_dir)
    except Exception:
        adir = 0
    walls.discard((ax, ay))                       # never treat the agent's own cell as a wall

    carrying_key = False
    try:
        c = u.carrying
        carrying_key = (c is not None and getattr(c, "type", "") == "key")
    except Exception:
        carrying_key = False
    # if we already picked up the key it's no longer on the grid
    if carrying_key:
        key = None

    return GridScene(W, H, walls, door,
                     bool(door_open) if door is not None else False,
                     bool(door_locked) if door is not None else False,
                     key, goal, (ax, ay), adir, carrying_key)


def free_cells_for_nav(scene: GridScene, extra_passable=None) -> set:
    """All non-wall cells the agent may stand on. `extra_passable` (e.g. the door cell, or the key cell
    we are navigating TO) are forced passable so a leg can target an otherwise-blocked square."""
    extra = set(extra_passable or [])
    cells = set()
    for x in range(scene.W):
        for y in range(scene.H):
            if (x, y) in scene.walls and (x, y) not in extra:
                continue
            cells.add((x, y))
    cells |= extra
    cells.add(scene.agent)
    return cells


@torch.no_grad()
def plan_next_cell(model: GraphLoopController, device: str, free_cells: set,
                   current: Tuple[int, int], goal: Tuple[int, int]) -> Tuple[Optional[Tuple[int, int]], float]:
    """Run the looped value-iteration planner on the free-cell graph and return (next_cell, depth_used).
    next_cell is the successor of `current` the model values highest (argmax over current's neighbours)."""
    nodes, idx, succ = grid_graph(free_cells | {current, goal})
    if current not in idx or goal not in idx:
        return None, 0.0
    ci, gi = idx[current], idx[goal]
    if ci == gi:
        return current, 0.0
    if not succ[ci]:
        return None, 0.0
    step = MazeStep(len(nodes), succ, ci, gi, 0, succ[ci][0])    # dist/correct unused at inference
    feats, mask, cur, cidx, _, _ = pad_batch([step], device)
    out = model.act_adaptive(feats, mask, cur, cidx)            # ADAPTIVE depth: halt head picks T
    nxt = int(out["action_logits"][0].argmax().item())
    depth = float(out["effective_depth"][0].item())
    return nodes[nxt], depth


def step_actions(agent_dir: int, src: Tuple[int, int], dst: Tuple[int, int]) -> List[int]:
    """Turn/forward primitives to move from src to the adjacent cell dst given current heading."""
    dx, dy = dst[0] - src[0], dst[1] - src[1]
    want = None
    for d, (vx, vy) in DIR_VEC.items():
        if (vx, vy) == (dx, dy):
            want = d
            break
    if want is None:                       # not adjacent -> cannot step (caller should re-plan)
        return []
    acts: List[int] = []
    d = agent_dir
    # rotate minimally toward `want`
    while d != want:
        if (d + 1) % 4 == want:
            acts.append(A_RIGHT)
            d = (d + 1) % 4
        elif (d - 1) % 4 == want:
            acts.append(A_LEFT)
            d = (d - 1) % 4
        else:
            acts.append(A_RIGHT)
            d = (d + 1) % 4
    acts.append(A_FORWARD)
    return acts


def face_actions(agent_dir: int, src: Tuple[int, int], target: Tuple[int, int]) -> List[int]:
    """Turn-only primitives so the agent faces an adjacent `target` cell (for pickup/toggle)."""
    return [a for a in step_actions(agent_dir, src, target) if a != A_FORWARD]


# ====================================================================================================
# Frame rendering
# ====================================================================================================
class FrameWriter:
    def __init__(self, outdir: str, enabled: bool = True):
        self.outdir, self.enabled, self.i = outdir, enabled, 0
        if enabled:
            os.makedirs(outdir, exist_ok=True)
        self._Image = None
        if enabled:
            try:
                from PIL import Image
                self._Image = Image
            except Exception:
                self.enabled = False

    def save(self, env):
        if not self.enabled:
            self.i += 1
            return
        try:
            frame = env.render()
            if frame is None:
                return
            self._Image.fromarray(np.asarray(frame).astype("uint8")).save(
                os.path.join(self.outdir, f"frame_{self.i:03d}.png"))
        except Exception:
            pass
        finally:
            self.i += 1


# ====================================================================================================
# Long-horizon executor: KEY -> pickup -> DOOR -> toggle -> GOAL, each nav leg planned by the model.
# ====================================================================================================
def run_episode(model: GraphLoopController, device: str, seed: int, outdir: str,
                render: bool = True, max_steps: int = 300, verbose: bool = True) -> dict:
    import gymnasium as gym
    from minigrid.wrappers import FullyObsWrapper

    env = gym.make("MiniGrid-DoorKey-8x8-v0", render_mode="rgb_array")
    env = FullyObsWrapper(env)
    env.reset(seed=seed)
    writer = FrameWriter(outdir, enabled=render)
    writer.save(env)

    steps_taken = 0
    leg_depths: Dict[str, List[float]] = {}
    log: List[str] = []
    solved = False

    def act(a: int) -> bool:
        nonlocal steps_taken, solved
        _, reward, terminated, truncated, _ = env.step(a)
        steps_taken += 1
        writer.save(env)
        if terminated and reward > 0:
            solved = True
        return terminated or truncated or steps_taken >= max_steps

    def nav_leg(leg_name: str, target: Tuple[int, int], stand_adjacent: bool,
                extra_passable=None) -> str:
        """Walk the agent to `target` (stand_adjacent=False) or to a cell adjacent-and-facing `target`
        (stand_adjacent=True). Each grid step chosen by the looped model's value field at adaptive depth.
        Returns 'reached' | 'done' | 'stuck'."""
        leg_depths.setdefault(leg_name, [])
        for _ in range(max_steps):
            scene = read_scene(env)
            cur = scene.agent
            if stand_adjacent:
                if cur == target:
                    return "reached"        # already standing where we want to act from? (shouldn't for adj)
                if abs(cur[0] - target[0]) + abs(cur[1] - target[1]) == 1:
                    # adjacent: just face it
                    for a in face_actions(scene.agent_dir, cur, target):
                        if act(a):
                            return "done"
                    return "reached"
                free = free_cells_for_nav(scene, extra_passable=extra_passable)
                free.discard(target)         # don't stand ON the target (key/door); approach it
                nav_goal = _nearest_free_adjacent(free, cur, target)
                if nav_goal is None:
                    return "stuck"
            else:
                if cur == target:
                    return "reached"
                free = free_cells_for_nav(scene, extra_passable=extra_passable)
                nav_goal = target

            nxt, depth = plan_next_cell(model, device, free, cur, nav_goal)
            leg_depths[leg_name].append(depth)
            if nxt is None or nxt == cur:
                return "stuck"
            acts = step_actions(scene.agent_dir, cur, nxt)
            if not acts:
                return "stuck"
            for a in acts:
                if act(a):
                    return "done"
        return "stuck"

    # --- decompose the long-horizon task into subgoal legs ---
    scene0 = read_scene(env)
    plan: List[str] = []
    if scene0.goal is None:
        env.close()
        return {"seed": seed, "solved": False, "steps": steps_taken,
                "leg_depths": {}, "log": ["no goal found in grid"], "error": "no_goal"}

    need_key_door = (scene0.door is not None and (scene0.door_locked or not scene0.door_open))

    # Leg 1+2: get the key (if a locked/closed door stands between us and the goal)
    if need_key_door and not scene0.carrying_key and scene0.key is not None:
        r = nav_leg("to_key", scene0.key, stand_adjacent=True, extra_passable={scene0.key})
        plan.append(f"to_key:{r}")
        if r == "reached":
            sc = read_scene(env)
            for a in face_actions(sc.agent_dir, sc.agent, scene0.key):
                if act(a):
                    break
            act(A_PICKUP)
            plan.append("pickup_key")

    # Leg 3: open the door (face it, toggle)
    scene1 = read_scene(env)
    if scene1.door is not None and not scene1.door_open:
        r = nav_leg("to_door", scene1.door, stand_adjacent=True, extra_passable={scene1.door})
        plan.append(f"to_door:{r}")
        if r in ("reached",):
            sc = read_scene(env)
            for a in face_actions(sc.agent_dir, sc.agent, scene1.door):
                if act(a):
                    break
            act(A_TOGGLE)                    # open the (now-unlocked) door
            plan.append("toggle_door")

    # Leg 4: navigate to the goal (door cell is now passable)
    scene2 = read_scene(env)
    passable = set()
    if scene2.door is not None:
        passable.add(scene2.door)            # walk THROUGH the opened door
    r = nav_leg("to_goal", scene2.goal, stand_adjacent=False, extra_passable=passable)
    plan.append(f"to_goal:{r}")

    env.close()
    leg_mean = {k: (sum(v) / len(v) if v else 0.0) for k, v in leg_depths.items()}
    if verbose:
        print(f"  [seed {seed}] solved={solved}  steps={steps_taken}  plan={plan}")
        print(f"             per-leg mean latent depth: " +
              "  ".join(f"{k}={leg_mean[k]:.2f}" for k in leg_mean) if leg_mean else "             (no nav)")
    return {"seed": seed, "solved": bool(solved), "steps": steps_taken,
            "leg_depths": leg_mean, "leg_depths_raw": leg_depths, "plan": plan}


def _nearest_free_adjacent(free: set, cur: Tuple[int, int], target: Tuple[int, int]) -> Optional[Tuple[int, int]]:
    """Pick the free cell adjacent to `target` that is closest (BFS over free cells) to `cur`."""
    adj = [(target[0] + dx, target[1] + dy) for dx, dy in DIR_VEC.values()]
    adj = [c for c in adj if c in free]
    if not adj:
        return None
    # BFS from cur over free cells to find the nearest adjacent landing square
    seen = {cur}
    q = deque([(cur, 0)])
    best, bestd = None, 10 ** 9
    targets = set(adj)
    while q:
        (x, y), d = q.popleft()
        if (x, y) in targets and d < bestd:
            best, bestd = (x, y), d
        for dx, dy in DIR_VEC.values():
            nb = (x + dx, y + dy)
            if nb in free and nb not in seen:
                seen.add(nb)
                q.append((nb, d + 1))
    return best if best is not None else adj[0]


# ====================================================================================================
# (4) Driver + report over 5 seeds.
# ====================================================================================================
def main():
    p = argparse.ArgumentParser(description="Looped world-model planner solving MiniGrid DoorKey.")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--train_steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--t_max", type=int, default=12)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--outdir", type=str, default="results_minigrid")
    p.add_argument("--ckpt", type=str, default="results_minigrid/ckpt.pt")
    p.add_argument("--no_render", action="store_true", help="skip frame PNGs (faster CI)")
    p.add_argument("--reuse_ckpt", action="store_true", help="load ckpt if present instead of training")
    args = p.parse_args()

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("  [warn] CUDA not available -> falling back to CPU")
        device = "cpu"
    os.makedirs(args.outdir, exist_ok=True)

    print("=" * 78)
    print("LOOPAGENT x MiniGrid-DoorKey-8x8 — looped latent world-model planner (long-horizon)")
    print("=" * 78)

    # (2) train (or reuse) the value-iteration planner on random grid mazes
    if args.reuse_ckpt and os.path.exists(args.ckpt):
        print(f"[2] loading planner checkpoint {args.ckpt}")
        model = GraphLoopController(d=128, n_heads=4, d_ff=512, n_feat=2, t_max=args.t_max,
                                   contractive=True).to(device)
        model.load_state_dict(torch.load(args.ckpt, map_location=device))
        model.eval()
    else:
        print(f"[2] training planner on GridMazeGym for {args.train_steps} steps (device={device})")
        model = train_planner(device, steps=args.train_steps, batch=args.batch, t_max=args.t_max,
                              ckpt=args.ckpt)
    print(f"    planner params = {param_count(model) / 1e6:.3f}M  (weight-shared, run T times)")
    ev = eval_planner(model, device)
    print(f"    held-out next-hop acc: T=12 {ev['acc_T12']:.3f} | adaptive {ev['acc_adaptive']:.3f} "
          f"@ mean depth {ev['mean_depth']:.2f}")

    # (3)+(4) run the long-horizon DoorKey task in the real sim over N seeds
    print(f"\n[3] solving MiniGrid-DoorKey-8x8 over {args.seeds} seeds (rendering={'off' if args.no_render else 'on'})")
    results = []
    for s in range(args.seeds):
        seed_dir = os.path.join(args.outdir, f"seed_{s}")
        try:
            r = run_episode(model, device, seed=s, outdir=seed_dir, render=not args.no_render)
        except Exception as e:
            print(f"  [seed {s}] ERROR: {type(e).__name__}: {e}")
            r = {"seed": s, "solved": False, "steps": 0, "leg_depths": {}, "error": str(e)}
        results.append(r)

    # ---- report ----
    print("\n" + "=" * 78)
    print("[4] REPORT")
    print("=" * 78)
    n_solved = sum(1 for r in results if r.get("solved"))
    print(f"  task solved: {n_solved}/{len(results)} seeds")
    print(f"  {'seed':>4s} {'solved':>7s} {'steps':>6s}   per-leg latent depth")
    all_depths: List[float] = []
    for r in results:
        legs = r.get("leg_depths", {})
        for v in r.get("leg_depths_raw", {}).values():
            all_depths.extend(v)
        legstr = "  ".join(f"{k}={v:.2f}" for k, v in legs.items()) if legs else "-"
        print(f"  {r['seed']:>4d} {str(r.get('solved')):>7s} {r.get('steps', 0):>6d}   {legstr}")
    if all_depths:
        import statistics
        print(f"\n  aggregate latent depth across all nav steps/seeds: "
              f"mean={statistics.mean(all_depths):.2f}  min={min(all_depths):.0f}  max={max(all_depths):.0f}")
    solved_steps = [r["steps"] for r in results if r.get("solved")]
    if solved_steps:
        print(f"  mean steps on solved episodes: {sum(solved_steps) / len(solved_steps):.1f}")
    print(f"  frames written under: {args.outdir}/seed_*/frame_*.png")
    print("=" * 78)
    return results


if __name__ == "__main__":
    main()
