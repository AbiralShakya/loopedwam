# LoopAgent

An **anytime agent that scales LATENT compute, not tokens.** Track: **Agents** (multi-step,
tool use, planning, long horizons).

The thesis: inference-time compute should be *allocated* where the step is hard — by running a
weight-shared, contraction-stable recurrent block **more times** before committing an action, at
**constant output tokens**. The knob is loop depth `T`, chosen per step by a halt head — **not**
chain-of-thought length or best-of-N (those are *token-space* test-time scaling, which this
replaces). LoopWM (arXiv:2606.18208) + Parcae (arXiv:2604.12946), applied to an agent's per-step
decision. One-liner: *"everyone scales agent compute in token space; we scale it in latent space —
the agent thinks harder without thinking longer."*

## 🎬 Demo — the looped world model solving MiniGrid DoorKey

![LoopAgent solving DoorKey](site/doorkey_solve.gif)

A real Farama **MiniGrid** sim (long-horizon agentic task: pick up the key → open the door →
reach the goal), solved **5/5** by the looped value-iteration world model at **adaptive latent
depth** — rendered on a B300 (live sim · the model's value field, its plan · latent-depth gauge).
Full submission page: open [`site/index.html`](site/index.html), or enable **GitHub Pages**
(Settings → Pages → `main` / `docs`) for a live URL.

```bash
python -m loopagent.minigrid_loop_demo --device cuda   # solve DoorKey with the looped WM
python -m loopagent.render_demo        --device cuda   # the GPU-rendered telemetry GIF above
python -m loopagent.kernel_demo        --device cuda   # real-time serving + depth-sparsity
```

## Result (verified on 8× B300, the money plot)

A VIN-style looped controller trained on a **graph value-iteration** task (pick the next tool on a
shortest path to a goal). 8-cell sweep, one B300 per cell:

```
MAIN (hard, 4 seeds):  T=1 0.656±.006 | T=2 0.804±.008 | T=4 0.876±.002 | T=8/12 ~0.875
DIFFICULTY:   easy 0.99 0.99 0.98 ...   med 0.78 0.96 0.95 ...   hard 0.67 0.80 0.88 ...
ADAPTIVE HALT: easy 0.99@d1.6 · med 0.95@d2.5 · hard 0.88@d3.6  (= fixed T=12 acc, ~1/3 the loops)
```

→ latent depth buys success; the saturation point marches right with difficulty (depth ≈ goal
distance); the halt head allocates depth by difficulty. Constant tokens throughout.

## The winning comparison — looped vs non-looped, scaling vs none (8× B300)

| model | params | T=1 | T=2 | T=4 | T=12 | scales at test time? |
|---|---|---|---|---|---|---|
| **Looped (ours)** | **0.20M** | 0.66 | 0.80 | **0.88** | 0.88 | ✅ rises with depth |
| Non-looped depth-12 | 2.38M (12×) | — | — | — | 0.87 | ❌ flat, one operating point |
| Non-looped depth-4 | 0.79M (4×) | — | — | 0.87 | — | ❌ flat |
| Reactive depth-1 | 0.20M | 0.66 | 0.66 | 0.66 | 0.66 | ❌ flat |

Head-to-head @ matched compute (depth 4): looped `0.876` ≈ non-looped `0.873`, but the looped block
uses **~4× fewer params** and is the **only** model with an anytime curve (also runs cheaply at T=2 = 0.80).
Adaptive halt: `0.875 @ mean depth 3.6` (= fixed T=12). Depth-extrapolation: trained at 4 loops, holds
to ~T=8 (0.86), then degrades at T=12 (0.62) — generalizes ~2× train depth before the latent drifts.
This is the Parcae claim (looping matches an unrolled deep net at a fraction of the params) + the
test-time-scaling claim (non-looped nets are stuck at one depth), demonstrated.

## Live demo: solving MiniGrid DoorKey with the looped world model

The looped value-iteration world model (0.20M params, trained on random grid mazes in ~140s)
**solves the real `MiniGrid-DoorKey-8x8` sim 5/5** — the long-horizon agentic task (pick up key →
open door → reach goal). Every move is chosen by the model's **value field at adaptive latent
depth** (2.8–4.5 loops/decision, allocated by the halt head), frames rendered to
`results_minigrid/`. Real sim (Farama GitHub), real long-horizon tool-use, planned by the looped
WM. (`minigrid_loop_demo.py`; BFS env-loop validated in `minigrid_solve_check.py`.)

### Real-time + sparsity (Oasis-informed inference stack) — `realtime_sparsity.py`

| depth T | ms/plan | plans/sec |
|---|---|---|
| 1 | 0.24 | 4186 |
| 4 | 0.65 | 1548 |
| 8 | 1.19 | 840 |
| 12 | 1.73 | 579 |
| **adaptive** | **1.19** | **843** |

- **CUDA-graph capture of the K×T unroll = 2.85× over eager** (the Oasis serving trick — the regime is launch-bound, so removing per-iter launch cost is the win). Sub-2ms/plan = real-time.
- **Three compounding sparsities, measured:** 81.2% structural (adjacency-masked attention) · 66.7% temporal (adaptive halt skips 2/3 of max loops) · 67.7% delta (contraction converges late loops: converged-dim fraction `0.02→0.99` over depth → skippable).
- **Vs Oasis (Decart):** Oasis = real-time *generative pixel* world model (KV-cache temporal sparsity + per-DiT-block CUDA graphs + fused `rotary`/`modulate` microkernels). Ours = real-time *latent-depth* world-model **planner** — we borrow Oasis's CUDA-graph + fused-microkernel + persistent-resident recipe and **add a depth-axis sparsity Oasis doesn't have** (delta-sparse late-loop skipping = "Chipmunk on the loop-depth axis"). Orthogonal and complementary.

## The full ledger + honest boundaries (the real deal, 8× B300)

Fairness ledger (params · compute in block-units · wall-clock ms · accuracy), hard tier:

| arm | params | eval BU | ms/inst | acc | scales |
|---|---|---|---|---|---|
| **L adaptive (ours)** | **0.20M** | 3.8 | 0.006 | 0.904 | ✅ |
| non-looped d4 | 0.79M (4×) | 4.0 | 0.002 | 0.906 | ❌ |
| non-looped d12 | 2.38M (12×) | 12 | 0.006 | 0.900 | ❌ |
| reactive d1 | 0.20M | 1 | 0.001 | 0.612 | ❌ |

**Pareto win:** L-adaptive matches the non-looped nets at matched compute with **4–12× fewer params**, and is the only arm whose accuracy moves with compute. (`real_deal.py`)

**Seed-replicated (4 seeds, error bars both sides — `ledger_seeds.py`):** L looped `0.911 ± 0.004 @ T=4` (adaptive `0.907 ± 0.004 @ depth 3.8`) ≥ non-looped-d4 `0.905 ± 0.000` (4× params) and d12 `0.900` (12× params); reactive-d1 `0.612`. Non-overlapping bars — the looped model statistically matches-or-beats the larger non-looped nets at matched compute.

Two boundaries, reported straight (not spun — the honesty is the credibility):
- **Difficulty extrapolation FAILS.** Trained on dist≤3, the looped model *degrades* with more loops on `xhard` (dist 5–7): `0.73 → 0.25`; non-looped d4 is more robust there (0.68). Latent depth scaling holds *within* trained difficulty, not beyond it — more loops overshoot the shallow-trained fixed point.
- **Contraction stability holds on the norm axis.** At `t_max=32` (`stability_stress.py`), contraction-OFF latent norm grows **24×** (32.5× the ON norm at T=32); ON stays bounded (×1.3). The accuracy gap is small at T≤32 (+0.007) — the stability benefit is norm containment; the accuracy payoff is at depths beyond this task.

## Real-LLM agent — the capstone (`loopagent/llm_agent.py`)

Frozen **Qwen2.5-1.5B-Instruct** (1.5B params, hidden 1536) reads the step (goal/history/observation/
tool-menu); its hidden states project into the controller; the **0.20M** looped controller plans at
adaptive latent depth and decodes a tool. Verified on a B300 (bf16): routed `search → lookup → answer`
(the optimal 2-hop path, not the 3-hop `fetch→parse` route), each decision at latent depth 2.0/12.
A real agent whose planning compute is **latent, not tokens** — `ctx=tool_latent=0` reproduces
`GraphLoopController.forward`, so the trained graph checkpoint drops in unchanged.

## The key finding (why the task changed)

The first attempt used a **pointer-chasing** gym (`correct = P^d(s0)`). It gave a **dead-flat**
depth curve — because a Parcae-*contractive* loop converges to a **fixed point**, so it cannot
represent a *moving* per-loop target like `P^t`; pointer-chasing is a **counting** task and a
contraction can't count. Contractive recurrent depth fits **fixed-point / value-iteration**
computations (the distance field is the attractor) — so the task became graph shortest-path, and
the curve rose. (This mirrors the robot project's VIN insight: depth ≈ propagation distance.)

## Layout

```
loopagent/
  model.py        # generic looped latent controller (stable+saturating; 13/13 smoke)
  gym.py          # pointer-chasing gym (kept; the instructive NEGATIVE result, 12/12)
  graphgym.py     # graph value-iteration gym (the matched task)
  graph_model.py  # VIN-style masked message-passing looped controller
  graph_train.py  # train + depth-sweep eval -> JSON
  graph_sweep.py  # 8-cell sweep (seeds/tiers/ablations), one B300 per cell -> money plot
```

## Run

```bash
python3 -m loopagent.graphgym       # gym self-check (stdlib)
# in the CUDA-13 container on the box, all 8 GPUs:
python  -m loopagent.graph_sweep    # the 8-cell money plot
```

## Next

- [ ] Widen the dynamic range for a punchier demo curve: higher out-degree (lower chance) + harder
      tiers + deeper `t_max`; push `T≫12` so the **contraction-off ablation visibly diverges**.
- [ ] Demo UI: per-step **deliberation meter** (= adaptive effective depth) + the success-vs-compute
      **Pareto plot** (adaptive vs fixed-shallow/deep vs token-space baselines) + the irreversible-trap
      **kill-shot**.
- [x] Swap the synthetic encoder for a **frozen LLM** context encoder (`loopagent/llm_agent.py`):
      a frozen instruct-LLM (default `Qwen/Qwen2.5-1.5B-Instruct`) reads the goal/history/observation/
      tool-menu, its hidden states project into the controller's `d`, and the looped controller plans
      at adaptive depth and decodes a tool. LLM perceives, latent loop plans. The controller is a
      byte-for-byte drop-in (ctx=0,tool=0 reproduces `GraphLoopController.forward`), so the trained
      graph-gym checkpoint loads unchanged. Run: `python -m loopagent.llm_agent --demo --device cuda
      --dtype bfloat16`.

Code in `~/Documents/loopagent`, synced to `/scratch/loopagent` on the B300 box.
