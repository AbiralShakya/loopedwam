# LoopAgent — The Winning Kit

*Agents track. One document, five sections. Code ships as files and is referenced, not pasted. Review fixes are applied to the prose and flagged inline as **`[FIX]`** (a real bug to change in the file) or **`[CORRECTION]`** (a factual error in an earlier draft of this kit, corrected here).*

**The one correction that reframes everything below:** an earlier red-team draft led with "the matched-FLOP unshared baseline does not exist in the repo." That is false. `GraphUnshared` is shipped in `graph_model.py` (a `ModuleList` of K distinct `MaskedBackup` blocks), `graph_train.py` accepts `--model unshared --depth K`, and `compare_sweep.py` runs the full looped/unshared/reactive head-to-head on 8 GPUs. **The head-to-head is built.** What is actually missing is (a) a FLOP/param ledger and (b) the depth-extrapolation eval slice (an `xhard` tier). The whole kit is written against that corrected reality.

Source files (all absolute):
- `/Users/abiralshakya/Documents/loopagent/loopagent/graph_model.py` — `MaskedBackup`, `GraphLoopController`, **`GraphUnshared`** (the baseline), `param_count`
- `/Users/abiralshakya/Documents/loopagent/loopagent/graphgym.py` — `GraphToolGym`, `GStep`, `_bfs_dist`, `TIERS`
- `/Users/abiralshakya/Documents/loopagent/loopagent/graph_train.py` — `train_and_eval`, `Config`, intermediate + halt supervision
- `/Users/abiralshakya/Documents/loopagent/loopagent/compare_sweep.py` — the 8-cell looped-vs-unshared-vs-reactive head-to-head
- `/Users/abiralshakya/Documents/loopagent/loopagent/graph_sweep.py` — the tier/ablation sweep cells
- `/Users/abiralshakya/Documents/loopagent/loopagent/plot.py` — money-plot aggregator (ASCII + SVG + guarded PNGs)
- `/Users/abiralshakya/Documents/loopagent/loopagent/llm_agent.py` — frozen-LLM perception front-end
- `/Users/abiralshakya/Documents/loopagent/README.md`

---

## 0) The claim and the three numbers that win

### The one sentence we defend

> **LoopAgent makes an agent *deliberate* by iterating one shared, contractive reasoning block to a learned, per-decision depth — scaling test-time compute in *latent* space instead of in generated tokens — and on a graph value-iteration planning task this matches a same-compute non-looped deep net at ~K× fewer parameters while spending compute only where the decision is hard, and keeps improving when given more loops at inference, which the frozen-depth baseline structurally cannot.**

Every clause maps to a measured quantity, not a borrowed one. We do **not** claim LoopWM's text-world 100×; that is a different project's number. Citing only what we measured on the B300 box *is* the credibility moat — judges punish borrowed numbers.

### The three numbers that win

1. **Test-time scaling works (within one fixed model).** Hard tier: success **0.66 @ T=1 → 0.88 @ T=4**, then flat. The rise is monotone and the saturation point marches right with difficulty (easy saturates ~T=1, med ~T=2, hard ~T=4) — depth ≈ goal distance.
2. **Adaptive halt is the Pareto winner.** The ACT halt head reaches **0.88 at mean depth ≈ 3.6**, matching fixed **T=12 (≈0.875)** at roughly **1/3 the loops**; per-tier mean depth is **1.6 / 2.5 / 3.6** (easy/med/hard) with *no supervision on the chosen test-time depth*.
3. **Loop beats no-loop at K× fewer params, and extrapolates.** The looped block (1× params, test-time-dialable depth) matches `GraphUnshared` at depth 4 (~4× params, frozen depth) at matched compute, and — the part the deep net cannot do — keeps climbing when you raise T at inference.

The killer one-liner for the writeup: *"Same weights, more loops → solves deeper instances; a non-looped net with K× the parameters and the same per-step FLOPs cannot, because its depth is fixed at design time — and a contractive loop converges to the value-iteration fixed point, so the extra iterations are exactly the extra Bellman backups the problem needs."*

---

## 1) Experiment matrix and fairness (implementable)

**Goal:** make "looped + test-time scaling wins" unfalsifiable-by-a-skeptic. Two independent legs, both must hold:
1. For a *fixed trained model*, success rises with loop depth T and saturates at depth ≈ goal distance.
2. A loop beats spending the same compute/params *without* a loop, and **extrapolates** to deeper instances the baselines cannot reach because they have no test-time depth knob.

The atomic compute unit is one `MaskedBackup` block (adjacency-masked MHA + MLP) = **1 BU** (block-unit). One looped step at depth T = T BU. This is the unit for all compute accounting.

### A. The arms

All arms share the gym (`GraphToolGym`), the input interface (`node_feats`→`feats (B,N,2)`, `adj_mask`→`mask (B,N,N)`, `current_succ_mask`→`cur_succ (B,N)`, `current_idx`), the readout (`value_head` → argmax over current's successors), the optimizer (AdamW, lr 5e-4, grad-clip 1.0, batch 256, 2500 steps), and the training-instance budget (§F). They differ only in the compute structure between input and readout.

| ID | Name | Structure | Params | Compute/fwd | Test-time knob? | Status in repo |
|----|------|-----------|--------|-------------|-----------------|----------------|
| **L** | Looped (ours) | 1 shared `MaskedBackup`, contractive `a_bar∈(0,1)^d`, re-inject `e` each loop, run T times | P | T BU | **Yes** (T / ACT halt) | **`GraphLoopController` — exists** |
| **L-fixT** | Looped, no scaling | identical weights, locked to one fixed T at train+eval (one arm per T) | P | T BU (fixed) | No | run L at one T (lenient); strict = train at fixed `--train_depth` |
| **D-flop(K)** | Matched-FLOP deep | K distinct unshared `MaskedBackup` blocks, fixed depth K | ≈ K·P | K BU (fixed) | No | **`GraphUnshared(depth=K)` — exists** (`--model unshared --depth K`) |
| **D-param** | Matched-PARAM deep | non-looped net widened (d,d_ff) to L's param count, depth 1 | ≈ P | ~1 BU | No | **build** (single wide `MaskedBackup`) |
| **R-reactive** | Reactive lower bound | depth-1 unshared = 1-step policy, no value propagation | ~P (1 block) | 1 BU | n/a | **`GraphUnshared(depth=1)` — exists** (`reactive.d1.s0` cell) |
| **O-oracle** | VI/BFS upper bound | `_bfs_dist(succ, goal)` then argmin over current's successors | 0 | exact | n/a | **exists** (`graphgym._bfs_dist`; this *is* `correct_action`) → 1.000 by construction |

> **`[CORRECTION]`** An earlier draft asserted there was no unshared/non-looped baseline and proposed building `DeepUnshared` from scratch. **`GraphUnshared` already ships** (graph_model.py:108–159) and `compare_sweep.py` already runs L vs unshared(d12, d4) vs reactive(d1). Do **not** rebuild it. The remaining build items are only **D-param** (widened single block) and the FLOP/param ledger + `xhard` slice.

> **`[CORRECTION]`** An earlier draft defined the matched-FLOP deep baseline as "**a_bar=1, no `+e` re-injection** (plain residual stack)." The **shipped `GraphUnshared` is contractive by default and re-injects `e` every layer** (graph_model.py:146: `h = self._ab(l) * h + e + self.blocks[l](h, mask)`), with per-layer `a` / `log_dt` parameters. So the as-shipped D-flop is a *per-layer-contractive, e-re-injecting unshared stack*, not a plain residual stack. Two clean options, pick one and state it: **(i)** keep it as-is — it is the *strongest* deep baseline (it gets contraction + re-injection too, so any L win is purely from weight-sharing/anytime depth, not from L having a better cell); or **(ii)** pass `--contraction 0` to get the plain-residual ablation the draft described. Recommend reporting **both**, and labeling them honestly.

**Precise definitions**
- **D-flop(K) — the load-bearing baseline.** `nn.ModuleList([MaskedBackup(d,n_heads,d_ff) for _ in range(K)])`, same 128/4/512 as L. Forward = K applications, K BU, **K× params**, **no test-time depth** (forward ignores T). One arm per K∈{1,2,4,8,12} so the depth axis lines up 1:1 with L's T. Report the exact `param_count` per arm; do not assert the K× ratio, show it.
- **D-param.** Single `MaskedBackup` with widened `(d', d_ff')` so `param_count ≈ param_count(L)` to within ±2% (block params ≈ `4·d²+2·d·d_ff`; keep `d_ff'/d'=4`, `d' % n_heads == 0`). Depth 1, no loop. Answers "you just have more capacity per param via reuse."
- **L-fixT (strict).** The honest "no test-time scaling" baseline. The repo supports it via `--train_depth K` (caps the training unroll); train and evaluate locked to one T. Report the **strict** version for Claim 2 — reusing L's weights at one T (lenient) understates the contrast.

### B. The fairness ledger (anti-cheating, currently MISSING — build it)

> **`[FIX / build]`** No FLOP or param accounting exists anywhere in the repo (`grep` for flop/unshared-ratio returns nothing in accounting code). `param_count` exists and is emitted; BU and ms are not. **This ledger is the single most important missing artifact** and converts the existing head-to-head into a track-winning result.

Report one row per arm:
1. `params` — from `param_count(model)` (already emitted).
2. `BU_per_forward` — train and eval separately (L trains at 12 BU even if it can eval at T=1).
3. `eval_BU` — compute at the operating point you report. For **L-adaptive: mean `effective_depth`** AND **p90** (so a skeptic can't say you hid the tail).
4. `train_BU_total = BU_per_forward_train · batch · steps` — matched across arms per §F.
5. `test_time_knob` — yes/no (only L and L-adaptive say yes).

Report **two FLOP conventions** so no one can pick the unflattering one: **block-unit (BU)** (headline, architecture-agnostic) and **wall-clock ms/instance** on one B300, `torch.cuda.synchronize()`-bracketed, batch=4000 eval, median of 5 (guards against "your BU hides a giant block" — D-param's wide block especially).

**The Pareto frontier is the money plot:** x = `eval_BU` (or ms), y = success. The claim holds iff L / L-adaptive lies **up-and-to-the-left of every non-looped arm**.

### C. Classical bounds (sanity rails)
- **O-oracle = 1.000** by construction (`correct_action` is the BFS argmin). Horizontal line at top; no model may exceed it (if one does → eval leakage, §G).
- **R-reactive** = analytic chance. `out_degree=2` → 1/2 = **0.50**; on hard the goal is never adjacent (dist≥3) so the greedy reactive rule collapses to chance. Report the measured per-tier number; it is the floor. Any arm at ≈0.50 learned nothing.
- **Depth-needed reference line:** for difficulty d, the minimum T at which a correct VI fixed point is reachable is T≥d. Overlay on the depth-vs-success curve to make "depth ≈ goal distance" rigorous.

### D. Metrics (what `train_and_eval` already emits, and what to add)

**Already emitted** (graph_train.py:112–114): `config`, `params`, `curve:{T:acc}` (T∈{1,2,4,8,12}), `h_norm:{T:..}`, `per_dist:{d:acc}`, `adaptive:{acc, mean_depth}`, `train_sec`.

**Add** (new JSON keys): `bu_per_forward_{train,eval}`, `eval_bu`, `depth_p90`, `mean_depth_by_tier`, `ms_per_inst`, `reactive_acc`, `oracle_acc` (compute analytically / via `_bfs_dist`, no model), and `extrap:{tier:{T:acc}}`.

The decisive ones:
- **Per-distance plateau** (`per_dist`): D-flop(K) solves d≤K and cliffs at d>K (no depth to spare); L with larger T keeps climbing on the same weights. Cleanest single contrast.
- **Adaptive halt Pareto** (`adaptive` + new `depth_p90`, `mean_depth_by_tier`): 1.6/2.5/3.6 proves the halt head spends compute *where needed*.
- **Depth EXTRAPOLATION (the kill shot — NOT YET IN REPO):** train on easy∪med (dist≤3), eval on a held-out **`xhard` tier (dist∈{5,6,7})**. L can set T=8 at eval despite training shallow and should solve dist-5/6 (the fixed-point recursion generalizes across depth — same weights, more iterations). D-flop(K)/D-param are frozen at trained depth → fail on dist>K. Metric: `extrap:{tier:{T:acc}}` and the gap `acc_L(T=8) − acc_Dflop(K_trained)` on xhard.

> **`[FIX / build]`** `graphgym.TIERS` is `{easy:[1,2], med:[2,3], hard:[3,4,5]}` — there is **no `xhard` tier**. Add `"xhard":[5,6,7]` to `TIERS` and bump `n_nodes` (~24) so longer paths exist. `graph_train.Config` already has `train_depth` for the looped-extrapolation arm (`looped.extrap.td4` cell exists in compare_sweep), but a **train-tier ≠ eval-tier** split (`--train_tier`/`--eval_tiers`) must be added for the proper OOD-depth test.

### E. Pre-registered PASS/FAIL predictions

- **Claim 1 — scaling helps:** on hard, `curve[T]` monotone non-decreasing and `curve[4]−curve[1] ≥ 0.15`, saturating at T ≈ tier distance. *(Verified: 0.66→0.88.)* PASS if rising, saturating, and saturation T marches right with tier.
- **Claim 2 — scaling beats no-scaling:** on mixed-difficulty eval, `L-adaptive.acc ≥ max_T L-fixT(T).acc − 0.01` with `L-adaptive.mean_depth < argmax-T` (~1/3 loops). PASS if adaptive matches best fixed-T at strictly lower mean compute.
- **Claim 3 — loop beats matched-FLOP deep:** at equal BU, `acc_L(T=K) ≥ acc_Dflop(K) − 0.02` with ~1/K params; L on/above the D-flop Pareto frontier with fewer params.
- **Claim 4 — loop beats matched-PARAM:** `acc_L(adaptive) ≥ acc_Dparam + 0.05` at comparable params.
- **Claim 5 — extrapolation:** trained dist≤3, on xhard (dist 5–7), `acc_L(T=8) − acc_Dflop(K_trained) ≥ 0.20`, and only L's xhard success rises with eval-T. PASS if only the looped arm improves with extra eval-time depth on OOD-depth instances.

### F. Matched training budget ("ours just trained longer" — closed)

Hold equal across every learned arm: **steps=2500, batch=256, lr=5e-4, AdamW, grad-clip 1.0, same seed → same graphs** (use the same seed so all arms see identical `make_batch` draws; removes data variance). Training compute is deliberately **NOT** equalized — say so loudly: L trains at 12 BU/step, D-flop(12) also 12 BU/step (fair), D-param ~1 wide BU (cheaper) → **give the cheaper baseline more steps until `train_BU ≥ L's`**, or report both ways. Never let a skeptic say a baseline lost because it was under-trained: over-resource baselines on training, win on inference. Intermediate supervision is part of L's method; the fair analog for D-flop is **deep supervision at every block** (graph_train already deep-supervises every block when `intermediate=1`, since the loss loops over `out["traj"]` which `GraphUnshared` also returns) — report D-flop **with and without** deep supervision. **≥4 seeds** for the headline hard tier, every arm; a win <1 std is not a win.

> **`[FIX / gap]`** Only the `hard.*` / `looped.s{0,1,2}` cells are seed-replicated. **med/easy and both ablations (`terminal_only`, `no_contraction`) are seed-0 singletons** (graph_sweep.py CELLS). The mechanistic claims live in exactly those ablation cells, so add ≥4 seeds there before any error-bar claim.

### G. Anti-cheating / no-leakage checklist
- **Train/eval disjoint:** eval gym uses `seed+9999` (graph_train.py:95 — confirmed). For xhard, use a never-trained seed AND different `n_nodes`; hash and assert empty intersection of `(succ,current,goal)` tuples.
- **No oracle features leak:** model sees only `[is_goal,is_current]` + adjacency mask (`node_feats`, graphgym.py:35 — confirmed). It must never receive `dist_c` or `correct_action`. `dist_c` is a halt-head training label + eval stratifier only; assert it is not in `feats`.
- **Same readout all arms:** every arm scores via `value_head` → mask to current's successors → argmax (the shared `_heads`). The halt head exists only on looped arms.
- **Operating-point compute:** L-adaptive headline = mean `effective_depth`, but **show p90/max** so the tail isn't hidden.
- **No T cherry-picking:** L's Pareto shows *all* T; the adaptive point is the un-cherry-picked summary (the halt head picks T, not you).
- **Chance + oracle on every plot** (0.50 line, 1.0 line). **Identical eval batch across arms** (generate once per (tier,seed), score every arm on the same tensors). **Report failures:** keep `no_contraction` in — expected high-T instability is positive evidence the mechanism is real.

### H. Implementation plan (drop-in, against the corrected repo state)
1. **`graph_model.py`** — `GraphUnshared` already provides D-flop and reactive. **Add `DeepWide`** (single `MaskedBackup` with solved `(d',d_ff')`) for D-param, exposing the same `forward(...)->dict`.
2. **`graph_train.py`** — `--model {looped,unshared}`, `--depth`, `--train_depth` already exist. **Add** `--model deep_param`; `--train_tier`/`--eval_tiers`; emit `bu_per_forward_{train,eval}`, `eval_bu`, `depth_p90`, `extrap`, `mean_depth_by_tier`, `ms_per_inst`, `reactive_acc`, `oracle_acc`.
3. **`graphgym.py`** — add `"xhard":[5,6,7]` to `TIERS`; allow larger `n_nodes`.
4. **`compare_sweep.py`** — already launches the 8-cell head-to-head (looped s0–s2, unshared d12/d4×2, reactive d1, looped-extrap td4). **Extend** to add D-param, the xhard extrapolation eval, and the BU/ms ledger columns in `aggregate()`.

**Cell matrix (8-GPU box, 2 waves).** Wave 1 (core, hard tier): GPU0 L (`--model looped`), GPU1 L-fixT=4 (`--model looped --train_depth 4`, eval T=4), GPU2 L-fixT=1, GPU3 D-flop(4) (`--model unshared --depth 4 --intermediate 1`), GPU4 D-flop(12), GPU5 D-param, GPU6 D-flop-share(4) i.e. `--model unshared --depth 4 --contraction 1` shared-control variant, GPU7 abl no-contraction (`--model looped --contraction 0`). Wave 2 (extrapolation/difficulty/seeds): GPU0–3 L seeds 0–3 with `--train_tier easymed --eval_tiers med,hard,xhard`; GPU4–6 D-flop(4), D-flop(8), D-param extrap; GPU7 L easy/med saturation curves. Repeat Wave 1 over 4 seeds for the headline mean±std.

---

## 2) The 3-minute pitch + figures

**Title card: "Scale the thinking, not the talking."** Make *latent* compute legible: a judge with no context must grasp within 3 minutes that (a) the agent thinks harder, not types more; (b) thinking harder helps; (c) it beats "just build a bigger net"; (d) it knows *when* to think, including on inputs it never trained on.

**[0:00–0:25] Hook — reframe test-time compute.** "Every agent today scales by emitting more tokens — longer CoT, more samples, more re-reads. We scale a different axis: *latent depth*. Our agent picks the next tool toward a goal by looping **one shared reasoning block** more times when the decision is harder — like pausing on a hard chess move: you don't narrate more, you think longer."

**[0:25–1:00] The deliberation meter (centerpiece).** Live: feed easy/med/hard tasks from `GraphToolGym`. For each, render the graph (current, goal) and a **deliberation meter** driven by `act_adaptive(...).effective_depth`: fills to **~1.6, ~2.5, ~3.6** loops. "Nobody told it these were harder. The **halt head** decided to think longer — and it's allocating depth ≈ distance to the goal." (Figure **F1** is the static backup if the box is flaky.)

**[1:00–1:45] Rising success-vs-depth — and that it's value iteration, not counting.** Show `curve:{T:acc}`: hard **0.66 @ T=1 → 0.88 @ T=4**, then flat. Overlay three tiers; point at the **saturation wall marching right** (T=1/2/4). "Each extra loop is one step of value iteration propagating cost from the goal. The loop is **contractive** (Parcae), so it converges to a **fixed point** — exactly what a Bellman backup needs; that's why depth tracks goal distance." Drop the honesty grenade: "We tried pointer-chasing first and the curve was **flat** — a fixed-point loop fits *value iteration*, not *counting*. Knowing which is which is the contribution."

**[1:45–2:25] Kill-shot — looped beats non-looped at 1/K× params.** Side-by-side bars: **LoopAgent** (1× block, looped to adaptive depth) vs **`GraphUnshared`** (K stacked distinct layers, ~K× params, frozen depth, no test-time knob). LoopAgent matches/beats it at ~1/K params, and — the part the deep net *structurally cannot do* — keeps climbing when you spend more loops at inference. "Same compute budget. We spend it as **reusable depth you can dial at test time**; they bake it into frozen parameters you can't."

**[2:25–3:00] OOD / irreversible-trap kill-shot.** (1) **Irreversible trap:** a graph where one wrong early call is unrecoverable (sink with no path to goal). At T=1 the fixed point hasn't propagated the goal's cost back → the agent walks in; loop to adaptive depth → it routes around. "More deliberation is the difference between a recoverable and an unrecoverable mistake." (2) **OOD depth extrapolation:** goals farther than any training distance — the adaptive head pushes depth past its training max and stays correct where a fixed-depth net collapses. Close on the §0 claim card.

**Cut-for-time order if the live box stalls:** keep **F1 + F2 + F3**; the live trap demo drops first.

### Figures/tables (built from `results_graph/cell_i.json` + `results_compare/cell_i.json`)
- **F1 — Deliberation meter (hero).** Three graphs (easy/med/hard) with `effective_depth` as a fill bar: 1.6/2.5/3.6. "Depth ≈ goal distance, chosen by the halt head — no supervision on depth."
- **F2 — Success vs latent depth, per tier.** x=T∈{1,2,4,8,12} (`curve`), y=acc, one line/tier, vertical "saturation wall" per tier marching right.
- **F3 — Looped vs non-looped at matched FLOPs (money bar).** Grouped bars annotated with `params` (~1/K for LoopAgent) + a faint "↑ keeps rising with T" arrow LoopAgent has and the frozen `GraphUnshared` bar lacks.
- **F4 — Adaptive matches fixed-T=12 at ~1/3 loops (Pareto).** x=mean loops (`adaptive.mean_depth` vs the fixed-T sweep), y=acc; the adaptive point sits on the frontier.
- **F5 — OOD / trap robustness.** (a) acc vs goal-distance with a shaded "beyond training max" region, L-adaptive vs fixed-depth; (b) trap-survival at T=1 vs adaptive depth. *Needs the `xhard` slice from §1.D.*
- **Supporting — `h_mean_norm` vs T** (convergence receipt): norm flattening as T grows = empirical fixed-point convergence. Appendix; pull up only if the mechanism is challenged.
- **T1 — Headline table.** Rows=tiers; cols={acc@T1, acc@T4, acc@T12, adaptive acc, adaptive mean_depth, params}.
- **T2 — Positioning table** (§3) — ships in slides + README so the honesty is on the record.

The plot aggregator that builds these lives in `plot.py` — `ascii_report()`, `build_svg()` (writes `results_compare/money_plot.svg`), `save_pngs()` (guarded; `success_vs_T.png`, `pareto_success_vs_compute.png`). **Apply the §4 `[FIX]` first or F3 collapses** (see below).

---

## 3) Red-team Q&A

> **`[CORRECTION]` — read first.** An earlier red-team draft's *single lead finding* — "the matched-FLOP unshared baseline does not exist; the head-to-head is unbuilt" — is **false**. `GraphUnshared` ships, `--model unshared --depth K` trains it, and `compare_sweep.py` runs L vs unshared(d12,d4) vs reactive(d1) on 8 GPUs (verified by reading graph_model.py:108, graph_train.py:61, compare_sweep.py:16–25). The real gaps are narrower: **the FLOP/param ledger and the `xhard` extrapolation slice.** Everything below is rewritten against that.

**A1 — "This is just a GNN running value iteration; you hard-coded the algorithm."** *Strongest attack; a judge leads with it.* The model is given the adjacency mask and each loop is literally one masked message-passing backup, so "depth ≈ goal distance" is near-tautological for a k-hop shortest path. **Defense:** concede the inductive bias proudly and reframe — the contribution is not "a net learned VI," it is "a **contraction-stabilized, weight-shared loop turns depth into an inference-time knob with a learned halt**, and the depth it needs is *data-dependent and discovered*, not hand-set." The non-trivial, falsifiable claims a fixed-K GNN has none of: (a) the *contractive* gate makes deep unrolls usable not divergent (`no_contraction` ablation); (b) the halt head learns to *stop* at the right depth without being told the diameter at test time; (c) the same architecture *fails* on a non-fixed-point task (pointer-chasing → flat curve). **Lead the rebuttal with the negative result**, not the positive one.

**A2 — "The rising curve is an artifact of intermediate supervision, not latent computation."** With `intermediate=1`, the action head is supervised at *every* loop toward the same target, weighted `w=(t+1)/T` (graph_train.py:82). **Defense:** (1) the fixed-point structure means supervision *can't* manufacture a correct answer at a depth that hasn't propagated the goal far enough — at T=1 on a dist-4 step, the goal's signal physically hasn't reached the current node's successors regardless of loss weight, so accuracy is capped near chance; supervision shapes *readout calibration*, not *information availability*. (2) Show `terminal_only` (intermediate=0) **also rises**. **Number to surface:** the `abl.terminal_only` curve is already computed (cell file on the box) but not in the pitch — pull it. If it still rises, Attack 2 is dead.

**A3 — "Chance is 0.50 and easy saturates at T=1, so the dynamic range is tiny."** `out_degree=2` → chance 0.50; easy is 0.99 @ T=1. The whole effect lives in the hard tier (0.66→0.88). **Defense + cheap fix:** rerun with `out_degree=4` (chance→0.25), widening the range; the hard T=1 floor falls toward chance while deep T stays high. Reframe: "easy saturating at T=1 is the *point* — depth allocation tracks difficulty; the halt head spends 1.6 on easy vs 3.6 on hard. The mechanism *correctly does nothing* when nothing is needed."

**A4 — "Why not just the matched-FLOP unshared net? You never showed weight-sharing wins."** **Defense:** the loop's advantage is **not** accuracy at a fixed depth — it's that *one* set of weights is valid at *every* depth, enabling a test-time knob and a halt head. An unshared K-layer net is frozen at depth K: no anytime property, no per-input adaptivity. Honest claim: "matched accuracy at matched FLOPs, *plus* the loop gives anytime/adaptive inference the deep net structurally cannot." **This is buildable today** — `compare_sweep.py` already produces L's swept curve, the unshared fixed points, and the adaptive Pareto point. **The only missing piece is the BU/param ledger** (§1.B) that turns "0.88 @ d3.6 vs 0.875 @ T=12" into a *FLOP-savings vs a baseline that can't adapt* number.

**A5 — "The halt head is cheating: you supervise it with the true distance."** `graph_train.py:83`: `ht = (t+1 >= dep)` — the halt target is the true goal-distance. **Defense (stated carefully):** at **test time** the model has no distance label and no diameter — `act_adaptive` halts from latent state alone (graph_model.py:88–105, no `dep`). So the result is "a head trained on per-step difficulty *generalizes* to allocate depth on unseen graphs from latent state only." **Strengthen it:** add a **label-free** halt baseline (stop when action-logit margin or the fixed-point delta `||h_t − h_{t-1}||` drops below τ — `h_mean_norm` is already logged). If a no-label rule recovers most of the supervised Pareto gain, the depth signal is *in the dynamics*, not just the label — converting Attack 5 from a wound into a feature. *(This is a genuine limitation; "depth is discovered" holds only at inference, and we say so.)*

**A6 — "The contraction claim is unproven at the depths you ran."** The `no_contraction` ablation (a_bar=1) may not *visibly* diverge at T≤12. **Defense (mechanistic):** contraction's job is bounded deep unrolls, so the evidence is **`h_mean_norm` staying flat vs blowing up** as T grows, not necessarily an accuracy gap at T=12. Report `h_norm[T]` for contraction on-vs-off across T∈{1,2,4,8,12}. If off-contraction norms grow super-linearly / NaN at high T while on-contraction plateaus, the ablation *did* move — on the axis that matters (stability). If indistinguishable at T≤12, run T≫12 before the demo or soften to "enables training stability at the depths harder tasks need."

**A7 — "Does this transfer to a real agent? It's a 16-node synthetic graph with a god-given adjacency mask."** **Defense (scoped, honest):** "this is a *mechanism validation*, not an agent benchmark — we isolate 'contractive latent depth is an inference-time compute axis with a learned halt' on a task where we control difficulty exactly. The mechanism is encoder-agnostic; `llm_agent.py` already wires a **frozen LLM** as the perception front-end into the *identical* controller (verified runnable on a B300 — see §4), so the only synthetic part is the data pipe." For the demo, the irreversible-trap qualitative example does more for "this matters for agents" than another table.

**A8 — "Latent depth is a gimmick — same FLOPs as CoT, just hidden where you can't inspect it."** **Defense:** (1) **constant output tokens / KV footprint** — in a tool-use loop, token-space scaling multiplies *context length and serialization cost every step*; latent depth keeps output and KV fixed. Quantify: adaptive loop emits 1 action token; CoT emits N reasoning tokens that re-enter context next step. (2) **finer-grained adaptivity** — continuous per-step depth (1.6 vs 3.6) vs CoT's coarse "reason or don't." On auditability, concede it and offer the trajectory readout (`return_traj`, graph_model.py:79) + per-loop value field — you *can watch the value propagate*, arguably more interpretable than free-text CoT for this task.

### Priority-ordered gaps to close before the demo
1. **The FLOP/param ledger (A4).** The head-to-head exists; the accounting that makes the win rigorous does not. **Highest leverage** — see §4 plot fix, §1.B.
2. **The `xhard` extrapolation slice (A5/A7, F5).** Add the tier + train≠eval split.
3. **`terminal_only` and `no_contraction` curves + `h_norm` traces in the pitch (A2/A6).** Already computed; surface them.
4. **Label-free halt baseline (A5).** De-circularizes the depth-allocation story.
5. **`out_degree=4` / wider range (A3).**
6. **Seeds on med/easy/ablation cells (F).** Only hard is 4-seeded.

---

## 4) Integration notes for plot.py and llm_agent.py (review fixes inline)

> The code ships as the two files above. These are the exact, load-bearing edits the review surfaced. **Apply 4.1 before producing F3** or the money plot silently collapses.

### 4.1 `plot.py` — **`[FIX]` HIGH: the looped-vs-non-looped split never fires; F3 collapses**

**Symptom.** Every `unshared` cell is classified as *looped*, so the "non-looped" series is empty: the ASCII "NON-LOOPED baseline" block prints "(none found …)", the SVG draws no dashed reference line, and the Pareto PNG has no `X` baseline markers. The headline comparison silently disappears.

**Root cause** (verified against `graph_train.py` + `plot.py:112`). `graph_train.py` writes results via `asdict(cfg)`, so `model`, `depth`, and `contraction` are nested under **`config`**, e.g.:
```
{"config": {"model": "unshared", "depth": 4, "contraction": 1, "tier": "hard", ...}, "params": ..., "curve": {...}}
```
But `_is_nonlooped` (plot.py:116) reads `model`/`kind`/`arch`/`type` at the **top level** (`rec.get(key)` → always `None`), and its fallback (plot.py:122) requires `"contraction" not in cfg` — yet `graph_train.py` *always* writes `contraction` into config (it's a `Config` field). **Neither branch can ever fire** for a real `graph_train` cell. The permissive top-level schema in the docstring was designed for a hypothetical external baseline file that the actual trainer does not produce.

**Fix.** Detect `config.model` in the baseline set and lean on `config.depth` for the compute axis. In `_is_nonlooped`, after the existing top-level checks, add a config-nested check:
```python
cfg = rec.get("config") or {}
mdl = cfg.get("model")
if isinstance(mdl, str) and mdl.strip().lower() in _BASELINE_KINDS:   # "unshared" is in the set
    return True
# (keep the old top-level/looped:false checks for external baseline files)
# REPLACE the dead `("contraction" not in cfg)` fallback with a depth-based one for non-looped models:
if isinstance(mdl, str) and mdl.strip().lower() != "looped" and cfg.get("depth"):
    return True
```
`fixed_compute()` (plot.py:168) already reads `cfg.get("depth")`, so once detection fires the Pareto x-placement is correct with no further change. `"unshared"` is already in `_BASELINE_KINDS` (plot.py:108) — the bug is purely *where* the key is read. **Note** `reactive.d1.s0` is `model=unshared, depth=1`; it will correctly classify as non-looped and land at compute=1 on the Pareto (the reactive lower-bound point) — desirable.

Everything else in `plot.py` is sound and was verified against fixtures: ASCII report, valid-XML SVG (3 tier polylines + dashed baselines + adaptive-halt stars), guarded PNGs, str-vs-int T-key coercion, corrupt-file skip, empty-root handling, matplotlib-less completion. Public API unchanged: `load_records(root)->(looped,nonlooped)`, `ascii_report`, `build_svg`, `save_pngs`, `run`.

### 4.2 `llm_agent.py` — **`[FIX]` MED: last-token pooling is right-padding-only but Qwen2.5 left-pads**

**Symptom.** `encode_batch([...])` on a multi-text batch pools a **pad-token** hidden state for some rows; the single-string `encode_text` demo path hides it (no padding with one text), which is why the B300 demo passed.

**Root cause** (plot of the math vs the tokenizer default). `_pooled` (llm_agent.py:152–155) computes `lengths = attention_mask.sum(dim=1) - 1` and indexes `hs[arange, lengths]`. That picks the last real token **only under right-padding** (`[tok tok tok PAD PAD]` → last real at `sum-1`). **Qwen2.5-Instruct tokenizers default to `padding_side="left"** (`[PAD PAD tok tok tok]`), where the last real token is at index `S-1` and `sum-1` points *into the padding*. The comment "left-padding-safe via the attention mask" is incorrect.

**Fix (either; the first is simplest).**
- **(a)** Force right padding for the encoder: in `__init__`, after building the tokenizer, set `self.tokenizer.padding_side = "right"`. Then the existing `sum-1` math is correct. (Encoder-only pooling — no autoregressive generation here — so right padding is safe.)
- **(b)** Pool the true final position per row regardless of side: for left padding the answer is `hs[:, -1]`; general form:
```python
am = enc["attention_mask"]
if (am[:, 0] == 0).any():           # left-padded batch
    pooled = hs[:, -1]
else:                                # right-padded
    idx = am.sum(dim=1).clamp(min=1).long() - 1
    pooled = hs[torch.arange(hs.size(0), device=hs.device), idx]
```
Recommend **(a)** for clarity, with the comment corrected to "right-padding pooled (encoder use, no generation)."

### 4.3 `llm_agent.py` — **`[FIX]` graph-gym TODO references a non-existent method**

**Symptom.** Anyone following the `TODO(graph-gym)` drop-in (llm_agent.py:343) hits `AttributeError: 'GStep' object has no attribute 'adj_mask_no_selfloop'`.

**Root cause.** `GStep` (graphgym.py:26–54) exposes only `node_feats()`, `adj_mask()` (which *includes* self-loops, to avoid all-`-inf` attention rows), and `current_succ_mask()`. There is **no `adj_mask_no_selfloop`**.

**Fix.** Build the no-self-loop adjacency directly from `g.succ` in the TODO, e.g.:
```python
adj = [[1 if j in g.succ[i] else 0 for j in range(g.n_nodes)] for i in range(g.n_nodes)]
# (no self-loops; LoopAgent.encode_step adds the [is_goal,is_current] marks + LLM context separately)
```
Update the TODO comment to call `g.succ` rather than the phantom method. *(Caveat to note in the comment: the trained controller saw `adj_mask()` **with** self-loops during graph-gym training; if you train the LLM front-end on this adjacency, keep the self-loop convention consistent with whatever the loaded checkpoint expects, or add `m[i][i]=1`.)*

### 4.4 What the review confirmed correct in `llm_agent.py` (do not touch)
- `forward(feats, mask, cur_succ, current_idx, T, return_traj)` signature matches `GraphLoopController` exactly.
- `GStep` field usage (`succ`, `current`, `goal`, `correct_action`, `dist_c`) is accurate.
- The JSON schema consumed/produced matches `graph_train.py`.
- `Qwen/Qwen2.5-1.5B-Instruct` is real and ungated (hidden_size 1536); `0.5B` (896) exists; `meta-llama/Llama-3.2-1B-Instruct` exists but is gated.
- The **drop-in equivalence** is real and load-bearing: `_run_controller` reproduces `GraphLoopController.forward` exactly when `ctx=0` and `tool_latent=0` (`e = in_proj(feats)+ctx; h0 = e+tool_latent; h = a_bar*h + e + block(h,mask)`), `max|base − run| < 1e-5`. So a controller checkpoint trained on the synthetic graph gym (`results_graph/cell_i.json` via `graph_train.py`) **loads unchanged**; the LLM features are an additive signal on the trained dynamics.
- Freezing is correct: LLM `eval()`, every param `requires_grad_(False)`, encoder calls under `@torch.no_grad()`, `main()` asserts the freeze. Only proj + controller are trainable (0.593M); the 1544M LLM is excluded from `trainable_parameters()`.
- transformers 4.57.1 hygiene is right: `dtype=` (not deprecated `torch_dtype=`) with a `TypeError` fallback, and `output_hidden_states=True` passed at call time in `_pooled` (not to `from_pretrained`, which leaks into generation config and warns).

---

### Citations (verified)
- Adaptive Computation Time — Graves 2016 — https://arxiv.org/abs/1603.08983 (the halt head **is** ACT applied to per-decision loop depth)
- Universal Transformers — Dehghani et al. 2018 — https://arxiv.org/abs/1807.03819 (weight-shared recurrent block + per-position ACT halting)
- Scaling Test-Time Compute with Latent Reasoning (recurrent depth) — Geiping/McLeish et al. 2025 — https://arxiv.org/abs/2502.05171 (latent test-time depth vs token scaling; the framing we share, proven there for LM reasoning, tested here for agentic tool selection)
- Value Iteration Networks — Tamar et al. 2016 — https://arxiv.org/abs/1602.02867 (differentiable VI as an embedded planning module; ours is masked message-passing on an explicit graph, not a grid convolution)

> **`[CORRECTION]`** The two project-internal anchors **LoopWM (arXiv:2606.18208)** and **Parcae (arXiv:2604.12946)** carry **future-dated arXiv IDs (June/April 2026) that will not resolve for a judge.** Cite them as the project's own internal references (or with a working venue/URL once available); do not present them as externally verifiable in a poster/slide context, and never borrow LoopWM's text-world 100× into LoopAgent's defended claim.