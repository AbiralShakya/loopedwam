"""Frozen-LLM front-end for the looped latent controller -- makes LoopAgent a REAL agent.

THE THESIS, MADE CONCRETE
-------------------------
A real tool-use agent has to (a) READ a natural-language step -- goal, history, the latest
observation, the menu of available tools -- and (b) DECIDE the next tool. LoopAgent's bet is that
the *deciding* part should scale LATENT compute (loop depth through the weight-shared, Parcae-
contractive `MaskedBackup` block), not token compute (CoT / best-of-N). This module wires a
**frozen** instruct-LLM as the *perception* front-end and hands the *planning* to
`GraphLoopController`:

    natural-language step ──▶ [FROZEN LLM]  ──▶ token hidden states
                                                    │
                                  per-tool reps + a global context vector
                                                    │  (linear projection LLM.hidden -> d)
                                                    ▼
                          [GraphLoopController]  ── run adaptive T value-iteration backups ──▶ pick tool

The LLM perceives; the looped controller *thinks harder without thinking longer*. The LLM is never
asked to emit the answer in tokens -- its hidden states are read once, then all the test-time
compute happens in latent space inside the loop. Output tokens are constant (one tool id) regardless
of how hard the step is; only loop depth T grows with difficulty, set per-step by the halt head.

WHY THE GRAPH MAPPING IS THE RIGHT ONE
--------------------------------------
The controller is a VIN-style masked message-passer over a graph (see graph_model.py): nodes attend
to their successors, and T loops = T rounds of value propagation from the goal toward the current
node. For a tool-use agent the natural graph is the **tool-dependency graph**: node = a tool,
edge i->j = "tool i can hand off to tool j". So we map:

    node i        <- available tool i  (latent initialised from the LLM's encoding of that tool)
    boundary e    <- [is_goal, is_current] marks  +  a global LLM "context" vector (goal/history/obs)
    adj_mask      <- tool-dependency adjacency (who can call whom)
    cur_succ      <- successors of the tool we are currently at (the legal next moves)
    current_idx   <- index of the current tool
    target        <- the next tool on a shortest path to the goal tool (value-iteration answer)

This is *exactly* the graph value-iteration task the controller is trained on (graphgym.py) -- only
now the per-node and per-context features come from a real LLM reading real text instead of the
synthetic [is_goal, is_current] one-hots. The verified depth-vs-success result therefore transfers:
deeper loop == more value-iteration rounds == solves steps whose goal is farther away.

WHAT IS REAL vs SYNTHETIC HERE
------------------------------
REAL: the LLM load + freeze, the tokenisation of an actual chat-formatted tool-use prompt, the
hidden-state extraction, the projection, the looped-controller forward at adaptive depth, the tool
decode, and a runnable multi-step rollout that feeds each chosen tool's observation back in.
SYNTHETIC (clearly TODO-marked): the toy tool set + their dependency graph + the oracle target. Swap
`SyntheticToolWorld` for `loopagent.graphgym.GraphToolGym` (or a real tool API) to train/eval on the
graph gym -- the tensor shapes are identical, so the controller is a drop-in.

FREEZING
--------
The LLM is loaded in eval mode, every parameter gets `requires_grad_(False)`, and all encoder calls
run under `torch.no_grad()`. Only the projection + the controller are trainable. (We expose
`trainable_parameters()` so a trainer can hand exactly those to the optimiser.)

RUN
---
    # CPU-tiny smoke (no network if the model is cached; else downloads ~1-3B weights):
    python -m loopagent.llm_agent --demo --steps 4 --device cpu --llm Qwen/Qwen2.5-0.5B-Instruct
    # On the B300 box (bf16, fast):
    python -m loopagent.llm_agent --demo --device cuda --llm Qwen/Qwen2.5-1.5B-Instruct

Default LLM is `Qwen/Qwen2.5-1.5B-Instruct` -- a real, *ungated* ~1.5B instruct model (hidden_size
1536, verified to exist on the HF Hub) that loads on a single B300 in bf16 with room to spare. Pass
`--llm meta-llama/Llama-3.2-1B-Instruct` to use Llama instead (that repo is gated: needs `hf auth
login` + license acceptance). The projection reads `hidden_size` from the LLM config at runtime, so
any HF causal-LM works without code changes.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .graph_model import GraphLoopController, param_count

# transformers is only needed for the LLM front-end; keep the import lazy/guarded so the rest of the
# package (gyms, controller) still imports on a transformers-less box.
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _HAS_HF = True
except Exception:  # pragma: no cover - environment without transformers
    _HAS_HF = False


# ----------------------------------------------------------------------------------------------- #
# 1. Frozen-LLM context encoder                                                                    #
# ----------------------------------------------------------------------------------------------- #
@dataclass
class EncoderConfig:
    llm_id: str = "Qwen/Qwen2.5-1.5B-Instruct"  # real, ungated, hidden_size=1536 (verified on HF Hub)
    device: str = "cpu"
    dtype: str = "float32"          # use "bfloat16" on the B300
    hidden_layer: int = -1          # which LLM layer's hidden states to read (-1 = last)
    max_len: int = 512              # truncate long prompts


class FrozenLLMEncoder(nn.Module):
    """Loads a frozen instruct-LLM and turns text into pooled hidden-state vectors.

    Two products, both pooled last-token hidden states from layer `hidden_layer`:
      - encode_text(str) -> (H,)        : one vector for an arbitrary string (the global context)
      - encode_batch([str]) -> (n, H)   : one vector per string (the per-tool descriptions)
    H == the LLM hidden size, read from its config (1536 for Qwen2.5-1.5B, 896 for the 0.5B, etc.).
    """

    def __init__(self, cfg: EncoderConfig):
        super().__init__()
        if not _HAS_HF:
            raise RuntimeError(
                "transformers not installed. `pip install transformers accelerate` "
                "(already present in the lmsysorg/sglang container on the box)."
            )
        self.cfg = cfg
        torch_dtype = getattr(torch, cfg.dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.llm_id)
        if self.tokenizer.pad_token is None:           # many decoder LLMs ship without a pad token
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # Force RIGHT padding: _pooled() reads the last real token via index (mask.sum-1), which is
        # only correct for right padding. Qwen2.5-Instruct defaults to LEFT padding (review fix).
        self.tokenizer.padding_side = "right"
        # `dtype=` (not the deprecated `torch_dtype=`) on transformers>=4.56. We request hidden states
        # at call time via `output_hidden_states=True` in `_pooled`, so we do NOT set it here (passing
        # it to from_pretrained leaks into the generation config and warns on newer transformers).
        try:
            self.llm = AutoModelForCausalLM.from_pretrained(cfg.llm_id, dtype=torch_dtype)
        except TypeError:  # older transformers without the `dtype=` kwarg
            self.llm = AutoModelForCausalLM.from_pretrained(cfg.llm_id, torch_dtype=torch_dtype)
        # FREEZE: eval mode, no grad on any LLM parameter, ever.
        self.llm.eval()
        for p in self.llm.parameters():
            p.requires_grad_(False)
        self.llm.to(cfg.device)
        self.hidden_size: int = int(self.llm.config.hidden_size)

    @property
    def device(self) -> torch.device:
        return next(self.llm.parameters()).device

    @torch.no_grad()
    def _pooled(self, texts: List[str]) -> torch.Tensor:
        """Last-token hidden state from layer `hidden_layer` for each text -> (len(texts), H)."""
        enc = self.tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=self.cfg.max_len
        ).to(self.device)
        out = self.llm(**enc, output_hidden_states=True)   # hidden_states: tuple(L+1) of (n, S, H)
        hs = out.hidden_states[self.cfg.hidden_layer]      # (n, S, H)
        # pool the LAST non-pad token of each row (left-padding-safe via the attention mask).
        lengths = enc["attention_mask"].sum(dim=1) - 1     # index of last real token, per row
        idx = lengths.clamp(min=0).long()
        pooled = hs[torch.arange(hs.size(0), device=hs.device), idx]  # (n, H)
        return pooled.float()                              # cast to fp32 for the (small) trainable head

    @torch.no_grad()
    def encode_text(self, text: str) -> torch.Tensor:
        return self._pooled([text])[0]                     # (H,)

    @torch.no_grad()
    def encode_batch(self, texts: List[str]) -> torch.Tensor:
        return self._pooled(texts)                         # (n, H)


# ----------------------------------------------------------------------------------------------- #
# 2. The agent: frozen LLM perception  ->  looped latent planner                                   #
# ----------------------------------------------------------------------------------------------- #
@dataclass
class AgentConfig:
    d: int = 128                # controller width (matches graph_train.py default)
    n_heads: int = 4
    d_ff: int = 512
    t_max: int = 12
    contractive: bool = True
    encoder: EncoderConfig = field(default_factory=EncoderConfig)


@dataclass
class StepInput:
    """One agent decision point, fully specified. This is the bridge object: a real environment OR
    the synthetic world OR GraphToolGym all just need to fill these fields."""
    goal: str                   # natural-language goal ("reach the BILLING tool")
    history: str                # natural-language trace so far ("called SEARCH, then PARSE ...")
    observation: str            # latest observation text
    tools: List[str]            # available tool descriptions, one per node  (len N)
    adj: List[List[int]]        # (N,N) tool-dependency adjacency: adj[i][j]=1 if i can hand off to j
    current: int                # index of the tool we are currently at
    goal_idx: int               # index of the goal tool among `tools`
    target: Optional[int] = None  # supervision: next tool on a shortest path (None at inference)


class LoopAgent(nn.Module):
    """Frozen LLM encodes the step -> projected to d -> GraphLoopController plans at adaptive depth.

    The ONLY trainable parameters are `ctx_proj`, `tool_proj`, and the controller. The LLM is frozen.
    """

    def __init__(self, cfg: AgentConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = FrozenLLMEncoder(cfg.encoder)
        H, d = self.encoder.hidden_size, cfg.d

        # Two projections from LLM space (H) to controller space (d):
        #  - tool_proj:  per-tool LLM rep      -> per-node latent initialisation
        #  - ctx_proj:   global goal/hist/obs  -> a context vector injected into the boundary e
        self.tool_proj = nn.Linear(H, d)
        self.ctx_proj = nn.Linear(H, d)
        # The controller's own in_proj maps the 2-d [is_goal,is_current] marks -> d. We KEEP those
        # marks (they are the boundary condition the loop is trained to re-inject every step) and ADD
        # the projected LLM context, so the latent carries both graph structure and language meaning.
        self.controller = GraphLoopController(
            d=d, n_heads=cfg.n_heads, d_ff=cfg.d_ff, n_feat=2,
            t_max=cfg.t_max, contractive=cfg.contractive,
        )
        self.to(cfg.encoder.device)

    # -- parameter bookkeeping ------------------------------------------------------------------- #
    def trainable_parameters(self):
        """Everything EXCEPT the frozen LLM. Hand these to the optimiser."""
        return list(self.tool_proj.parameters()) + list(self.ctx_proj.parameters()) + \
            list(self.controller.parameters())

    # -- encode one StepInput into the controller's tensors -------------------------------------- #
    def encode_step(self, step: StepInput):
        """StepInput -> (feats, mask, cur_succ, current_idx, ctx) tensors, batch size 1.

        feats        : (1, N, 2)  the [is_goal, is_current] marks (controller's native boundary)
        mask         : (1, N, N)  adjacency (with self-loops) for masked message passing
        cur_succ     : (1, N)     legal next tools = successors of `current`
        current_idx  : (1,)       current node index
        ctx          : (1, d)     projected LLM context vector, broadcast over nodes inside forward
        tool_latent  : (1, N, d)  projected per-tool LLM reps -> node latent initialisation
        """
        dev = self.encoder.device
        N = len(step.tools)

        # --- frozen LLM perception (no grad) ---
        # global context: the goal + history + observation, as a single chat-formatted prompt.
        ctx_prompt = self._format_context(step)
        ctx_vec = self.encoder.encode_text(ctx_prompt)            # (H,)
        tool_vecs = self.encoder.encode_batch(step.tools)         # (N, H)

        # --- project into controller space (trainable) ---
        ctx = self.ctx_proj(ctx_vec).unsqueeze(0)                 # (1, d)
        tool_latent = self.tool_proj(tool_vecs).unsqueeze(0)      # (1, N, d)

        # --- native graph tensors (structure) ---
        feats = torch.zeros(1, N, 2, device=dev)
        feats[0, step.goal_idx, 0] = 1.0
        feats[0, step.current, 1] = 1.0
        # adjacency + self-loops (self-loop keeps no row all -inf, matching graphgym.adj_mask)
        adj = torch.tensor(step.adj, dtype=torch.float32, device=dev)
        mask = (adj + torch.eye(N, device=dev)).clamp(max=1.0).unsqueeze(0)   # (1, N, N)
        cur_succ = adj[step.current].clone().unsqueeze(0)         # (1, N) successors of current
        current_idx = torch.tensor([step.current], dtype=torch.long, device=dev)
        return feats, mask, cur_succ, current_idx, ctx, tool_latent

    @staticmethod
    def _format_context(step: StepInput) -> str:
        return (
            f"You are a tool-use agent.\nGoal: {step.goal}\n"
            f"History: {step.history}\nObservation: {step.observation}\n"
            f"Available tools: {', '.join(step.tools)}\n"
            f"Currently at tool: {step.tools[step.current]}\n"
            f"Which tool should be called next to reach the goal?"
        )

    # -- the planning forward: looped controller with the LLM context injected ------------------- #
    def _run_controller(self, feats, mask, cur_succ, current_idx, ctx, tool_latent,
                        T: Optional[int], adaptive: bool):
        """Run the value-iteration loop, but initialise the latent from the LLM tool reps and add the
        projected context into the re-injected boundary e every loop.

        We reproduce GraphLoopController's update so we can fold in the LLM signal:
            e = in_proj([is_goal,is_current]) + ctx        (boundary: marks + language context)
            h0 = e + tool_latent                            (start from the LLM's per-tool encoding)
            h <- a_bar * h + e + block(h, mask)             (one VI backup, contraction-stabilised)
        Then read action_logits / value / halt via the controller's heads. With ctx=0 and
        tool_latent=0 this is byte-for-byte the trained `GraphLoopController.forward`, so a controller
        trained on the synthetic graph gym drops in unchanged.
        """
        c = self.controller
        e = c.in_proj(feats) + ctx.unsqueeze(1)              # (1, N, d) boundary = marks + LLM context
        h = e + tool_latent                                  # init latent from per-tool LLM reps

        if adaptive:
            B = feats.size(0)
            cum = torch.zeros(B, device=feats.device)
            used = torch.zeros(B, device=feats.device)
            done = torch.zeros(B, dtype=torch.bool, device=feats.device)
            for _ in range(c.t_max):
                h = c.a_bar() * h + e + c.block(h, mask)
                halt = c._heads(h, cur_succ, current_idx)["halt"]
                cum = torch.where(done, cum, cum + halt)
                used = torch.where(done, used, used + 1.0)
                done = done | (cum >= 1.0 - 0.05)
                if bool(done.all()):
                    break
            out = c._heads(h, cur_succ, current_idx)
            out["effective_depth"] = used
            return out

        T = c.t_max if T is None else T
        for _ in range(T):
            h = c.a_bar() * h + e + c.block(h, mask)
        out = c._heads(h, cur_succ, current_idx)
        out["T"] = T
        return out

    def forward(self, step: StepInput, T: Optional[int] = None):
        """Fixed-depth planning. Returns the controller output dict (action_logits over nodes, etc.)."""
        feats, mask, cur_succ, current_idx, ctx, tool_latent = self.encode_step(step)
        return self._run_controller(feats, mask, cur_succ, current_idx, ctx, tool_latent, T, adaptive=False)

    @torch.no_grad()
    def act(self, step: StepInput):
        """Adaptive-depth inference: pick the next tool and report how many loops it took.

        Returns: dict{tool: int (chosen node index), tool_name: str, effective_depth: float,
                       action_logits: (1,N)}.
        """
        feats, mask, cur_succ, current_idx, ctx, tool_latent = self.encode_step(step)
        out = self._run_controller(feats, mask, cur_succ, current_idx, ctx, tool_latent, None, adaptive=True)
        choice = int(out["action_logits"].argmax(-1).item())
        return {
            "tool": choice,
            "tool_name": step.tools[choice],
            "effective_depth": float(out["effective_depth"].item()),
            "action_logits": out["action_logits"],
        }


# ----------------------------------------------------------------------------------------------- #
# 3. Tiny synthetic tool world  (clearly TODO-marked drop-in point for the real graph gym)         #
# ----------------------------------------------------------------------------------------------- #
# TODO(graph-gym): replace this entire block with `loopagent.graphgym.GraphToolGym`. The mapping is
# 1:1 -- a GStep already gives succ/current/goal/correct_action; convert it to a StepInput by:
#   step = StepInput(goal=f"reach tool {g.goal}", history="...", observation="...",
#                    tools=[TOOL_NAMES[i] for i in range(g.n_nodes)],
#                    adj=g.adj_mask_no_selfloop(), current=g.current, goal_idx=g.goal,
#                    target=g.correct_action)
# and supervise `forward(step, T=t).action_logits` against `target` at every T (graph_train.py loss).
class SyntheticToolWorld:
    """A 6-tool dependency graph + an oracle for the demo. Pure stdlib, deterministic.

    Tools form a small DAG-ish graph; given a goal tool, the oracle says which successor of the
    current tool lies on a shortest path. This is a hand-written stand-in for GraphToolGym so the
    demo runs end-to-end without the training set.
    """

    TOOL_NAMES = [
        "search(query): web search returning document ids",
        "fetch(doc_id): download a document's full text",
        "parse(text): extract structured fields from text",
        "calc(expr): evaluate an arithmetic expression",
        "lookup(key): read a value from the knowledge base",
        "answer(value): submit the final answer to the user",
    ]
    # edge i->j : tool i can hand off to tool j
    ADJ = [
        [0, 1, 0, 0, 1, 0],   # search -> fetch, lookup
        [0, 0, 1, 0, 0, 0],   # fetch  -> parse
        [0, 0, 0, 1, 1, 1],   # parse  -> calc, lookup, answer
        [0, 0, 0, 0, 0, 1],   # calc   -> answer
        [0, 0, 0, 1, 0, 1],   # lookup -> calc, answer
        [0, 0, 0, 0, 0, 0],   # answer -> (terminal)
    ]

    def __init__(self):
        self.N = len(self.TOOL_NAMES)

    def _dist_to_goal(self, goal: int) -> List[Optional[int]]:
        from collections import deque
        radj = [[] for _ in range(self.N)]
        for i in range(self.N):
            for j in range(self.N):
                if self.ADJ[i][j]:
                    radj[j].append(i)
        dist: List[Optional[int]] = [None] * self.N
        dist[goal] = 0
        q = deque([goal])
        while q:
            u = q.popleft()
            for w in radj[u]:
                if dist[w] is None:
                    dist[w] = dist[u] + 1
                    q.append(w)
        return dist

    def oracle(self, current: int, goal: int) -> Optional[int]:
        """Successor of `current` with minimum distance-to-goal (the value-iteration answer)."""
        dist = self._dist_to_goal(goal)
        succ = [j for j in range(self.N) if self.ADJ[current][j]]
        if not succ:
            return None
        return min(succ, key=lambda s: (dist[s] if dist[s] is not None else 10 ** 9))

    def make_step(self, current: int, goal: int, history: str, observation: str) -> StepInput:
        return StepInput(
            goal=f"reach the tool `{self.TOOL_NAMES[goal].split('(')[0]}`",
            history=history,
            observation=observation,
            tools=self.TOOL_NAMES,
            adj=self.ADJ,
            current=current,
            goal_idx=goal,
            target=self.oracle(current, goal),
        )


# ----------------------------------------------------------------------------------------------- #
# 4. Demo loop: multi-step rollout driven by the agent                                             #
# ----------------------------------------------------------------------------------------------- #
def run_demo(agent: LoopAgent, max_steps: int = 6, start: int = 0, goal: int = 5) -> Dict:
    """Roll the agent forward: at each step the frozen LLM reads the (synthetic) state, the looped
    controller picks a tool at adaptive depth, we 'execute' it (move to that tool, append a fake
    observation), and continue until we reach the goal tool or run out of steps.

    Prints, per step: the chosen tool, the latent depth the halt head spent, and whether it matched
    the oracle's shortest-path move (the controller is UNTRAINED here, so matches are incidental --
    the point is that the full perception->latent-planning->decode pipeline RUNS end to end).
    """
    world = SyntheticToolWorld()
    current = start
    history = "(start)"
    observation = "no observation yet"
    trace = []
    print(f"\n=== LoopAgent rollout: start={world.TOOL_NAMES[current].split('(')[0]} "
          f"goal={world.TOOL_NAMES[goal].split('(')[0]} ===")
    for t in range(max_steps):
        step = world.make_step(current, goal, history, observation)
        if not step.adj[current] or step.target is None:
            print(f"  step {t}: at terminal tool '{world.TOOL_NAMES[current].split('(')[0]}', stop.")
            break
        res = agent.act(step)
        chosen, oracle = res["tool"], step.target
        ok = "MATCH " if chosen == oracle else "      "
        print(f"  step {t}: at '{world.TOOL_NAMES[current].split('(')[0]:7s}' "
              f"-> chose '{world.TOOL_NAMES[chosen].split('(')[0]:7s}'  "
              f"[latent depth {res['effective_depth']:.1f}/{agent.cfg.t_max}]  "
              f"{ok}(oracle='{world.TOOL_NAMES[oracle].split('(')[0]}')")
        trace.append({"current": current, "chosen": chosen, "oracle": oracle,
                      "depth": res["effective_depth"], "match": chosen == oracle})
        # 'execute' the tool: move there, fabricate an observation, extend the history.
        history = f"{history} -> {world.TOOL_NAMES[chosen].split('(')[0]}"
        observation = f"tool {world.TOOL_NAMES[chosen].split('(')[0]} returned a result"
        current = chosen
        if current == goal:
            print(f"  step {t+1}: reached goal '{world.TOOL_NAMES[goal].split('(')[0]}'.")
            break
    mean_depth = sum(x["depth"] for x in trace) / max(len(trace), 1)
    match_rate = sum(x["match"] for x in trace) / max(len(trace), 1)
    print(f"--- {len(trace)} decisions, mean latent depth {mean_depth:.2f}, "
          f"oracle-match {match_rate:.0%} (untrained: incidental) ---")
    return {"trace": trace, "mean_depth": mean_depth, "match_rate": match_rate}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--demo", action="store_true", help="run the synthetic multi-step rollout")
    p.add_argument("--llm", default=EncoderConfig.llm_id, help="HF id of the frozen instruct LLM")
    p.add_argument("--device", default="cpu", help="cpu | cuda")
    p.add_argument("--dtype", default="float32", help="float32 | bfloat16 (use bf16 on the B300)")
    p.add_argument("--d", type=int, default=128, help="controller width")
    p.add_argument("--t_max", type=int, default=12, help="max loop depth")
    p.add_argument("--steps", type=int, default=6, help="max rollout steps")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--goal", type=int, default=5)
    args = p.parse_args()

    enc_cfg = EncoderConfig(llm_id=args.llm, device=args.device, dtype=args.dtype)
    agent = LoopAgent(AgentConfig(d=args.d, t_max=args.t_max, encoder=enc_cfg))

    n_train = sum(p.numel() for p in agent.trainable_parameters())
    n_frozen = sum(p.numel() for p in agent.encoder.llm.parameters())
    print(f"[LoopAgent] LLM={args.llm} (frozen, {n_frozen/1e6:.0f}M params, "
          f"hidden={agent.encoder.hidden_size})")
    print(f"[LoopAgent] trainable = proj + controller = {n_train/1e6:.3f}M params "
          f"(controller alone: {param_count(agent.controller)/1e6:.3f}M)")
    assert all(not p.requires_grad for p in agent.encoder.llm.parameters()), "LLM not frozen!"

    if args.demo:
        run_demo(agent, max_steps=args.steps, start=args.start, goal=args.goal)
    else:
        print("Pass --demo to run the synthetic rollout. (Import LoopAgent for programmatic use.)")


if __name__ == "__main__":
    main()
