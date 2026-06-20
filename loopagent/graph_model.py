"""VIN-style looped controller for the graph value-iteration task.

One shared message-passing block = one value-iteration backup: each node attends to its successors
(adjacency-masked) and updates its latent "value". Run T times = T rounds of propagation from the
goal. Parcae contraction (A_bar in (0,1)^d) + re-injecting the node marks every loop anchors the
goal boundary condition and keeps deep unrolls bounded -- the value field is the fixed point.

Update:  h_{t+1} = A_bar * h_t + e + R(h_t, mask)      e = in_proj([is_goal, is_current])  (re-injected)
Readout: per-node scalar value v = value_head(h); the action is argmax v over the CURRENT node's
successors (mask everything else to -inf). Loop depth is the inference-time compute knob.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MaskedBackup(nn.Module):
    """One value-iteration backup: adjacency-masked multi-head attention + MLP. Returns the UPDATE R(h)."""

    def __init__(self, d: int, n_heads: int, d_ff: int):
        super().__init__()
        self.nh, self.dh = n_heads, d // n_heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Linear(d_ff, d))

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, N, d = h.shape
        x = self.norm(h)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, N, self.nh, self.dh).transpose(1, 2)
        k = k.view(B, N, self.nh, self.dh).transpose(1, 2)
        v = v.view(B, N, self.nh, self.dh).transpose(1, 2)
        att = (q @ k.transpose(-1, -2)) / self.dh ** 0.5            # (B, nh, N, N)
        att = att.masked_fill(mask[:, None, :, :] == 0, float("-inf"))
        att = att.softmax(-1)
        o = (att @ v).transpose(1, 2).reshape(B, N, d)
        upd = self.proj(o)
        upd = upd + self.mlp(self.norm2(upd))
        return upd


class GraphLoopController(nn.Module):
    def __init__(self, d: int = 128, n_heads: int = 4, d_ff: int = 512,
                 n_feat: int = 2, t_max: int = 12, contractive: bool = True):
        super().__init__()
        self.d, self.t_max, self.contractive = d, t_max, contractive
        self.in_proj = nn.Linear(n_feat, d)
        self.a = nn.Parameter(torch.zeros(d))
        self.log_dt = nn.Parameter(torch.zeros(d))
        self.block = MaskedBackup(d, n_heads, d_ff)
        self.value_head = nn.Linear(d, 1)
        self.halt_head = nn.Linear(d, 1)

    def a_bar(self) -> torch.Tensor:
        if not self.contractive:
            return torch.ones(self.d, device=self.a.device, dtype=self.a.dtype)
        return torch.exp(-F.softplus(self.log_dt) * torch.exp(self.a))

    def _heads(self, h, cur_succ, current_idx):
        v = self.value_head(h).squeeze(-1)                          # (B, N) per-node value
        logits = v.masked_fill(cur_succ == 0, float("-inf"))       # candidates = successors of current
        hcur = h[torch.arange(h.size(0), device=h.device), current_idx]
        halt = torch.sigmoid(self.halt_head(hcur)).squeeze(-1)
        return {"action_logits": logits, "value": v, "halt": halt, "h_mean_norm": h.norm(-1).mean(-1)}

    def forward(self, feats, mask, cur_succ, current_idx, T=None, return_traj=False):
        e = self.in_proj(feats)                                    # (B, N, d) boundary condition
        h = e
        T = self.t_max if T is None else T
        traj = []
        for _ in range(T):
            h = self.a_bar() * h + e + self.block(h, mask)         # one VI backup, contraction-stabilized
            if return_traj:
                traj.append(self._heads(h, cur_succ, current_idx))
        out = self._heads(h, cur_succ, current_idx)
        out["T"] = T
        if return_traj:
            out["traj"] = traj
        return out

    @torch.no_grad()
    def act_adaptive(self, feats, mask, cur_succ, current_idx, eps: float = 0.05):
        e = self.in_proj(feats)
        h = e
        B = feats.size(0)
        cum = torch.zeros(B, device=feats.device)
        used = torch.zeros(B, device=feats.device)
        done = torch.zeros(B, dtype=torch.bool, device=feats.device)
        for _ in range(self.t_max):
            h = self.a_bar() * h + e + self.block(h, mask)
            halt = self._heads(h, cur_succ, current_idx)["halt"]
            cum = torch.where(done, cum, cum + halt)
            used = torch.where(done, used, used + 1.0)
            done = done | (cum >= 1.0 - eps)
            if bool(done.all()):
                break
        out = self._heads(h, cur_succ, current_idx)
        out["effective_depth"] = used
        return out


class GraphUnshared(nn.Module):
    """Non-looped baseline: `depth` DISTINCT (unshared) backup blocks, fixed forward depth.

    Same per-step FLOPs as the looped model run at T=depth, but ~depth x the parameters, and NO
    test-time depth scaling (forward IGNORES T). depth=1 is a reactive 1-step policy (lower bound).
    Used to show: (a) looping matches an unrolled deep net at a fraction of the params (Parcae), and
    (b) without weight-sharing you cannot dial depth at inference -> a flat curve, no anytime knob.
    """

    def __init__(self, d: int = 128, n_heads: int = 4, d_ff: int = 512, depth: int = 8,
                 n_feat: int = 2, contractive: bool = True):
        super().__init__()
        self.d, self.depth, self.contractive, self.t_max = d, depth, contractive, depth
        self.in_proj = nn.Linear(n_feat, d)
        self.blocks = nn.ModuleList([MaskedBackup(d, n_heads, d_ff) for _ in range(depth)])
        self.a = nn.Parameter(torch.zeros(depth, d))
        self.log_dt = nn.Parameter(torch.zeros(depth, d))
        self.value_head = nn.Linear(d, 1)
        self.halt_head = nn.Linear(d, 1)

    def _ab(self, l):
        if not self.contractive:
            return torch.ones(self.d, device=self.a.device, dtype=self.a.dtype)
        return torch.exp(-F.softplus(self.log_dt[l]) * torch.exp(self.a[l]))

    def _heads(self, h, cur_succ, current_idx):
        v = self.value_head(h).squeeze(-1)
        logits = v.masked_fill(cur_succ == 0, float("-inf"))
        hcur = h[torch.arange(h.size(0), device=h.device), current_idx]
        return {"action_logits": logits, "value": v,
                "halt": torch.sigmoid(self.halt_head(hcur)).squeeze(-1),
                "h_mean_norm": h.norm(-1).mean(-1)}

    def forward(self, feats, mask, cur_succ, current_idx, T=None, return_traj=False):
        e = self.in_proj(feats)
        h = e
        traj = []
        for l in range(self.depth):                       # fixed depth; T is ignored (no scaling)
            h = self._ab(l) * h + e + self.blocks[l](h, mask)
            if return_traj:
                traj.append(self._heads(h, cur_succ, current_idx))
        out = self._heads(h, cur_succ, current_idx)
        out["T"] = self.depth
        if return_traj:
            out["traj"] = traj
        return out

    @torch.no_grad()
    def act_adaptive(self, feats, mask, cur_succ, current_idx, eps: float = 0.05):
        out = self.forward(feats, mask, cur_succ, current_idx)
        out["effective_depth"] = torch.full((feats.size(0),), float(self.depth), device=feats.device)
        return out


def param_count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
