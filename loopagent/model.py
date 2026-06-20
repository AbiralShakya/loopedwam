"""The looped latent controller -- the on-thesis core of LoopAgent.

Given a frozen-LLM context `ctx` (B, M, d) for one agent step, refine a latent agent-state
`h` (B, N, d) by running a WEIGHT-SHARED recurrent block T times, then decode the action /
value / halt from the terminal latent. Loop depth T is the inference-time compute knob; it is
chosen per step by the halt head (ACT). Tokens out are constant -- compute scales in LATENT space.

Parcae-stable state retention: h <- A_bar * h + B_bar(ctx) + R(h, ctx), with
A_bar = exp(-softplus(dt) * exp(a)) in (0,1)^d so the linear path is contractive (rho < 1) and
deep unrolls do not explode. R is a shared pre-norm attention+MLP block (the nonlinearity R_bar).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RecurrentBlock(nn.Module):
    """The shared nonlinearity R_bar: pre-norm cross-attention over [h, ctx] + MLP. Reused every loop."""

    def __init__(self, d: int, n_heads: int, d_ff: int):
        super().__init__()
        self.norm_attn = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, n_heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d_ff), nn.GELU(), nn.Linear(d_ff, d))

    def forward(self, h: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        x = self.norm_attn(h)                      # (B, N, d)
        kv = torch.cat([x, ctx], dim=1)            # attend to self + frozen context
        a, _ = self.attn(x, kv, kv, need_weights=False)
        h = h + a
        h = h + self.mlp(self.norm_mlp(h))
        return h


class LoopController(nn.Module):
    def __init__(self, d: int = 256, n_heads: int = 8, d_ff: int = 1024,
                 n_latent: int = 8, n_actions: int = 16, t_max: int = 16,
                 contractive: bool = True):
        super().__init__()
        self.d, self.n_latent, self.t_max = d, n_latent, t_max
        self.contractive = contractive  # False = ablation: A_bar=1, no Parcae contraction (expect instability)
        self.h0 = nn.Parameter(torch.randn(1, n_latent, d) * 0.02)   # learned init latent
        # Parcae negative-diagonal state retention -> A_bar in (0,1)^d, rho(A_bar) < 1
        self.a = nn.Parameter(torch.zeros(d))       # A_bar = exp(-softplus(dt)*exp(a))
        self.log_dt = nn.Parameter(torch.zeros(d))  # discretization step Delta
        self.inject = nn.Linear(d, d)               # input injection B_bar (pooled ctx)
        self.block = RecurrentBlock(d, n_heads, d_ff)
        self.action_head = nn.Linear(d, n_actions)
        self.value_head = nn.Linear(d, 1)
        self.halt_head = nn.Linear(d, 1)

    def a_bar(self) -> torch.Tensor:
        """Diagonal state-retention gate in (0,1)^d (contractive). Ablation: ones (no contraction)."""
        if not self.contractive:
            return torch.ones(self.d, device=self.a.device, dtype=self.a.dtype)
        return torch.exp(-F.softplus(self.log_dt) * torch.exp(self.a))

    def _step(self, h: torch.Tensor, ctx: torch.Tensor, ctx_pool: torch.Tensor) -> torch.Tensor:
        h = self.a_bar() * h + self.inject(ctx_pool).unsqueeze(1)   # retention + injection
        return self.block(h, ctx)                                   # nonlinearity R_bar

    def _heads(self, h: torch.Tensor) -> dict:
        s = h.mean(dim=1)                                           # pool latent tokens
        return {
            "action_logits": self.action_head(s),                  # (B, n_actions)
            "value": self.value_head(s).squeeze(-1),               # (B,)
            "halt": torch.sigmoid(self.halt_head(s)).squeeze(-1),  # (B,) in (0,1)
            "h_mean_norm": h.norm(dim=-1).mean(dim=-1),             # (B,) diagnostic
        }

    def forward(self, ctx: torch.Tensor, T: int | None = None, return_traj: bool = False) -> dict:
        """ctx: (B, M, d) frozen-LLM context tokens. Runs T loops (default t_max)."""
        B = ctx.size(0)
        h = self.h0.expand(B, -1, -1).contiguous()
        ctx_pool = ctx.mean(dim=1)
        T = self.t_max if T is None else T
        traj = []
        for _ in range(T):
            h = self._step(h, ctx, ctx_pool)
            if return_traj:
                traj.append(self._heads(h))
        out = self._heads(h)
        out["T"] = T
        if return_traj:
            out["traj"] = traj
        return out

    @torch.no_grad()
    def act_adaptive(self, ctx: torch.Tensor, eps: float = 0.05) -> dict:
        """Anytime inference: loop until the halt head's cumulative mass >= 1-eps or t_max.

        Returns the decision plus the effective depth used per batch element -- the 'how hard
        did it think here' signal that drives the deliberation meter in the demo.
        """
        B = ctx.size(0)
        h = self.h0.expand(B, -1, -1).contiguous()
        ctx_pool = ctx.mean(dim=1)
        cum = torch.zeros(B, device=ctx.device)
        used = torch.zeros(B, device=ctx.device)
        done = torch.zeros(B, dtype=torch.bool, device=ctx.device)
        for _ in range(self.t_max):
            h = self._step(h, ctx, ctx_pool)
            heads = self._heads(h)
            cum = torch.where(done, cum, cum + heads["halt"])
            used = torch.where(done, used, used + 1.0)
            done = done | (cum >= 1.0 - eps)
            if bool(done.all()):
                break
        out = self._heads(h)
        out["effective_depth"] = used
        return out


def param_count(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
