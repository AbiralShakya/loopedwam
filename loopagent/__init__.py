"""LoopAgent: an anytime agent that scales LATENT compute (recurrent depth), not tokens.

Thesis: spend inference-time compute where the step is hard -- by running a weight-shared,
contraction-stable recurrent block more times before committing an action, at CONSTANT output
tokens. This is the LoopWM (arXiv:2606.18208) / Parcae (arXiv:2604.12946) machinery applied to
an agent's per-step decision instead of a physics rollout. The compute knob is loop depth T,
chosen per step by an ACT halt head -- NOT chain-of-thought length or best-of-N (those are
token-space test-time scaling, which this exists to replace).

This package: the looped latent controller (model.py), a synthetic controllable-difficulty
tool-use gym (the data oracle), and the post-training loop.
"""

from .gym import ToolGym, Step, Episode, TIERS, oracle_action, k_hop_policy, policy_accuracy

# model.py needs torch; keep it optional so the gym imports on a torch-less box.
try:
    from .model import LoopController, RecurrentBlock
    _HAS_TORCH = True
except ImportError:  # pragma: no cover
    _HAS_TORCH = False

__all__ = [
    "ToolGym", "Step", "Episode", "TIERS",
    "oracle_action", "k_hop_policy", "policy_accuracy",
]
if _HAS_TORCH:
    __all__ += ["LoopController", "RecurrentBlock"]
