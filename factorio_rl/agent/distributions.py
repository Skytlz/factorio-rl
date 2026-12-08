"""Categorical distributions with invalid-action masking.

Invalid actions get a logit of ``-inf`` *before* the softmax, so they have exactly zero
probability; log-probabilities and the entropy are those of the distribution over the valid
actions only.  All functions are batched over the leading dimensions and differentiable
(the gradient with respect to the logits of masked actions is exactly zero, never NaN).
"""
from __future__ import annotations

import torch

NEG_INF = float("-inf")


def fix_mask(mask: torch.Tensor) -> torch.Tensor:
    """Bool mask in which a row without any valid action is treated as all-valid.

    The environment contract guarantees at least one valid action (WAIT), so this only is a
    guard: an all-``-inf`` row would turn the softmax, the loss and then every weight into NaN.
    """
    mask = mask.bool()
    return mask | ~mask.any(-1, keepdim=True)


def masked_log_probs(logits: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (log-probabilities [..., A] with ``-inf`` at invalid actions, the mask actually used)."""
    mask = fix_mask(mask)
    return torch.log_softmax(logits.masked_fill(~mask, NEG_INF), dim=-1), mask


def entropy(log_probs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Entropy [...] of the masked distribution (0 * -inf never appears: masked terms are dropped)."""
    plogp = log_probs.exp() * log_probs.masked_fill(~mask, 0.0)
    return -plogp.sum(-1) + 0.0  # "+ 0.0" turns the -0.0 of a one-action distribution into 0.0


def kl(log_p: torch.Tensor, log_q: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """KL(p || q) [...] of two masked distributions over the same valid actions (masked terms are dropped)."""
    diff = log_p.masked_fill(~mask, 0.0) - log_q.masked_fill(~mask, 0.0)
    return (log_p.exp() * diff).sum(-1).clamp_min(0.0)


def first_valid(mask: torch.Tensor) -> torch.Tensor:
    """Index of the first valid action of every row."""
    return mask.to(torch.uint8).argmax(-1)


def ensure_valid(actions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Replace any action that is not allowed by ``mask`` with the first valid one.

    With finite logits this never changes anything; it makes "an invalid action is never
    emitted" hold unconditionally (e.g. even if the network produced NaNs).
    """
    ok = mask.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    return torch.where(ok, actions, first_valid(mask))


def sample(log_probs: torch.Tensor, mask: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Draw one action per row with the Gumbel-max trick (exact categorical sampling).

    Masked actions have ``log_prob = -inf`` and the Gumbel noise is finite, so they can never
    be the arg-max.
    """
    u = torch.rand(log_probs.shape, device=log_probs.device, dtype=log_probs.dtype, generator=generator)
    # u is in [0, 1): clamp away the exact 0 so that both logs stay finite
    gumbel = -torch.log(-torch.log(u.clamp_min(torch.finfo(u.dtype).tiny)))
    return ensure_valid((log_probs + gumbel).argmax(-1), mask)


def mode(log_probs: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Most probable valid action of every row."""
    return ensure_valid(log_probs.argmax(-1), mask)
