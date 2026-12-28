"""Input-dependent mixture for a fixed round-level subset (Eqs. 2 and 3)."""

import math

import torch
from torch import Tensor


def mixture_weights(selected_logits: Tensor, beta: float = 1.0) -> Tensor:
    """Return [B, k+1] joint weights in subset order with the local expert last.

    Section VI-D scales exp(0) by beta before normalization. Adding log(beta)
    to the fixed zero logit allows the same stable softmax for all beta > 0.
    """
    if selected_logits.ndim != 2 or not selected_logits.is_floating_point():
        raise ValueError("Selected gate logits must be floating point with shape [B, k]")
    if not math.isfinite(beta) or beta < 0:
        raise ValueError("beta must be finite and nonnegative")
    if beta == 0 and selected_logits.size(1) == 0:
        raise ValueError("beta=0 requires at least one selected global expert")
    reference = math.log(beta) if beta > 0 else -math.inf
    local = selected_logits.new_full((selected_logits.size(0), 1), reference)
    return torch.softmax(torch.cat((selected_logits, local), dim=1), dim=1)


def mix_predictions(
    selected_logits: Tensor,
    global_outputs: Tensor,
    local_output: Tensor,
    beta: float = 1.0,
) -> Tensor:
    """Combine [B, k, C] and [B, C] class scores using [B, k] gate logits.

    The caller must supply global outputs and gate columns in the same order.
    No class softmax is applied here, so the result can enter cross entropy.
    """
    if (
        global_outputs.ndim != 3
        or local_output.ndim != 2
        or global_outputs.shape[:2] != selected_logits.shape
        or local_output.shape != (global_outputs.size(0), global_outputs.size(2))
    ):
        raise ValueError("Expected gate [B, k], global heads [B, k, C], local head [B, C]")
    weights = mixture_weights(selected_logits, beta)
    if selected_logits.size(1) == 0:
        # Weight one still gives the active gate a zero data gradient, so SGD
        # applies the configured quadratic penalty in Eq. (15).
        return weights[:, -1:] * local_output
    shared = (weights[:, :-1, None] * global_outputs).sum(dim=1)
    if beta == 0:
        return shared
    return shared + weights[:, -1:] * local_output
