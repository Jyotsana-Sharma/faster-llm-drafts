"""Token-level knowledge-distillation losses.

The causal-language-model convention used here is important: logits at sequence
position ``t`` predict the token stored at position ``t + 1``.  Consequently,
the default behavior drops the final logit and the first element of the answer
mask.  Set ``shift_for_next_token=False`` only when logits and masks have
already been aligned by the caller.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

LossMethod = Literal["kd", "mask", "tv"]


@dataclass(frozen=True)
class LossDetails:
    """Detached diagnostics for tests, logging, and failure analysis."""

    per_token_kl: Tensor
    raw_weights: Tensor
    normalized_weights: Tensor
    valid_mask: Tensor


def _validate_inputs(target_logits: Tensor, draft_logits: Tensor, answer_mask: Tensor) -> None:
    if target_logits.ndim != 3 or draft_logits.ndim != 3:
        raise ValueError("target_logits and draft_logits must both have shape [batch, sequence, vocabulary]")
    if target_logits.shape != draft_logits.shape:
        if target_logits.shape[:2] == draft_logits.shape[:2] and target_logits.shape[-1] != draft_logits.shape[-1]:
            raise ValueError(
                "target and draft vocabulary dimensions are incompatible: "
                f"{target_logits.shape[-1]} != {draft_logits.shape[-1]}; vocabularies must not be truncated"
            )
        raise ValueError(
            f"target_logits and draft_logits must have identical shapes, got "
            f"{tuple(target_logits.shape)} and {tuple(draft_logits.shape)}"
        )
    if answer_mask.ndim != 2 or answer_mask.shape != target_logits.shape[:2]:
        raise ValueError(
            f"answer_mask must have shape [batch, sequence] = {tuple(target_logits.shape[:2])}, "
            f"got {tuple(answer_mask.shape)}"
        )
    if target_logits.device != draft_logits.device or answer_mask.device != draft_logits.device:
        raise ValueError("target_logits, draft_logits, and answer_mask must be on the same device")
    if not (target_logits.is_floating_point() and draft_logits.is_floating_point()):
        raise TypeError("target_logits and draft_logits must be floating-point tensors")


def _align(
    target_logits: Tensor, draft_logits: Tensor, answer_mask: Tensor, shift_for_next_token: bool
) -> tuple[Tensor, Tensor, Tensor]:
    """Align causal logits with the answer tokens they predict."""
    if shift_for_next_token:
        if target_logits.shape[1] < 2:
            raise ValueError("at least two sequence positions are required for next-token shifting")
        return target_logits[:, :-1], draft_logits[:, :-1], answer_mask[:, 1:].bool()
    return target_logits, draft_logits, answer_mask.bool()


def normalize_token_weights(raw_weights: Tensor, valid_mask: Tensor, eps: float = 1e-8) -> Tensor:
    """Return detached weights whose mean over valid positions is one.

    TV weights can all be zero when teacher and student distributions are
    identical.  In that case uniform weights are used.  The KL is already zero,
    but this fallback avoids a 0/0 and remains useful for tiny numerical errors.
    Invalid positions always receive zero weight.
    """
    if raw_weights.shape != valid_mask.shape:
        raise ValueError("raw_weights and valid_mask must have identical shapes")
    valid = valid_mask.bool()
    count = valid.sum()
    if count.item() == 0:
        raise ValueError("answer_mask contains no valid answer-token positions")
    raw = raw_weights.detach().float().masked_fill(~valid, 0.0)
    mean = raw.sum() / count.float()
    uniform = valid.to(dtype=torch.float32)
    normalized = torch.where(mean > eps, raw / mean.clamp_min(eps), uniform)
    return normalized.masked_fill(~valid, 0.0).detach()


def _selected_distributions(
    target_logits: Tensor, draft_logits: Tensor, valid_mask: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute FP32 log probabilities only at valid answer positions."""
    teacher = target_logits.detach()[valid_mask].float()
    student = draft_logits[valid_mask].float()
    teacher_log_probs = torch.log_softmax(teacher, dim=-1)
    draft_log_probs = torch.log_softmax(student, dim=-1)
    return teacher_log_probs, draft_log_probs, teacher_log_probs.exp()


def distillation_loss(
    target_logits: Tensor,
    draft_logits: Tensor,
    answer_mask: Tensor,
    method: LossMethod = "kd",
    *,
    shift_for_next_token: bool = True,
    eps: float = 1e-8,
    return_details: bool = False,
) -> Tensor | tuple[Tensor, LossDetails]:
    """Compute standard or disagreement-weighted ``KL(teacher || draft)``.

    Args:
        target_logits: Frozen teacher logits, shape ``[B, T, V]``.
        draft_logits: Trainable student logits, shape ``[B, T, V]``.
        answer_mask: True/one exactly at answer tokens (not prompt or padding),
            shape ``[B, T]``.
        method: ``"kd"`` for uniform KD, ``"mask"`` for argmax
            disagreement weights (1.0 disagree, 0.1 agree), or ``"tv"`` for
            total-variation weights.
        shift_for_next_token: Apply causal next-token alignment when true.
        eps: Threshold used by safe weight normalization.
        return_details: Also return detached, full-sequence diagnostics.

    The teacher distribution and all weights are detached.  Gradients therefore
    flow only through the draft log probabilities.
    """
    _validate_inputs(target_logits, draft_logits, answer_mask)
    if method not in {"kd", "mask", "tv"}:
        raise ValueError(f"unknown distillation method {method!r}; expected one of: kd, mask, tv")
    target, draft, valid = _align(target_logits, draft_logits, answer_mask, shift_for_next_token)
    if not valid.any():
        raise ValueError("answer_mask contains no valid answer-token positions after alignment")

    teacher_logp, draft_logp, teacher_p = _selected_distributions(target, draft, valid)
    # KL(p || q) = sum_i p_i [log(p_i) - log(q_i)].
    per_valid_kl = (teacher_p * (teacher_logp - draft_logp)).sum(dim=-1)

    if method == "kd":
        raw_valid = torch.ones_like(per_valid_kl)
    elif method == "mask":
        agree = teacher_logp.argmax(dim=-1).eq(draft_logp.argmax(dim=-1))
        raw_valid = torch.where(agree, 0.1, 1.0).float().detach()
    else:
        # TV(p, q) = 1/2 ||p-q||_1, in [0, 1].
        draft_p = draft_logp.exp()
        raw_valid = (0.5 * (teacher_p - draft_p).abs().sum(dim=-1)).detach()

    raw_full = torch.zeros(valid.shape, dtype=torch.float32, device=valid.device)
    raw_full[valid] = raw_valid
    normalized_full = normalize_token_weights(raw_full, valid, eps=eps)
    normalized_valid = normalized_full[valid]
    loss = (normalized_valid * per_valid_kl).mean()

    if not return_details:
        return loss
    kl_full = torch.zeros(valid.shape, dtype=torch.float32, device=valid.device)
    kl_full[valid] = per_valid_kl.detach()
    details = LossDetails(
        per_token_kl=kl_full.detach(),
        raw_weights=raw_full.detach(),
        normalized_weights=normalized_full.detach(),
        valid_mask=valid.detach(),
    )
    return loss, details


def loss_fn(
    target_logits: Tensor,
    draft_logits: Tensor,
    answer_mask: Tensor,
    method: LossMethod = "kd",
    **kwargs: object,
) -> Tensor | tuple[Tensor, LossDetails]:
    """Shared project interface; see :func:`distillation_loss`."""
    return distillation_loss(target_logits, draft_logits, answer_mask, method=method, **kwargs)
