import math

import pytest
import torch

from src.losses import distillation_loss, normalize_token_weights


def _mask(batch=1, sequence=3):
    return torch.ones(batch, sequence, dtype=torch.bool)


def test_identical_distributions_have_zero_kl():
    logits = torch.randn(2, 4, 7)
    loss = distillation_loss(logits, logits.clone().requires_grad_(), _mask(2, 4), "kd")
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_hard_mask_raw_weights_and_normalization():
    # With shifting, positions 0 and 1 predict answer-mask positions 1 and 2.
    target = torch.tensor([[[9.0, 0.0], [9.0, 0.0], [0.0, 0.0]]])
    draft = torch.tensor([[[8.0, 0.0], [0.0, 8.0], [0.0, 0.0]]], requires_grad=True)
    _, d = distillation_loss(target, draft, _mask(), "mask", return_details=True)
    assert d.raw_weights[d.valid_mask].tolist() == pytest.approx([0.1, 1.0])
    assert d.normalized_weights[d.valid_mask].mean().item() == pytest.approx(1.0)


def test_tv_zero_for_identical_and_safe_all_zero_weights():
    logits = torch.randn(1, 4, 5)
    loss, d = distillation_loss(logits, logits.clone().requires_grad_(), _mask(1, 4), "tv", return_details=True)
    assert torch.allclose(d.raw_weights[d.valid_mask], torch.zeros(3))
    assert d.normalized_weights[d.valid_mask].mean().item() == pytest.approx(1.0)
    assert torch.isfinite(loss) and loss.item() == pytest.approx(0.0, abs=1e-6)


def test_tv_approaches_one_for_disjoint_distributions():
    target = torch.tensor([[[50.0, -50.0], [50.0, -50.0]]])
    draft = torch.tensor([[[-50.0, 50.0], [-50.0, 50.0]]], requires_grad=True)
    _, d = distillation_loss(target, draft, _mask(1, 2), "tv", return_details=True)
    assert d.raw_weights[d.valid_mask].item() == pytest.approx(1.0, abs=1e-6)


def test_tv_equals_one_minus_expected_sampling_acceptance():
    p = torch.tensor([0.6, 0.3, 0.1])
    q = torch.tensor([0.2, 0.5, 0.3])
    tv = 0.5 * (p - q).abs().sum()
    acceptance = torch.minimum(p, q).sum()
    assert tv.item() == pytest.approx((1.0 - acceptance).item())


def test_prompt_and_padding_do_not_contribute():
    target = torch.zeros(1, 5, 2)
    draft = target.clone()
    # Only token indexes 2 and 3 are answers; logits indexes 1 and 2 predict them.
    answer_mask = torch.tensor([[0, 0, 1, 1, 0]], dtype=torch.bool)
    draft[:, 0] = torch.tensor([100.0, -100.0])  # prompt predictor, ignored
    draft[:, 1] = torch.tensor([2.0, -2.0])
    draft[:, 2] = torch.tensor([-2.0, 2.0])
    draft[:, 3] = torch.tensor([100.0, -100.0])  # padding predictor, ignored
    loss1 = distillation_loss(target, draft, answer_mask, "kd")
    draft[:, 0] *= -1
    draft[:, 3] *= -1
    loss2 = distillation_loss(target, draft, answer_mask, "kd")
    assert loss1.item() == pytest.approx(loss2.item())


@pytest.mark.parametrize("method", ["kd", "mask", "tv"])
def test_gradients_only_flow_through_draft(method):
    target = torch.randn(2, 4, 5, requires_grad=True)
    draft = torch.randn(2, 4, 5, requires_grad=True)
    loss, details = distillation_loss(target, draft, _mask(2, 4), method, return_details=True)
    assert not details.raw_weights.requires_grad
    assert not details.normalized_weights.requires_grad
    loss.backward()
    assert draft.grad is not None and torch.isfinite(draft.grad).all()
    assert target.grad is None


def test_extreme_logits_are_finite():
    target = torch.tensor([[[1e4, -1e4], [-1e4, 1e4]]])
    draft = torch.tensor([[[-1e4, 1e4], [1e4, -1e4]]], requires_grad=True)
    for method in ("kd", "mask", "tv"):
        assert torch.isfinite(distillation_loss(target, draft, _mask(1, 2), method))


def test_shape_and_vocabulary_errors_are_informative():
    with pytest.raises(ValueError, match="vocabulary dimensions are incompatible"):
        distillation_loss(torch.zeros(1, 3, 4), torch.zeros(1, 3, 5), _mask(), "kd")
    with pytest.raises(ValueError, match="answer_mask must have shape"):
        distillation_loss(torch.zeros(1, 3, 4), torch.zeros(1, 3, 4), _mask(1, 2), "kd")
    with pytest.raises(ValueError, match="unknown distillation method"):
        distillation_loss(torch.zeros(1, 3, 4), torch.zeros(1, 3, 4), _mask(), "bad")


def test_next_token_alignment_uses_mask_at_t_plus_one():
    target = torch.zeros(1, 4, 2)
    draft = target.clone()
    draft[:, 0] = torch.tensor([20.0, -20.0])
    answer_mask = torch.tensor([[0, 1, 0, 0]], dtype=torch.bool)
    shifted = distillation_loss(target, draft, answer_mask, "kd")
    unshifted = distillation_loss(target, draft, answer_mask, "kd", shift_for_next_token=False)
    assert shifted.item() > 10.0
    assert unshifted.item() == pytest.approx(0.0, abs=1e-7)


def test_normalization_ignores_invalid_positions():
    raw = torch.tensor([[2.0, 100.0, 4.0]])
    valid = torch.tensor([[True, False, True]])
    out = normalize_token_weights(raw, valid)
    assert out[valid].mean().item() == pytest.approx(1.0)
    assert out[~valid].item() == 0.0


def test_synthetic_optimization_learns_teacher_distribution():
    torch.manual_seed(4)
    target = torch.tensor([[[2.0, 0.5, -1.0], [0.0, 0.0, 0.0]]])
    draft = torch.nn.Parameter(torch.zeros_like(target))
    optimizer = torch.optim.Adam([draft], lr=0.15)
    initial = distillation_loss(target, draft, _mask(1, 2), "kd").item()
    for _ in range(100):
        optimizer.zero_grad()
        loss = distillation_loss(target, draft, _mask(1, 2), "kd")
        loss.backward()
        optimizer.step()
    final = distillation_loss(target, draft, _mask(1, 2), "kd").item()
    assert final < initial / 100
    assert math.isfinite(final)
