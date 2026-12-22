"""Tiny random Qwen2 models that stand in for the real target and draft in unit tests."""

from __future__ import annotations

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

EOS = (1, 2)


def tiny_qwen(vocab: int, seed: int, layers: int = 2, sharpen: float = 25.0) -> Qwen2ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=vocab,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        tie_word_embeddings=False,
        attn_implementation="eager",
    )
    model = Qwen2ForCausalLM(cfg).eval()
    with torch.no_grad():
        model.lm_head.weight.mul_(sharpen)  # peakier distributions than a fresh init
    return model


def make_pair(noise: float = 0.35, target_vocab: int = 72, draft_vocab: int = 64, seed: int = 0):
    """A target and a draft that is a noisy copy of it. The target's vocabulary is padded
    (72 vs 64 columns) like Qwen's, so the tests also cover logit slicing."""
    target = tiny_qwen(target_vocab, seed)
    draft = tiny_qwen(draft_vocab, seed + 1)
    g = torch.Generator().manual_seed(seed + 2)
    with torch.no_grad():
        t_state = target.state_dict()
        for name, param in draft.named_parameters():
            src = t_state[name]
            if src.shape != param.shape:  # embedding / lm_head rows: copy the shared part
                src = src[: param.shape[0]]
            scale = src.float().std().item() if src.numel() > 1 else 1.0
            param.copy_(src + noise * scale * torch.randn(src.shape, generator=g))
    return target, draft


def prompts(n: int, vocab: int = 64, seed: int = 0, length: int = 8) -> list[list[int]]:
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(3, vocab, (length,), generator=g).tolist() for _ in range(n)]
