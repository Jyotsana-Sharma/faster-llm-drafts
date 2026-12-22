"""Model and tokenizer loading, plus the day-1 compatibility checks between target and draft."""

from __future__ import annotations

import torch

DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}


def pick_device(device: str | None = None) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def resolve_dtype(dtype: str, device: str) -> str:
    """'auto' = bfloat16 on GPUs that support it (A100, L4, H100), float16 on older GPUs
    (T4, P100, V100), float32 on CPU."""
    if dtype != "auto":
        return dtype
    if str(device).startswith("cuda") and torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability(torch.device(device))
        return "bfloat16" if major >= 8 else "float16"
    return "float32"


def load_model(name_or_path: str, dtype: str = "auto", device: str | None = None):
    """Load a causal LM for inference (eval mode, no gradients)."""
    from transformers import AutoModelForCausalLM

    device = pick_device(device)
    dtype = resolve_dtype(dtype, device)
    model = AutoModelForCausalLM.from_pretrained(name_or_path, torch_dtype=DTYPES[dtype])
    model.to(device).eval()
    model.requires_grad_(False)
    return model


@torch.inference_mode()
def ensure_finite(model, probe_ids: list[int], name: str = "model"):
    """float16 can overflow in Qwen models (inf/NaN logits, outputs like '!!!!'). Probe once on a
    real prompt and reload the model in float32 if that happens."""
    if model.dtype != torch.float16:
        return model
    ids = torch.tensor([probe_ids], device=model.device)
    logits = model(input_ids=ids).logits
    if torch.isfinite(logits).all():
        return model
    print(f"WARNING: {name} produced inf/NaN in float16; reloading it in float32.", flush=True)
    path, device = model.name_or_path, model.device
    del model
    torch.cuda.empty_cache()
    return load_model(path, "float32", str(device))


def load_tokenizer(name_or_path: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name_or_path)
    tok.padding_side = "left"  # left padding for any batched generation
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def eos_ids(model, tokenizer) -> list[int]:
    """All end-of-text ids: the generation config's list plus the tokenizer's eos token."""
    ids = set()
    cfg = getattr(model, "generation_config", None)
    eos = getattr(cfg, "eos_token_id", None) if cfg is not None else None
    if isinstance(eos, int):
        ids.add(eos)
    elif eos:
        ids.update(int(e) for e in eos)
    if tokenizer.eos_token_id is not None:
        ids.add(int(tokenizer.eos_token_id))
    return sorted(ids)


def output_vocab_size(model) -> int:
    return int(model.get_output_embeddings().weight.shape[0])


def shared_vocab_size(target, draft, tokenizer=None) -> int:
    """Logit columns used everywhere: real tokenizer tokens that both models have.

    Qwen pads its embedding matrix (151,936 rows for 151,665 real tokens), and the padded rows can
    still get a little probability. Restricting every model to the same real tokens keeps the
    references, the decoding loop and the replay consistent, and keeps padding ids out of outputs.
    """
    sizes = [output_vocab_size(target)]
    if draft is not None:
        sizes.append(output_vocab_size(draft))
    if tokenizer is not None:
        sizes.append(len(tokenizer))
    return min(sizes)


def check_pair(target_tok, draft_tok, target=None, draft=None, sample_text: str | None = None) -> dict:
    """Day-1 checks: same vocabulary, same chat template, same ids for the same text, vocab sizes."""
    text = sample_text or "Natalia sold clips to 48 of her friends in April. #### 72"
    report = {
        "same_vocab": target_tok.get_vocab() == draft_tok.get_vocab(),
        "same_chat_template": target_tok.chat_template == draft_tok.chat_template,
        "same_ids_for_sample": target_tok(text)["input_ids"] == draft_tok(text)["input_ids"],
        "tokenizer_len": len(target_tok),
    }
    if target is not None and draft is not None:
        report.update(
            target_vocab_size=output_vocab_size(target),
            draft_vocab_size=output_vocab_size(draft),
            shared_vocab_size=shared_vocab_size(target, draft),
            target_eos=eos_ids(target, target_tok),
            draft_eos=eos_ids(draft, draft_tok),
        )
        report["vocab_covers_tokenizer"] = report["shared_vocab_size"] >= len(target_tok)
    report["ok"] = all(v for k, v in report.items() if k.startswith(("same_", "vocab_covers")))
    return report
