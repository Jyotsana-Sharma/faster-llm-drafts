"""Single-GPU, equal-budget distillation trainer.

Uses src.losses.loss_fn for all training methods:
  --loss kd    standard KL(target || draft) on every teacher answer token
  --loss mask  greedy top-token disagreement weights (Method A)
  --loss tv    sampling total-variation weights (Method B)

The frozen target's probabilities are always computed online, never saved.
The training file (input_ids + answer_mask), optimizer settings, dataset
ordering, and initial draft model are held fixed across losses for each seed.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=Path("configs/train.json"))
    known, _ = pre.parse_known_args(argv)
    if known.config.is_file():
        defaults = json.loads(known.config.read_text(encoding="utf-8"))
    elif known.config == Path("configs/train.json"):
        defaults = {}  # support running src.train from outside the repository
    else:
        raise FileNotFoundError(f"config file not found: {known.config}")
    parser = argparse.ArgumentParser(description=__doc__, parents=[pre])
    parser.add_argument("--loss", choices=("kd", "mask", "tv"), default="kd")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true", help="CPU-only synthetic optimization (no downloads)")
    parser.add_argument("--show-config", action="store_true", help="print merged config without loading models")
    parser.add_argument("--train-data", type=Path, default=Path("data/generated/train.jsonl"))
    parser.add_argument("--validation-data", type=Path, default=Path("data/generated/val.jsonl"))
    parser.add_argument("--draft-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--target-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--output-root", type=Path, default=Path("checkpoints"))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument(
        "--batch-size", type=int, default=4, help="micro-batch size; effective batch = size x accumulation"
    )
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--validation-batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lora", action="store_true", help="for T4: train adapter rather than full draft")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--max-train-samples", type=int, default=0, help="debug only; 0 = all")
    parser.add_argument("--max-val-samples", type=int, default=0, help="debug only; 0 = all")
    parser.add_argument("--max-steps", type=int, default=0, help="debug only; 0 = 2 full epochs")
    parser.add_argument("--skip-initial-validation", action="store_true")
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="explicitly replace only this run's output folder")
    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    for key in ("train_data", "validation_data", "output_root"):
        setattr(args, key, Path(getattr(args, key)))
    if args.epochs < 1 or args.batch_size < 1 or args.gradient_accumulation < 1:
        parser.error("epochs, batch-size and gradient-accumulation must be positive")
    if args.validation_batch_size < 1 or args.max_length < 2:
        parser.error("validation-batch-size must be positive and max-length >=2")
    if args.learning_rate <= 0 or args.max_steps < 0:
        parser.error("learning-rate must be positive and max-steps non-negative")
    if args.lora_rank < 1:
        parser.error("lora-rank must be positive")
    return args


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Determinism where available; record hardware/library versions for exact replication.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _dtype_for(args: argparse.Namespace, torch: Any) -> tuple[Any, str]:
    if args.precision == "bf16" or (args.precision == "auto" and torch.cuda.is_bf16_supported()):
        if not torch.cuda.is_bf16_supported():
            raise ValueError("BF16 requires a compatible GPU (e.g. A100)")
        return torch.bfloat16, "bf16"
    if args.precision == "fp16" or (args.precision == "auto" and args.lora):
        if not args.lora:
            raise ValueError("FP16 trainable base weights are numerically unsafe here; choose --lora or use A100 BF16")
        return torch.float16, "fp16"
    return torch.float32, "fp32"


def acceptance_proxy_counts(target_logits: Any, draft_logits: Any, answer_mask: Any) -> dict[str, float]:
    """Teacher-forced proxies, NOT actual speculative-decoding acceptance.

    Greedy: fraction of valid next-token predictions with identical top tokens.
    Sampling: average sum_v min(p_t(v),q_t(v)) = 1 - TV(p_t,q_t).
    """
    import torch

    if target_logits.shape != draft_logits.shape or answer_mask.shape != target_logits.shape[:2]:
        raise ValueError("invalid logits/answer_mask shapes")
    valid = answer_mask[:, 1:].bool()
    n = int(valid.sum().item())
    if n == 0:
        return {"tokens": 0.0, "greedy_matches": 0.0, "sampling_overlap_sum": 0.0, "kl_sum": 0.0}
    t = target_logits[:, :-1][valid].float()
    d = draft_logits[:, :-1][valid].float()
    greedy = t.argmax(-1).eq(d.argmax(-1)).sum().item()
    logp, logq = torch.log_softmax(t, -1), torch.log_softmax(d, -1)
    p, q = logp.exp(), logq.exp()
    sampling = torch.minimum(p, q).sum(-1).sum().item()
    kl = (p * (logp - logq)).sum(-1).sum().item()
    return {
        "tokens": float(n),
        "greedy_matches": float(greedy),
        "sampling_overlap_sum": float(sampling),
        "kl_sum": float(kl),
    }


def aggregate_proxy_counts(chunks: list[dict[str, float]]) -> dict[str, float]:
    n = sum(x["tokens"] for x in chunks)
    if n == 0:
        raise ValueError("validation contains no valid answer tokens")
    return {
        "valid_answer_tokens": int(n),
        "greedy_acceptance_proxy": sum(x["greedy_matches"] for x in chunks) / n,
        "sampling_acceptance_proxy": sum(x["sampling_overlap_sum"] for x in chunks) / n,
        "mean_teacher_student_kl": sum(x["kl_sum"] for x in chunks) / n,
    }


def validate_proxy(target: Any, draft: Any, loader: Any, device: Any) -> dict[str, float]:
    """Evaluate against 500 held-out TRAIN prompts without decoding into the future."""
    import torch

    draft.eval()
    target.eval()
    parts = []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            attention = batch["attention_mask"].to(device)
            answer_mask = batch["answer_mask"].to(device)
            t_logits = target(input_ids=ids, attention_mask=attention, use_cache=False).logits
            d_logits = draft(input_ids=ids, attention_mask=attention, use_cache=False).logits
            parts.append(acceptance_proxy_counts(t_logits, d_logits, answer_mask))
            del ids, attention, answer_mask, t_logits, d_logits
    result = aggregate_proxy_counts(parts)
    draft.train()
    return result


def _make_loader(dataset: Any, tokenizer: Any, *, batch_size: int, shuffle: bool, seed: int) -> Any:
    import torch
    from torch.utils.data import DataLoader

    from .data import make_collator

    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
        collate_fn=make_collator(tokenizer.pad_token_id),
    )


def synthetic_smoke_test(method: str, seed: int, steps: int = 80) -> float:
    """CPU-only optimization cross-check of the losses."""
    import torch

    from .losses import loss_fn

    torch.manual_seed(seed)
    teacher = torch.randn(2, 5, 11)
    draft = torch.nn.Parameter(torch.randn(2, 5, 11))
    mask = torch.tensor([[0, 0, 1, 1, 1], [0, 1, 1, 1, 0]], dtype=torch.bool)
    optimizer = torch.optim.Adam([draft], lr=0.1)
    initial = float(loss_fn(teacher, draft, mask, method=method).detach())
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(teacher, draft, mask, method=method)
        loss.backward()
        optimizer.step()
    final = float(loss_fn(teacher, draft, mask, method=method).detach())
    print(
        json.dumps(
            {"mode": "synthetic_smoke", "method": method, "seed": seed, "initial_loss": initial, "final_loss": final}
        )
    )
    if not final < initial:
        raise RuntimeError(f"synthetic optimization did not improve: {initial} -> {final}")
    return final


def _load_data(args: argparse.Namespace, tokenizer: Any) -> tuple[Any, Any, dict[str, Any]]:
    from .data import load_teacher_jsonl, validate_answer_file

    if not args.train_data.is_file():
        raise FileNotFoundError(
            f"teacher training data not available: {args.train_data}; run src.data prepare/generate"
        )
    train_info = validate_answer_file(args.train_data, tokenizer, expected_model=args.target_model)
    if train_info["source_splits"] != {"train": train_info["records"]}:
        raise ValueError("training JSONL contains non-training GSM8K examples")
    train = load_teacher_jsonl(args.train_data, tokenizer, args.max_length)
    if not args.max_train_samples and len(train) != 6973:
        raise ValueError(
            f"incomplete full training data: {len(train)} answers, expected 6973; "
            "generate the rest or explicitly set --max-train-samples for a debug run"
        )
    if args.max_train_samples:
        train.examples = train.examples[: args.max_train_samples]
    if args.skip_validation:
        return train, None, {"train": train_info}
    if not args.validation_data.is_file():
        raise FileNotFoundError(f"teacher validation data unavailable: {args.validation_data}")
    if args.validation_data.resolve() == args.train_data.resolve():
        raise ValueError("train and validation data paths are identical (leakage)")
    val_info = validate_answer_file(args.validation_data, tokenizer, expected_model=args.target_model)
    if val_info["source_splits"] != {"train": val_info["records"]}:
        raise ValueError("validation JSONL contains non-GSM8K-train examples")
    from .data import read_jsonl

    train_ids = {r["id"] for r in read_jsonl(args.train_data)}
    val_ids = {r["id"] for r in read_jsonl(args.validation_data)}
    if train_ids & val_ids:
        raise ValueError("training and validation IDs overlap")
    val = load_teacher_jsonl(args.validation_data, tokenizer, args.max_length)
    if not args.max_val_samples and len(val) != 500:
        raise ValueError(
            f"incomplete full validation data: {len(val)} answers, expected 500; "
            "generate the rest or explicitly set --max-val-samples for a debug run"
        )
    if args.max_val_samples:
        val.examples = val.examples[: args.max_val_samples]
    return train, val, {"train": train_info, "validation": val_info}


def train(args: argparse.Namespace) -> Path:
    """Train one method/seed. Save a Hugging Face checkpoint plus its exact run logs."""
    import torch

    try:
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("real training requires transformers; install requirements-gpu.txt") from exc
    from .data import assert_matching_tokenizers
    from .losses import loss_fn

    if not torch.cuda.is_available():
        raise SystemExit("Real-model training requires CUDA (A100 preferred); --smoke-test runs on CPU")

    _seed_everything(args.seed)
    dtype, precision_name = _dtype_for(args, torch)
    run_dir = args.output_root / args.loss / f"seed-{args.seed}"
    if run_dir.exists() and any(run_dir.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"{run_dir} is not empty; pass --overwrite to replace THIS run")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    start = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(args.draft_model)
    target_tokenizer = AutoTokenizer.from_pretrained(args.target_model)
    tokenizer_check = assert_matching_tokenizers(tokenizer, target_tokenizer)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    train_set, val_set, data_info = _load_data(args, tokenizer)
    loader = _make_loader(train_set, tokenizer, batch_size=args.batch_size, shuffle=True, seed=args.seed)
    val_loader = (
        _make_loader(val_set, tokenizer, batch_size=args.validation_batch_size, shuffle=False, seed=0)
        if val_set is not None
        else None
    )

    # The teacher stays frozen and is never passed to the optimizer.
    target = AutoModelForCausalLM.from_pretrained(args.target_model, dtype=dtype).to(device)
    target.eval()
    target.requires_grad_(False)
    draft = AutoModelForCausalLM.from_pretrained(args.draft_model, dtype=dtype).to(device)
    if target.config.vocab_size != draft.config.vocab_size or draft.config.vocab_size < len(tokenizer):
        raise ValueError("target/draft output vocabulary mismatch (or tokenizer exceeds output vocabulary)")
    if args.gradient_checkpointing:
        draft.gradient_checkpointing_enable()
    if hasattr(draft.config, "use_cache"):
        draft.config.use_cache = False
    if args.lora:
        try:
            from peft import LoraConfig, TaskType, get_peft_model
        except ImportError as exc:
            raise RuntimeError("--lora requires peft; install requirements-gpu.txt") from exc
        draft = get_peft_model(
            draft,
            LoraConfig(
                r=args.lora_rank,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                bias="none",
                task_type=TaskType.CAUSAL_LM,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            ),
        )
    trainable = [param for param in draft.parameters() if param.requires_grad]
    if not trainable:
        raise RuntimeError("no trainable parameters in draft")
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=args.weight_decay)
    total_expected_steps = math.ceil(len(loader) / args.gradient_accumulation) * args.epochs
    if args.max_steps:
        total_expected_steps = min(args.max_steps, total_expected_steps)
    meta = {
        "method": args.loss,
        "seed": args.seed,
        "draft_model": args.draft_model,
        "target_model": args.target_model,
        "precision": precision_name,
        "effective_batch_size": args.batch_size * args.gradient_accumulation,
        "optimizer": "AdamW",
        "scheduler": "constant",
        "loss_interface": "src.losses.loss_fn",
        "tokenizer_check": tokenizer_check,
        "dataset": data_info,
        "train_examples_used": len(train_set),
        "validation_examples_used": len(val_set) if val_set else 0,
        "expected_optimizer_steps": total_expected_steps,
        "configuration": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "package_versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "device_name": torch.cuda.get_device_name(0),
        "note": "Quick acceptance metrics are teacher-forced proxies, not end-to-end decoding acceptance or speedup.",
    }
    (run_dir / "training_config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    model_dir = run_dir / "model"
    history_path = run_dir / "training_history.jsonl"
    global_step, micro_step, epochs_completed = 0, 0, 0
    last_proxy = None
    last_loss = None
    optimizer.zero_grad(set_to_none=True)
    with history_path.open("w", encoding="utf-8") as history:

        def log(row: dict[str, Any]) -> None:
            history.write(json.dumps(row) + "\n")
            history.flush()
            print(json.dumps(row), flush=True)

        if val_loader is not None and not args.skip_initial_validation:
            last_proxy = validate_proxy(target, draft, val_loader, device)
            log({"stage": "before_training", "optimizer_step": 0, **last_proxy})
        draft.train()
        for epoch in range(args.epochs):
            for batch_index, batch in enumerate(loader):
                ids = batch["input_ids"].to(device)
                attn = batch["attention_mask"].to(device)
                mask = batch["answer_mask"].to(device)
                # no_grad (not inference_mode): tensors in the teacher distribution
                # are needed by autograd to compute gradients of the STUDENT logits.
                with torch.no_grad():
                    target_logits = target(input_ids=ids, attention_mask=attn, use_cache=False).logits
                draft_logits = draft(input_ids=ids, attention_mask=attn, use_cache=False).logits
                loss = loss_fn(target_logits, draft_logits, mask, method=args.loss)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite {args.loss} loss at epoch {epoch} batch {batch_index}")
                # Divide by the ACTUAL size of the current accumulation group;
                # this also handles its final partial group correctly.
                group_size = min(
                    args.gradient_accumulation,
                    len(loader) - (batch_index // args.gradient_accumulation) * args.gradient_accumulation,
                )
                (loss / group_size).backward()
                micro_step += 1
                last_loss = float(loss.detach().cpu())
                del ids, attn, mask, target_logits, draft_logits, loss
                if (batch_index + 1) % args.gradient_accumulation == 0 or batch_index + 1 == len(loader):
                    torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    log(
                        {
                            "stage": "train",
                            "epoch": epoch + 1,
                            "optimizer_step": global_step,
                            "micro_step": micro_step,
                            "last_microbatch_loss": last_loss,
                        }
                    )
                    if args.max_steps and global_step >= args.max_steps:
                        break
            epochs_completed = epoch + 1
            if val_loader is not None:
                last_proxy = validate_proxy(target, draft, val_loader, device)
                log({"stage": "validation", "epoch": epoch + 1, "optimizer_step": global_step, **last_proxy})
            if args.max_steps and global_step >= args.max_steps:
                break

    draft.save_pretrained(model_dir, safe_serialization=True)
    tokenizer.save_pretrained(model_dir)
    torch.cuda.synchronize()
    result = {
        "method": args.loss,
        "seed": args.seed,
        "learning_rate": args.learning_rate,
        "optimizer_steps": global_step,
        "micro_steps": micro_step,
        "epochs_completed": epochs_completed,
        "effective_batch_size": args.batch_size * args.gradient_accumulation,
        "train_examples_used": len(train_set),
        "validation_examples_used": len(val_set) if val_set else 0,
        "last_microbatch_loss": last_loss,
        "validation": last_proxy,
        "draft_model": args.draft_model,
        "target_model": args.target_model,
        "precision": precision_name,
        "lora": args.lora,
        "max_length": args.max_length,
        "train_sha256": data_info["train"]["sha256"],
        "validation_sha256": data_info.get("validation", {}).get("sha256"),
        "wall_seconds": round(time.monotonic() - start, 3),
        "peak_gpu_allocated_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "model_path": str(model_dir),
        "model_format": "peft_adapter" if args.lora else "full_huggingface_model",
        "valid_full_experiment": (
            not any([args.max_steps, args.max_train_samples, args.max_val_samples, args.skip_validation])
            and len(train_set) == 6973
            and val_set is not None
            and len(val_set) == 500
        ),
    }
    (run_dir / "training_metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"checkpoint_saved": str(model_dir), "summary": str(run_dir / "training_metrics.json")}))
    return model_dir


def main() -> None:
    args = _parse_args()
    if args.show_config:
        print(
            json.dumps(
                {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}, indent=2
            )
        )
    elif args.smoke_test:
        synthetic_smoke_test(args.loss, args.seed)
    else:
        train(args)


if __name__ == "__main__":
    main()
