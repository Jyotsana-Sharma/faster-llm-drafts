"""Evaluation command line.

Subcommands (run `python -m src.evaluate <cmd> --help` for all options):
  pair-check  day-1 tokenizer / vocabulary / chat-template checks between target and draft
  references  generate the target's own outputs for the test prompts (once, shared by all drafts)
  score       acceptance rate and tokens per target pass for one draft, every gamma, both modes
  decode      the real speculative decoding loop (Task 1 baseline, lossless check, replay check)
  time        wall-clock speed: target alone vs speculative decoding, plus the draft/target cost ratio
  check       all correctness checks in one go (run before any experiment)

Typical order:
  python -m src.evaluate pair-check
  python -m src.evaluate check --n-prompts 20 --dtype float32
  python -m src.evaluate references --n-prompts 300
  python -m src.evaluate decode --name untrained --gammas 1 2 4 6 8 --n-prompts 50
  python -m src.evaluate score --name untrained --method untrained
  python -m src.evaluate score --draft checkpoints/kd_seed0 --name kd_seed0 --method kd --seed 0
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

from .acceptance import aggregate, replay_trace, score_references, sweep
from .decoding import (
    GREEDY,
    MODES,
    SAMPLE,
    autoregressive_generate,
    batched_generate,
    expected_speedup,
    expected_tokens_per_call,
    make_generator,
    speculative_generate,
)
from .models import (
    check_pair,
    ensure_finite,
    eos_ids,
    load_model,
    load_tokenizer,
    pick_device,
    shared_vocab_size,
)
from .prompts import PROMPT_STYLES, check_prompt_format, encode_prompt, load_gsm8k, read_jsonl, save_jsonl

DEFAULT_TARGET = "Qwen/Qwen2.5-3B-Instruct"
DEFAULT_DATA = "data/splits/test_prompts.jsonl" if Path("data/splits/test_prompts.jsonl").exists() else None
DEFAULT_DRAFT = "Qwen/Qwen2.5-0.5B-Instruct"
PROBE_QUESTION = (
    "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
    "How many clips did Natalia sell altogether in April and May?"
)
ANSWER_RE = re.compile(r"####\s*\$?\s*(-?[\d,]*\.?\d+)")


# ----------------------------------------------------------------------------- small utilities


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def extract_answer(text: str) -> str | None:
    m = ANSWER_RE.findall(text)
    return m[-1].replace(",", "").rstrip(".") if m else None


def last_number(text: str) -> str | None:
    """Last number in the text (Qwen often ends with \\boxed{18} or 'The answer is 18')."""
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def same_number(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-6)
    except ValueError:
        return a == b


def append_rows(path: str, rows: list[dict]) -> None:
    import pandas as pd

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    if path.exists():
        new = pd.concat([pd.read_csv(path), new], ignore_index=True)
    new.to_csv(path, index=False)
    log(f"wrote {len(rows)} rows -> {path}")


def ref_path(ref_dir: str, mode: str) -> Path:
    return Path(ref_dir) / f"{mode}.jsonl"


def load_refs(ref_dir: str, mode: str, n: int | None = None) -> list[dict]:
    path = ref_path(ref_dir, mode)
    if not path.exists():
        sys.exit(f"Missing {path}. Run `python -m src.evaluate references` first.")
    refs = read_jsonl(path)
    return refs[:n] if n else refs


def load_pair(args, need_draft: bool = True):
    tok = load_tokenizer(args.target)
    probe = encode_prompt(tok, PROBE_QUESTION, args.prompt_style)
    target = ensure_finite(load_model(args.target, args.dtype, args.device), probe, "target")
    draft = None
    if need_draft:
        draft = ensure_finite(load_model(args.draft, args.dtype, args.device), probe, "draft")
    V = shared_vocab_size(target, draft, tok)
    log(
        f"target {args.target} ({target.dtype}), draft {getattr(args, 'draft', '-')} "
        f"({draft.dtype if draft is not None else '-'}), vocab {V}, device {target.device}"
    )
    return tok, target, draft, V


def dtype_name(model) -> str:
    return str(model.dtype).replace("torch.", "")


# ----------------------------------------------------------------------------- pair-check


def cmd_pair_check(args) -> None:
    t_tok, d_tok = load_tokenizer(args.target), load_tokenizer(args.draft)
    target = load_model(args.target, args.dtype, args.device)
    draft = load_model(args.draft, args.dtype, args.device)
    report = check_pair(t_tok, d_tok, target, draft)
    if args.format_check and Path(args.format_check).exists():
        report["prompt_format_vs_training_data"] = check_prompt_format(t_tok, args.format_check, args.prompt_style)
        report["ok"] = report["ok"] and report["prompt_format_vs_training_data"]["ok"]
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        sys.exit("Pair check FAILED: fix the tokenizer / vocab / prompt-format mismatch before anything else.")
    log("pair check passed")


# ----------------------------------------------------------------------------- references


def cmd_references(args) -> None:
    tok, target, _, V = load_pair(args, need_draft=False)
    eos = eos_ids(target, tok)
    rows = load_gsm8k("test", args.n_prompts, args.data)
    prompts = [encode_prompt(tok, row["question"], args.prompt_style) for row in rows]
    for mode in args.modes:
        log(f"references: {mode}, {len(rows)} prompts ({args.prompt_style} prompts), batch size {args.batch_size}")
        if args.batch_size > 1:
            results = batched_generate(
                target,
                prompts,
                mode,
                args.temperature,
                args.max_new_tokens,
                eos,
                V,
                args.batch_size,
                args.seed,
                tok.pad_token_id,
                progress=lambda done, total: log(f"  {done}/{total} prompts"),
            )
        else:
            results = []
            for i, p in enumerate(prompts):
                gen = make_generator(target.device, args.seed + i) if mode == SAMPLE else None
                results.append(
                    autoregressive_generate(target, p, mode, args.temperature, args.max_new_tokens, eos, gen, V)
                )
                if (i + 1) % 25 == 0:
                    log(f"  {i + 1}/{len(prompts)} prompts")
        out, correct, graded = [], 0, 0
        for i, (row, p, res) in enumerate(zip(rows, prompts, results)):
            text = tok.decode(res.tokens, skip_special_tokens=True)
            ok = None
            if row.get("answer"):
                gold = extract_answer(row["answer"])
                ok = same_number(extract_answer(text), gold) or same_number(last_number(text), gold)
                correct += ok
                graded += 1
            out.append(
                {
                    "idx": i,
                    "question_id": row.get("id", i),
                    "prompt_style": args.prompt_style,
                    "mode": mode,
                    "temperature": args.temperature,
                    "max_new_tokens": args.max_new_tokens,
                    "target": args.target,
                    "dtype": dtype_name(target),
                    "prompt_ids": p,
                    "output_ids": res.tokens,
                    "finished": res.finished,
                    "correct": ok,
                    "vocab_size": V,
                }
            )
        if mode == GREEDY and args.batch_size > 1 and args.verify > 0:
            same = sum(
                autoregressive_generate(target, prompts[i], GREEDY, 1.0, args.max_new_tokens, eos, vocab_size=V).tokens
                == out[i]["output_ids"]
                for i in range(min(args.verify, len(prompts)))
            )
            log(
                f"  batched greedy outputs identical to the one-at-a-time loop on {same}/{args.verify} "
                "prompts (a difference is a floating-point tie, not a bug)"
            )
        save_jsonl(out, ref_path(args.ref_dir, mode))
        lengths = [len(r["output_ids"]) for r in out]
        acc = correct / graded if graded else float("nan")
        log(
            f"{mode}: saved {len(out)} references, target GSM8K accuracy {acc:.3f} (on {graded} graded; "
            f"answers cut off at {args.max_new_tokens} tokens count as wrong), mean length "
            f"{np.mean(lengths):.1f} tokens, {sum(r['finished'] for r in out)} ended with EOS"
        )
        if mode == GREEDY and graded >= 50 and acc < 0.2:
            log(
                "  WARNING: accuracy is far below what a Qwen2.5 instruct model gets on GSM8K. Look at a few "
                "outputs; if they are garbage, rerun with --dtype float32."
            )


# ----------------------------------------------------------------------------- score


def cmd_score(args) -> None:
    tok, target, draft, V = load_pair(args)
    eos = eos_ids(target, tok)
    rows = []
    for mode in args.modes:
        refs = load_refs(args.ref_dir, mode, args.n_prompts)
        max_new = refs[0]["max_new_tokens"]
        log(f"score {args.name}: {mode}, {len(refs)} references")
        recs = score_references(target, draft, refs, mode, args.temperature, args.batch_size, V)
        if mode == GREEDY:
            agree = np.mean(np.concatenate([r["target_ok"] for r in recs]))
            log(f"  teacher-forced target argmax reproduces {agree:.4%} of greedy reference tokens")
        for agg in sweep(recs, args.gammas, mode, max_new, args.repeats, args.seed, eos):
            g = agg["gamma"]
            rows.append(
                {
                    "name": args.name,
                    "method": args.method,
                    "seed": args.train_seed,
                    "draft": args.draft,
                    "target": args.target,
                    "mode": mode,
                    "temperature": args.temperature if mode == SAMPLE else 0.0,
                    "n_prompts": len(recs),
                    "dtype": dtype_name(target),
                    **agg,
                    "predicted_tokens_per_call": expected_tokens_per_call(agg["alpha_hat"], g),
                    "predicted_from_analytic": expected_tokens_per_call(agg["alpha_analytic"], g),
                    "predicted_from_alpha_all": expected_tokens_per_call(agg["alpha_all_positions"], g),
                    "source": "replay",
                }
            )
            log(
                f"  gamma={g}: alpha={agg['alpha_hat']:.3f}  tokens/pass={agg['tokens_per_call']:.3f} "
                f"(formula {rows[-1]['predicted_tokens_per_call']:.3f})"
            )
        if args.token_log:
            write_token_log(Path(args.token_log) / f"{args.name}_{mode}.jsonl", recs, tok, mode)
    append_rows(args.out, rows)


def write_token_log(path: Path, recs: list[dict], tok, mode: str) -> None:
    """Per-position log for the failure analysis (src/failure_analysis.py; independent of gamma)."""
    rows = []
    for rec in recs:
        y, top = rec["y"], rec["draft_top"]
        texts = tok.convert_ids_to_tokens([int(t) for t in y])
        dtexts = tok.convert_ids_to_tokens([int(t) for t in top])
        for t in range(len(y)):
            row = {
                "idx": rec["idx"],
                "question_id": rec.get("question_id", rec["idx"]),
                "pos": t,
                "token": int(y[t]),
                "token_text": texts[t],
                "draft_top": int(top[t]),
                "draft_top_text": dtexts[t],
                "match": bool(rec["match"][t]),
                "beta": float(rec["beta"][t]),
            }
            if mode == SAMPLE:
                row.update(p_y=float(rec["p_y"][t]), q_y=float(rec["q_y"][t]), r=float(rec["r"][t]))
            rows.append(row)
    save_jsonl(rows, path)
    log(f"  token log ({len(rows)} positions) -> {path}")


# ----------------------------------------------------------------------------- decode


def cmd_decode(args) -> None:
    tok, target, draft, V = load_pair(args)
    eos = eos_ids(target, tok)
    rows = []
    for mode in args.modes:
        refs = load_refs(args.ref_dir, mode, args.n_prompts)
        max_new = refs[0]["max_new_tokens"]
        recs = score_references(target, draft, refs, mode, args.temperature, args.batch_size, V)
        alpha_all = float(np.mean(np.concatenate([r["beta"] for r in recs])))
        for g in args.gammas:
            results, events = [], []
            same_output = same_trace = 0
            for j, ref in enumerate(refs):
                gen = make_generator(target.device, args.seed + j) if mode == SAMPLE else None
                res = speculative_generate(
                    target,
                    draft,
                    ref["prompt_ids"],
                    g,
                    mode,
                    args.temperature,
                    max_new,
                    eos,
                    use_cache=not args.no_cache,
                    generator=gen,
                    vocab_size=V,
                    record_events=bool(args.token_log),
                )
                results.append(res)
                if mode == GREEDY:
                    same_output += res.tokens == ref["output_ids"]
                    rp = replay_trace(recs[j], g, mode, max_new, eos_ids=eos)
                    same_trace += (rp["accepted"], rp["target_calls"]) == (res.accepted, res.target_calls)
                if args.token_log:
                    events += [{"idx": ref["idx"], **e} for e in res.events]
            agg = aggregate([r.summary() for r in results])
            row = {
                "name": args.name,
                "method": args.method,
                "seed": args.train_seed,
                "draft": args.draft,
                "target": args.target,
                "mode": mode,
                "temperature": args.temperature if mode == SAMPLE else 0.0,
                "n_prompts": len(refs),
                "dtype": dtype_name(target),
                "gamma": g,
                **{k: agg[k] for k in agg if k != "finished"},
                "predicted_tokens_per_call": expected_tokens_per_call(agg["alpha_hat"], g),
                "predicted_from_analytic": expected_tokens_per_call(agg["alpha_analytic"], g),
                "alpha_all_positions": alpha_all,
                "predicted_from_alpha_all": expected_tokens_per_call(alpha_all, g),
                "source": "decode",
                "kv_cache": not args.no_cache,
            }
            if mode == GREEDY:
                row["lossless_match_rate"] = same_output / len(refs)
                row["replay_agreement"] = same_trace / len(refs)
            rows.append(row)
            msg = (
                f"decode {mode} gamma={g}: alpha={agg['alpha_hat']:.3f} "
                f"(analytic {agg['alpha_analytic']:.3f}) tokens/pass={agg['tokens_per_call']:.3f} "
                f"formula={row['predicted_tokens_per_call']:.3f}"
            )
            if mode == GREEDY:
                msg += f" lossless={row['lossless_match_rate']:.3f} replay-agree={row['replay_agreement']:.3f}"
            log(msg)
            if args.token_log:
                save_jsonl(events, Path(args.token_log) / f"{args.name}_{mode}_g{g}_decode.jsonl")
    append_rows(args.out, rows)


# ----------------------------------------------------------------------------- time


def _per_token_ms(fn, prompts, warmup: int, repeats: int) -> tuple[float, list]:
    for p in prompts[:warmup]:
        fn(p)
    totals, last = [], None
    for _ in range(repeats):
        secs = toks = 0
        last = []
        for p in prompts:
            res = fn(p)
            secs += res.seconds
            toks += len(res.tokens)
            last.append(res)
        totals.append(1000.0 * secs / toks)
    return statistics.median(totals), last


@torch.inference_mode()
def _forward_ms(model, prompt_ids: list[int], steps: int = 32) -> float:
    """Median time of one single-token forward pass on top of a cached prompt."""
    dev = model.device
    out = model(input_ids=torch.tensor([prompt_ids], device=dev), use_cache=True)
    cache, tok = out.past_key_values, out.logits[0, -1].argmax().view(1, 1)
    times = []
    for _ in range(steps):
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        out = model(input_ids=tok, past_key_values=cache, use_cache=True)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        times.append(1000.0 * (time.perf_counter() - t0))
        cache, tok = out.past_key_values, out.logits[0, -1].argmax().view(1, 1)
    return statistics.median(times)


def cmd_time(args) -> None:
    tok, target, draft, V = load_pair(args)
    eos = eos_ids(target, tok)
    rows = []
    for mode in args.modes:
        refs = load_refs(args.ref_dir, mode, args.n_prompts)
        max_new = refs[0]["max_new_tokens"]
        prompts = [r["prompt_ids"] for r in refs]
        c = statistics.median(_forward_ms(draft, p) for p in prompts[:5]) / statistics.median(
            _forward_ms(target, p) for p in prompts[:5]
        )

        def gen_for(i):
            return make_generator(target.device, args.seed + i) if mode == SAMPLE else None

        base_ms, _ = _per_token_ms(
            lambda p: autoregressive_generate(target, p, mode, args.temperature, max_new, eos, gen_for(0), V),
            prompts,
            args.warmup,
            args.repeats,
        )
        rows.append(
            {
                "name": args.name,
                "method": args.method,
                "seed": args.train_seed,
                "mode": mode,
                "gamma": 0,
                "ms_per_token": base_ms,
                "speedup": 1.0,
                "cost_ratio": c,
                "n_prompts": len(prompts),
                "dtype": dtype_name(target),
            }
        )
        log(f"time {mode}: target alone {base_ms:.2f} ms/token, draft/target cost ratio c={c:.3f}")
        for g in args.gammas:
            ms, results = _per_token_ms(
                lambda p: speculative_generate(
                    target,
                    draft,
                    p,
                    g,
                    mode,
                    args.temperature,
                    max_new,
                    eos,
                    generator=gen_for(0),
                    vocab_size=V,
                ),
                prompts,
                args.warmup,
                args.repeats,
            )
            agg = aggregate([r.summary() for r in results])
            rows.append(
                {
                    "name": args.name,
                    "method": args.method,
                    "seed": args.train_seed,
                    "mode": mode,
                    "gamma": g,
                    "ms_per_token": ms,
                    "speedup": base_ms / ms,
                    "cost_ratio": c,
                    "alpha_hat": agg["alpha_hat"],
                    "tokens_per_call": agg["tokens_per_call"],
                    "predicted_speedup": expected_speedup(agg["alpha_hat"], g, c),
                    "n_prompts": len(prompts),
                    "repeats": args.repeats,
                    "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
                    "dtype": dtype_name(target),
                }
            )
            log(
                f"  gamma={g}: {ms:.2f} ms/token, speedup {base_ms / ms:.2f}x "
                f"(formula {rows[-1]['predicted_speedup']:.2f}x)"
            )
    append_rows(args.out, rows)


# ----------------------------------------------------------------------------- check


def cmd_check(args) -> None:
    """All correctness checks; exits non-zero if a required check fails."""
    t_tok, d_tok = load_tokenizer(args.target), load_tokenizer(args.draft)
    target = load_model(args.target, args.dtype, args.device)
    draft = load_model(args.draft, args.dtype, args.device)
    report = {"pair": check_pair(t_tok, d_tok, target, draft)}
    V = shared_vocab_size(target, draft, t_tok)
    eos = eos_ids(target, t_tok)
    rows = load_gsm8k("test", args.n_prompts, args.data)
    prompts = [encode_prompt(t_tok, r["question"], args.prompt_style) for r in rows]
    max_new = args.max_new_tokens

    # 1. Greedy speculative decoding == target alone, token for token.
    mismatches, refs = [], []
    for i, p in enumerate(prompts):
        ref = autoregressive_generate(target, p, GREEDY, 1.0, max_new, eos, vocab_size=V)
        spec = speculative_generate(target, draft, p, 4, GREEDY, 1.0, max_new, eos, vocab_size=V)
        refs.append({"idx": i, "prompt_ids": p, "output_ids": ref.tokens, "max_new_tokens": max_new})
        if spec.tokens != ref.tokens:
            j = next(
                (k for k, (a, b) in enumerate(zip(spec.tokens, ref.tokens)) if a != b),
                min(len(spec.tokens), len(ref.tokens)),
            )
            with torch.inference_mode():
                ids = torch.tensor([p + ref.tokens[:j]], device=target.device)
                top2 = target(input_ids=ids).logits[0, -1, :V].float().topk(2).values
            mismatches.append({"prompt": i, "first_diff": j, "target_top2_gap": float(top2[0] - top2[1])})
    report["lossless"] = {
        "prompts": len(prompts),
        "identical": len(prompts) - len(mismatches),
        "mismatches": mismatches,
        "note": "A mismatch with a tiny top-2 gap is a floating-point tie, not a bug. Use --dtype float32.",
    }

    # 2. KV-cache loop == no-cache loop (outputs and counts), on 2 short prompts.
    same_cache = True
    for p in prompts[:2]:
        a = speculative_generate(target, draft, p, 4, GREEDY, 1.0, 48, eos, use_cache=True, vocab_size=V)
        b = speculative_generate(target, draft, p, 4, GREEDY, 1.0, 48, eos, use_cache=False, vocab_size=V)
        same_cache &= (a.tokens, a.accepted, a.target_calls) == (b.tokens, b.accepted, b.target_calls)
    report["cache_equals_no_cache"] = same_cache

    # 3. Replay of the trace == real loop (greedy).
    recs = score_references(target, draft, refs, GREEDY, 1.0, args.batch_size, V)
    agree = 0
    for rec, ref, p in zip(recs, refs, prompts):
        spec = speculative_generate(target, draft, p, 4, GREEDY, 1.0, max_new, eos, vocab_size=V)
        rp = replay_trace(rec, 4, GREEDY, max_new, eos_ids=eos)
        agree += (rp["accepted"], rp["target_calls"], rp["checked"]) == (
            spec.accepted,
            spec.target_calls,
            spec.checked,
        )
    report["replay_agrees_with_loop"] = {"prompts": len(recs), "agree": agree}

    # 4. Sampling: measured acceptance matches the average of sum(min(p, q)).
    acc = chk = 0
    beta = 0.0
    per_pos = []
    for i, p in enumerate(prompts):
        res = speculative_generate(
            target,
            draft,
            p,
            4,
            SAMPLE,
            args.temperature,
            max_new,
            eos,
            generator=make_generator(target.device, args.seed + i),
            vocab_size=V,
            record_events=True,
        )
        acc, chk, beta = acc + res.accepted, chk + res.checked, beta + res.beta_sum
        per_pos += [float(e["accepted"]) - e["beta"] for e in res.events if "beta" in e]
    se = float(np.std(per_pos) / math.sqrt(max(len(per_pos), 1)))
    report["sampling_acceptance"] = {
        "measured_alpha": acc / chk,
        "mean_sum_min_pq": beta / chk,
        "checked": chk,
        "difference": acc / chk - beta / chk,
        "standard_error": se,
        "ok": abs(acc / chk - beta / chk) < 4 * se + 1e-9,
    }

    # 5. Optional cross-check with Hugging Face assisted generation (greedy).
    if args.hf_assisted:
        from transformers import GenerationConfig

        cfg = GenerationConfig(
            do_sample=False,
            max_new_tokens=max_new,
            repetition_penalty=1.0,
            temperature=None,
            top_p=None,
            top_k=None,
            eos_token_id=eos,
            pad_token_id=t_tok.pad_token_id,
        )
        same = 0
        try:
            for p, ref in zip(prompts, refs):
                ids = torch.tensor([p], device=target.device)
                out = target.generate(
                    ids, attention_mask=torch.ones_like(ids), assistant_model=draft, generation_config=cfg
                )
                hf = out[0, len(p) :].tolist()
                same += hf == ref["output_ids"] or hf == ref["output_ids"] + [t_tok.pad_token_id]
            report["hf_assisted_matches"] = {"prompts": len(prompts), "identical": same}
        except ValueError as err:  # HF refuses pairs whose config.vocab_size differs
            report["hf_assisted_matches"] = {"skipped": str(err)[:200]}

    print(json.dumps(report, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    log(f"report -> {args.out}")
    failed = [
        name
        for name, ok in [
            ("pair", report["pair"]["ok"]),
            ("cache", same_cache),
            ("sampling", report["sampling_acceptance"]["ok"]),
        ]
        if not ok
    ]
    tie_only = all(m["target_top2_gap"] < 0.05 for m in mismatches)
    if mismatches and not tie_only:
        failed.append("lossless")
    if failed:
        sys.exit(f"FAILED checks: {failed}")
    log("all required checks passed" + (" (lossless mismatches are near-ties only)" if mismatches else ""))


# ----------------------------------------------------------------------------- merge


def cmd_merge(args) -> None:
    """Concatenate CSVs written by parallel runs (e.g. one per GPU) into one file."""
    import pandas as pd

    frames = [pd.read_csv(p) for p in args.inputs if Path(p).exists()]
    if not frames:
        sys.exit("merge: none of the input files exist")
    out = pd.concat(frames, ignore_index=True)
    if Path(args.out).exists() and args.out not in args.inputs:
        out = pd.concat([pd.read_csv(args.out), out], ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    log(f"merged {len(frames)} files ({len(out)} rows) -> {args.out}")


# ----------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, draft=True):
        p.add_argument("--target", default=DEFAULT_TARGET)
        if draft:
            p.add_argument("--draft", default=DEFAULT_DRAFT, help="HF id or a checkpoint folder")
        p.add_argument(
            "--dtype",
            default="auto",
            choices=["auto", "bfloat16", "float16", "float32"],
            help="auto: bfloat16 on A100/L4/H100, float16 on T4/P100/V100, float32 on CPU",
        )
        p.add_argument("--device", default=None)
        p.add_argument("--temperature", type=float, default=1.0, help="sampling mode temperature")
        p.add_argument("--seed", type=int, default=0, help="random seed for sampling")
        p.add_argument("--n-prompts", type=int, default=None)
        p.add_argument(
            "--data",
            default=DEFAULT_DATA,
            help="test prompts JSONL (default: the 300-prompt test split in data/splits/test_prompts.jsonl)",
        )
        p.add_argument(
            "--prompt-style",
            default="plain",
            choices=PROMPT_STYLES,
            help="plain = the training prompt format (default); instruct = adds an answer-format line",
        )
        p.add_argument("--ref-dir", default="results/references")
        return p

    def tagged(p):
        p.add_argument("--name", default="untrained", help="row label, e.g. kd_seed0")
        p.add_argument("--method", default="untrained", help="untrained | kd | mask | tv")
        p.add_argument("--train-seed", type=int, default=-1, help="training seed of the draft")
        p.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
        return p

    p = common(sub.add_parser("pair-check", help="tokenizer / vocabulary / prompt-format checks"))
    p.add_argument(
        "--format-check",
        default="data/samples/val_sample.jsonl",
        help="training records to compare prompt token ids with ('' to skip)",
    )
    p.set_defaults(fn=cmd_pair_check)

    p = common(sub.add_parser("references", help="target outputs for the test prompts"), draft=False)
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=16, help="1 = exact one-at-a-time loop (slow)")
    p.add_argument("--verify", type=int, default=3, help="greedy prompts re-run one at a time to compare")
    p.set_defaults(fn=cmd_references, n_prompts=300)

    p = tagged(common(sub.add_parser("score", help="replayed acceptance statistics for a draft")))
    p.add_argument("--gammas", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6, 8])
    p.add_argument("--repeats", type=int, default=20, help="replays per prompt in sampling mode")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--token-log", default="results/token_logs", help="folder; '' to skip")
    p.add_argument("--out", default="results/scores.csv")
    p.set_defaults(fn=cmd_score)

    p = tagged(common(sub.add_parser("decode", help="real decoding loop")))
    p.add_argument("--gammas", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6, 8])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--no-cache", action="store_true", help="use loop version 1 (slow)")
    p.add_argument("--token-log", default="", help="folder for per-round event logs")
    p.add_argument("--out", default="results/decode.csv")
    p.set_defaults(fn=cmd_decode, n_prompts=100)

    p = tagged(common(sub.add_parser("time", help="wall-clock speedup")))
    p.add_argument("--gammas", nargs="+", type=int, default=[1, 2, 3, 4, 6, 8])
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", default="results/timing.csv")
    p.set_defaults(fn=cmd_time, n_prompts=50, modes=[GREEDY])

    p = sub.add_parser("merge", help="concatenate CSVs from parallel runs")
    p.add_argument("--inputs", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_merge)

    p = common(sub.add_parser("check", help="correctness checks"))
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--hf-assisted", action="store_true", help="also compare with HF assisted generation")
    p.add_argument("--out", default="results/check_report.json")
    p.set_defaults(fn=cmd_check, n_prompts=20)
    return ap


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    if getattr(args, "device", None) is None:
        args.device = pick_device()
    if hasattr(args, "token_log") and args.token_log == "":
        args.token_log = None
    args.fn(args)


if __name__ == "__main__":
    main()
