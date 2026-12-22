"""Failure analysis from the evaluation's token logs: which tokens are still rejected, and where.

    python -m src.failure_analysis --logs results/token_logs --out docs/reports/failure_analysis

Reads `<name>_<mode>.jsonl` (one line per answer position of the target's reference outputs, written by
`python -m src.evaluate score`) for the untrained draft and every trained draft. For each position:

  greedy    rejected = the draft's top token differs from the target's token (1 - match)
  sampling  rejection probability given the target's token = 1 - r, with r = min(p(y), q(y)) / p(y)

These are per-position properties of each draft, so they do not depend on the draft length gamma. Token
categories use `src.analysis.token_category`, applied to the decoded token text.

Writes CSV tables and figures:
  rejection_by_category.csv   rate per draft, mode and token category (+ share of tokens)
  rejection_by_position.csv   rate per draft, mode and 32-token position bucket
  top_rejected_tokens.csv     most often rejected tokens (greedy), untrained vs each method
  failure_by_category.png/pdf, failure_change_vs_untrained.png/pdf, failure_by_position.png/pdf
  failure_examples.md         two answers with the rejected tokens marked, before and after training
  failure_examples.png/pdf    the same answers as a figure: one mark under a token per draft rejecting it

and the Experiment A breakdown of where training changes acceptance, against the untrained draft on the same
positions of the same target answers:
  greedy_fixed_broken.csv     positions fixed (untrained rejected, trained accepts) and broken (the reverse)
  sampling_by_difficulty.csv  change in sum_x min(p, q), grouped by the untrained draft's value at the position
  expA_where_acceptance_changes.png/pdf
Both are given as contributions to the acceptance rate in percentage points, so each method's bars add up to its
change in the acceptance rate over all positions.
"""

from __future__ import annotations

import argparse
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import token_category
from .plot_decoding import METHOD_STYLE, MODE_TITLE, TEXT, TEXT_2, method_order, save, style_axes

CATEGORIES = ["numbers", "operators", "words", "formatting", "whitespace"]
NAME_RE = re.compile(r"^(?P<name>(?P<method>untrained|kd|mask|tv)(?:_seed(?P<seed>\d+))?)_(?P<mode>greedy|sample)$")


@lru_cache(maxsize=None)
def _byte_decoder() -> dict[str, int]:
    """Inverse of GPT-2's bytes_to_unicode (used by Qwen's byte-level BPE token strings)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


@lru_cache(maxsize=200_000)
def decode_token(token_text: str) -> str:
    """'Ġ12' -> ' 12', 'Ċ' -> '\\n'. Special tokens and unknown characters pass through unchanged."""
    dec = _byte_decoder()
    if not all(ch in dec for ch in token_text):
        return token_text
    return bytes(dec[ch] for ch in token_text).decode("utf-8", errors="replace")


@lru_cache(maxsize=200_000)
def category(token_text: str) -> str:
    cat = token_category(decode_token(token_text))
    return cat if cat in CATEGORIES else "formatting" if cat == "other" else cat


def load_logs(log_dir: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(log_dir.glob("*.jsonl")):
        m = NAME_RE.match(path.stem)
        if not m:
            continue
        df = pd.read_json(path, lines=True)
        df["name"], df["method"], df["mode"] = m["name"], m["method"], m["mode"]
        df["seed"] = int(m["seed"]) if m["seed"] is not None else -1
        df["rejected"] = (1.0 - df["match"].astype(float)) if m["mode"] == "greedy" else (1.0 - df["r"].astype(float))
        df["accept_prob"] = df["beta"].astype(float)  # sum_x min(p, q) in sampling; 0/1 match in greedy
        frames.append(
            df[
                [
                    "name",
                    "method",
                    "seed",
                    "mode",
                    "idx",
                    "pos",
                    "token",
                    "token_text",
                    "draft_top_text",
                    "rejected",
                    "accept_prob",
                ]
            ]
        )
    if not frames:
        raise SystemExit(f"no <name>_<mode>.jsonl token logs in {log_dir}")
    out = pd.concat(frames, ignore_index=True)
    out["category"] = out["token_text"].map(category)
    out["bucket"] = (out["pos"] // 32) * 32
    return out


def per_draft(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Rejection rate per draft (method, seed), mode and `by`, then mean and sd over seeds."""
    g = df.groupby(["method", "seed", "mode", by])["rejected"].agg(["mean", "size"]).reset_index()
    s = (
        g.groupby(["method", "mode", by])
        .agg(rate=("mean", "mean"), rate_sd=("mean", "std"), seeds=("seed", "nunique"), positions=("size", "mean"))
        .reset_index()
    )
    s["rate_sd"] = s["rate_sd"].fillna(0.0)
    return s


def top_rejected(df: pd.DataFrame, n: int = 15, min_count: int = 100) -> pd.DataFrame:
    g = df[df["mode"] == "greedy"].copy()
    g["text"] = g["token_text"].map(decode_token).map(repr)
    r = g.groupby(["method", "text"])["rejected"].agg(["mean", "size"]).reset_index()
    r["seeds"] = r["method"].map(g.groupby("method")["seed"].nunique())
    r["occurrences_per_draft"] = r["size"] / r["seeds"]
    base = r[(r["method"] == "untrained") & (r["occurrences_per_draft"] >= min_count)]
    base = base.sort_values("mean", ascending=False).head(n)[["text", "occurrences_per_draft", "mean"]]
    base = base.rename(columns={"mean": "untrained"})
    for m in ("kd", "mask", "tv"):
        base = base.merge(r[r["method"] == m][["text", "mean"]].rename(columns={"mean": m}), on="text", how="left")
    return base


# ----------------------------------------------------------------------------- figures


def _bars(ax, cats, methods, value, err, title):
    width = 0.8 / len(methods)
    for i, m in enumerate(methods):
        st = METHOD_STYLE[m]
        x = np.arange(len(cats)) + (i - (len(methods) - 1) / 2) * width
        ax.bar(
            x,
            value(m),
            width * 0.92,
            color=st["color"],
            label=st["label"],
            yerr=err(m),
            capsize=2,
            error_kw={"elinewidth": 0.8, "ecolor": TEXT_2},
        )
    ax.set_title(title, fontsize=10, color=TEXT, loc="left")
    style_axes(ax)
    ax.grid(axis="x", visible=False)


def fig_by_category(cat: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    methods = method_order(cat["method"].unique())
    share = cat[cat["method"] == "untrained"].set_index(["mode", "category"])["positions"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6), squeeze=False)
    for ax, mode in zip(axes[0], ("greedy", "sample")):
        c = cat[cat["mode"] == mode].set_index(["method", "category"])
        total = share.loc[mode].sum()
        labels = [f"{k}\n({100 * share.loc[(mode, k)] / total:.0f}%)" for k in CATEGORIES]
        _bars(
            ax,
            CATEGORIES,
            methods,
            lambda m: [100 * c.loc[(m, k), "rate"] for k in CATEGORIES],
            lambda m: [100 * c.loc[(m, k), "rate_sd"] for k in CATEGORIES],
            MODE_TITLE[mode],
        )
        ax.set_xticks(range(len(CATEGORIES)), labels, fontsize=8.5)
    axes[0][0].set_ylabel("Rejection rate (%)")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=9, loc="upper center", ncol=len(lab), bbox_to_anchor=(0.5, 1.0))
    fig.text(
        0.01,
        0.0,
        "In brackets: share of answer tokens. Greedy: draft's top token differs from the target's. "
        "Sampling: 1 - acceptance probability given the target's token. Mean over 3 seeds (bar: sd).",
        fontsize=7.5,
        color=TEXT_2,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.91))
    save(fig, "failure_by_category", out)


def fig_change(cat: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    methods = [m for m in method_order(cat["method"].unique()) if m != "untrained"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), squeeze=False, sharey=True)
    for ax, mode in zip(axes[0], ("greedy", "sample")):
        c = cat[cat["mode"] == mode].set_index(["method", "category"])
        ax.axhline(0, color="#8c8c8c", linewidth=1)
        _bars(
            ax,
            CATEGORIES,
            methods,
            lambda m: [100 * (c.loc[(m, k), "rate"] - c.loc[("untrained", k), "rate"]) for k in CATEGORIES],
            lambda m: [100 * c.loc[(m, k), "rate_sd"] for k in CATEGORIES],
            MODE_TITLE[mode],
        )
        ax.set_xticks(range(len(CATEGORIES)), CATEGORIES, fontsize=9)
    axes[0][0].set_ylabel("Rejection rate vs untrained (pp)")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=9, loc="upper center", ncol=len(lab), bbox_to_anchor=(0.5, 1.0))
    fig.text(
        0.01,
        0.0,
        "Below zero: the trained draft is rejected less often than the untrained draft on that kind of token.",
        fontsize=7.5,
        color=TEXT_2,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.91))
    save(fig, "failure_change_vs_untrained", out)


def fig_by_position(pos: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    methods = method_order(pos["method"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.3), squeeze=False)
    for ax, mode in zip(axes[0], ("greedy", "sample")):
        for m in methods:
            s = pos[(pos["mode"] == mode) & (pos["method"] == m)].sort_values("bucket")
            st = METHOD_STYLE[m]
            ax.plot(
                s["bucket"] + 16,
                100 * s["rate"],
                color=st["color"],
                marker=st["marker"],
                markersize=5,
                markeredgecolor="white",
                linewidth=2,
                label=st["label"],
            )
        ax.set_title(MODE_TITLE[mode], fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("Position in the target's answer (tokens)")
        style_axes(ax)
    axes[0][0].set_ylabel("Rejection rate (%)")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=9, loc="upper center", ncol=len(lab), bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "failure_by_position", out)


def examples(df: pd.DataFrame, out: Path, n: int = 2, max_tokens: int = 120) -> None:
    """Markdown: answers with the greedy-rejected tokens marked, untrained vs seed 0 of each method."""
    g = df[(df["mode"] == "greedy") & (df["seed"].isin([-1, 0]))]
    lines = [
        "# Rejected tokens, before and after training (greedy)",
        "",
        "Tokens in **[brackets]** are positions where the draft's top token differs from the target's, so "
        "speculative decoding would reject the draft there. Same target answer for every draft.",
        "",
    ]
    first = g[g["method"] == "untrained"].groupby("idx")["rejected"].mean().sort_values()
    for idx in list(first.index[len(first) // 2 : len(first) // 2 + n]):  # two typical answers
        lines.append(f"## Test prompt {idx}")
        for m in method_order(g["method"].unique()):
            r = g[(g["method"] == m) & (g["idx"] == idx)].sort_values("pos").head(max_tokens)
            text = "".join(
                f"**[{decode_token(t)}]**" if rej else decode_token(t)
                for t, rej in zip(r["token_text"], r["rejected"] > 0.5)
            )
            lines += [
                "",
                f"**{METHOD_STYLE[m]['label']}** ({int(r['rejected'].sum())} rejected of {len(r)}):",
                "",
                "> " + text.replace("\n", " ⏎ "),
                "",
            ]
    (out / "failure_examples.md").write_text("\n".join(lines))


# ----------------------------------------------------------------------------- Experiment A: where acceptance changes

DIFFICULTY_BINS = [0.0, 0.5, 0.8, 0.95, 0.99, 1.0 + 1e-9]
DIFFICULTY_LABELS = ["< 0.5", "0.5-0.8", "0.8-0.95", "0.95-0.99", ">= 0.99"]


def _paired(df: pd.DataFrame, mode: str) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Untrained rows and each trained draft's rows of one mode, aligned on (answer, position)."""
    d = df[df["mode"] == mode]
    base = d[d["method"] == "untrained"].set_index(["idx", "pos"]).sort_index()
    if base.empty:
        raise SystemExit(f"no untrained {mode} log: the breakdown is relative to the untrained draft")
    trained = {}
    for name, g in d[d["method"] != "untrained"].groupby("name"):
        g = g.set_index(["idx", "pos"]).reindex(base.index)
        if g["token"].isna().any() or not (g["token"].astype(int) == base["token"]).all():
            raise SystemExit(f"{name} ({mode}) was scored on different target answers than the untrained draft")
        trained[name] = g
    return base, trained


def greedy_fixed_broken(df: pd.DataFrame) -> pd.DataFrame:
    """Per trained draft: share of all positions fixed (untrained rejected, now accepted) and broken."""
    base, trained = _paired(df, "greedy")
    hard = base["rejected"] > 0.5
    rows = []
    for name, g in trained.items():
        rej = g["rejected"] > 0.5
        rows.append(
            {
                "name": name,
                "method": g["method"].iloc[0],
                "seed": int(g["seed"].iloc[0]),
                "hard_share": hard.mean(),
                "fixed_pp": 100 * (hard & ~rej).mean(),
                "broken_pp": 100 * (~hard & rej).mean(),
                "fixed_rate_of_hard": (~rej[hard]).mean(),
                "broken_rate_of_easy": rej[~hard].mean(),
            }
        )
    out = pd.DataFrame(rows)
    out["net_pp"] = out["fixed_pp"] - out["broken_pp"]
    return out


def sampling_by_difficulty(df: pd.DataFrame) -> pd.DataFrame:
    """Per trained draft and bin of the untrained draft's sum_x min(p, q): contribution to the change in alpha."""
    base, trained = _paired(df, "sample")
    bins = pd.cut(base["accept_prob"], DIFFICULTY_BINS, right=False, labels=DIFFICULTY_LABELS)
    share = bins.value_counts(normalize=True)
    rows = []
    for name, g in trained.items():
        delta = g["accept_prob"] - base["accept_prob"]
        for label in DIFFICULTY_LABELS:
            inside = bins == label
            rows.append(
                {
                    "name": name,
                    "method": g["method"].iloc[0],
                    "seed": int(g["seed"].iloc[0]),
                    "untrained_accept_prob": label,
                    "share": share[label],
                    "mean_change": delta[inside].mean(),
                    "contribution_pp": 100 * delta.where(inside, 0).mean(),
                }
            )
        rows.append(
            {
                "name": name,
                "method": g["method"].iloc[0],
                "seed": int(g["seed"].iloc[0]),
                "untrained_accept_prob": "all",
                "share": 1.0,
                "mean_change": delta.mean(),
                "contribution_pp": 100 * delta.mean(),
            }
        )
    return pd.DataFrame(rows)


def fig_where_acceptance_changes(gfb: pd.DataFrame, sbd: pd.DataFrame, out: Path) -> None:
    import matplotlib.pyplot as plt

    methods = [m for m in method_order(gfb["method"].unique()) if m != "untrained"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5), squeeze=False, sharey=True, gridspec_kw={"width_ratios": [3, 6]})
    ax = axes[0][0]
    g = gfb.groupby("method")[["fixed_pp", "broken_pp", "net_pp"]].agg(["mean", "std"])
    hard = 100 * gfb["hard_share"].iloc[0]
    cats = [f"fixed\n(of the {hard:.0f}%\nrejected)", f"broken\n(of the {100 - hard:.0f}%\naccepted)", "net"]
    cols, sign = ["fixed_pp", "broken_pp", "net_pp"], [1, -1, 1]
    ax.axhline(0, color="#8c8c8c", linewidth=1)
    _bars(
        ax,
        cats,
        methods,
        lambda m: [s * g.loc[m, (c, "mean")] for c, s in zip(cols, sign)],
        lambda m: [g.loc[m, (c, "std")] for c in cols],
        "Greedy: top-token match",
    )
    ax.set_xticks(range(len(cats)), cats, fontsize=8.5)
    ax.set_ylabel("Contribution to change in acceptance (pp)")

    ax = axes[0][1]
    s = sbd.groupby(["method", "untrained_accept_prob"])["contribution_pp"].agg(["mean", "std"])
    share = sbd.drop_duplicates("untrained_accept_prob").set_index("untrained_accept_prob")["share"]
    cats = DIFFICULTY_LABELS + ["all"]
    labels = [f"{c}\n({100 * share[c]:.0f}%)" for c in DIFFICULTY_LABELS] + ["net"]
    ax.axhline(0, color="#8c8c8c", linewidth=1)
    _bars(
        ax,
        cats,
        methods,
        lambda m: [s.loc[(m, c), "mean"] for c in cats],
        lambda m: [s.loc[(m, c), "std"] for c in cats],
        "Sampling: sum of min(p, q)",
    )
    ax.set_xticks(range(len(cats)), labels, fontsize=8.5)
    ax.set_xlabel("Untrained draft's acceptance probability at the position (share of positions)", fontsize=8.5)
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=9, loc="upper center", ncol=len(lab), bbox_to_anchor=(0.5, 1.0))
    fig.text(
        0.01,
        0.0,
        "Same target answers for every draft. Each method's bars (excluding net) add up to its net change "
        "in the acceptance rate. Mean over 3 seeds (bar: sd).",
        fontsize=7.5,
        color=TEXT_2,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.91))
    save(fig, "expA_where_acceptance_changes", out)


# ----------------------------------------------------------------------------- colour-coded examples


def example_prompts(df: pd.DataFrame, n: int = 2) -> list[int]:
    """Typical answers: the median rejection rate of the untrained draft (greedy), at least 64 tokens long."""
    g = df[(df["mode"] == "greedy") & (df["method"] == "untrained")]
    stats = g.groupby("idx")["rejected"].agg(["mean", "size"])
    stats = stats[stats["size"] >= 64].sort_values("mean")
    mid = len(stats) // 2
    return [int(i) for i in stats.index[mid : mid + n]]


def _wrap(tokens: list[str], width: int) -> list[list[tuple[int, str]]]:
    """Split decoded tokens into lines of at most `width` characters, breaking only between tokens."""
    lines, line, used = [], [], 0
    for k, t in enumerate(tokens):
        if used + len(t) > width and line:
            lines.append(line)
            line, used = [], 0
            t = t.lstrip(" ")
        line.append((k, t))
        used += len(t)
    if line:
        lines.append(line)
    return lines


def fig_examples(df: pd.DataFrame, out: Path, max_lines: int = 3) -> None:
    """Typical answers, each shown once, with one mark under every token per draft that rejects it (greedy;
    untrained draft and seed 0 of each method). Drawn at its printed size (6.5 in wide)."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    g = df[(df["mode"] == "greedy") & (df["seed"].isin([-1, 0]))]
    methods = method_order(g["method"].unique())
    fig_w, font, unit = 6.5, 7.0, 0.118  # inches, points, inches per row unit
    advance = 0.602 * font / 72  # DejaVu Sans Mono advance width, inches
    width = int(fig_w / advance) - 2  # characters per line
    bar_h, bar_gap, text_h = 0.17, 0.05, 1.0
    pitch = text_h + len(methods) * (bar_h + bar_gap) + 0.35
    blocks = []
    for idx in example_prompts(df):
        r = g[(g["method"] == "untrained") & (g["idx"] == idx)].sort_values("pos")
        tokens = [decode_token(t).replace("\n", "\u23ce") for t in r["token_text"]]
        lines = _wrap(tokens, width)[:max_lines]
        rej = {
            m: (g[(g["method"] == m) & (g["idx"] == idx)].sort_values("pos")["rejected"] > 0.5).to_numpy()
            for m in methods
        }
        blocks.append((idx, lines, {m: v[: sum(len(x) for x in lines)] for m, v in rej.items()}))
    height = 1.6 + sum(1.3 + len(lines) * pitch for _, lines, _ in blocks)
    fig = plt.figure(figsize=(fig_w, height * unit))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-1, fig_w / advance - 1)
    ax.set_ylim(height, 0)
    ax.axis("off")
    x = 0.0
    ax.text(0, 0.6, "Rejected by:", fontsize=7.5, color=TEXT_2, va="center", parse_math=False)
    x = 13
    for m in methods:
        ax.add_patch(Rectangle((x, 0.6 - bar_h / 2), 3, bar_h, facecolor=METHOD_STYLE[m]["color"], edgecolor="none"))
        ax.text(x + 4, 0.6, METHOD_STYLE[m]["label"], fontsize=7.5, color=TEXT, va="center", parse_math=False)
        x += 7 + 0.92 * len(METHOD_STYLE[m]["label"])
    y = 1.6
    for idx, lines, rej in blocks:
        counts = ", ".join(f"{int(rej[m].sum())}" for m in methods)
        ax.text(
            0,
            y + 0.45,
            f"Test answer {idx}, first {sum(len(x) for x in lines)} tokens (rejected, in legend order: {counts})",
            fontsize=7.5,
            color=TEXT,
            weight="bold",
            va="center",
            parse_math=False,
        )
        y += 1.3
        for line in lines:
            ax.text(
                0,
                y + text_h / 2,
                "".join(t for _, t in line),
                fontsize=font,
                family="DejaVu Sans Mono",
                va="center",
                ha="left",
                color=TEXT,
                parse_math=False,
            )
            col = 0
            for k, t in line:
                lead = len(t) - len(t.lstrip(" "))
                for j, m in enumerate(methods):
                    if rej[m][k]:
                        ax.add_patch(
                            Rectangle(
                                (col + lead + 0.05, y + text_h + j * (bar_h + bar_gap)),
                                len(t) - lead - 0.1,
                                bar_h,
                                facecolor=METHOD_STYLE[m]["color"],
                                edgecolor="none",
                            )
                        )
                col += len(t)
            y += pitch
    save(fig, "failure_examples", out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", default="results/token_logs")
    ap.add_argument("--out", default="docs/reports/failure_analysis")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = load_logs(Path(args.logs))
    cat = per_draft(df, "category")
    pos = per_draft(df, "bucket")
    cat.to_csv(out / "rejection_by_category.csv", index=False)
    pos.to_csv(out / "rejection_by_position.csv", index=False)
    top_rejected(df).to_csv(out / "top_rejected_tokens.csv", index=False)
    import matplotlib

    matplotlib.use("Agg")
    fig_by_category(cat, out)
    fig_change(cat, out)
    fig_by_position(pos, out)
    examples(df, out)
    fig_examples(df, out)
    gfb = greedy_fixed_broken(df)
    sbd = sampling_by_difficulty(df)
    gfb.to_csv(out / "greedy_fixed_broken.csv", index=False)
    sbd.to_csv(out / "sampling_by_difficulty.csv", index=False)
    fig_where_acceptance_changes(gfb, sbd, out)
    print(f"failure analysis written to {out} ({len(df):,} token positions from {df['name'].nunique()} drafts)")


if __name__ == "__main__":
    main()
