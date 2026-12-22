"""Figures and tables for the evaluation results.

  python -m src.plot_decoding task1   --decode results/decode.csv            # Figure: measured vs formula
  python -m src.plot_decoding expb    --scores results/scores.csv            # Figure: gamma sweep by method
  python -m src.plot_decoding speedup --timing results/timing.csv            # Figure: wall-clock speedup
  python -m src.plot_decoding table   --scores results/scores.csv --gamma 4  # Markdown + CSV summary table

All figures are saved as PDF (for LaTeX) and PNG into docs/reports/figures/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FIG_DIR = Path("docs/reports/figures")
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
# Fixed colour per method (validated categorical slots 1-3; the untrained draft is a neutral reference).
METHOD_STYLE = {
    "untrained": {"color": "#8c8c8c", "label": "Untrained draft", "marker": "o"},
    "kd": {"color": "#257de0", "label": "Standard distillation", "marker": "s"},
    "mask": {"color": "#f47230", "label": "Method A (hard mask)", "marker": "^"},
    "tv": {"color": "#00b894", "label": "Method B (soft weights)", "marker": "D"},
}
MODE_TITLE = {"greedy": "Greedy decoding", "sample": "Sampling, temperature 1.0"}


def style_axes(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.xaxis.label.set_color(TEXT)
    ax.yaxis.label.set_color(TEXT)


def save(fig, name: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out_dir / name}.pdf and .png")


def method_order(methods) -> list[str]:
    known = [m for m in METHOD_STYLE if m in set(methods)]
    return known + sorted(set(methods) - set(known))


def style_for(method: str, i: int) -> dict:
    return METHOD_STYLE.get(method, {"color": "#6a4ce2", "label": method, "marker": "v"})


def seed_stats(df: pd.DataFrame, value: str, by: list[str]) -> pd.DataFrame:
    """Mean and standard deviation across training seeds."""
    g = df.groupby(by)[value]
    out = g.agg(["mean", "std", "count"]).reset_index()
    out["std"] = out["std"].fillna(0.0)
    return out


# ----------------------------------------------------------------------------- figures


def fig_task1(decode_csv: str, name: str, out_dir: Path) -> None:
    """Measured tokens per target pass (real loop) vs Leviathan et al.'s formula, for one draft.

    The formula curve uses a single alpha per mode: the mean acceptance probability over every
    position of the target's outputs (alpha_all_positions), which is the paper's definition.
    """
    from .decoding import expected_tokens_per_call

    df = pd.read_csv(decode_csv)
    df = df[df["name"] == name]
    modes = [m for m in ("greedy", "sample") if m in set(df["mode"])]
    fig, axes = plt.subplots(1, len(modes), figsize=(4.2 * len(modes), 3.4), squeeze=False)
    for ax, mode in zip(axes[0], modes):
        d = df[df["mode"] == mode].groupby("gamma", as_index=False).mean(numeric_only=True)
        alpha = float(d["alpha_all_positions"].mean())
        grid = np.linspace(d["gamma"].min(), d["gamma"].max(), 200)
        ax.plot(
            grid,
            [expected_tokens_per_call(alpha, g) for g in grid],
            color=TEXT_2,
            linewidth=1.5,
            linestyle="--",
            label=f"Formula, α = {alpha:.2f}",
            zorder=2,
        )
        ax.plot(
            d["gamma"],
            d["tokens_per_call"],
            color="#257de0",
            linewidth=2,
            marker="o",
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=1.2,
            label="Measured",
            zorder=3,
        )
        ax.set_title(MODE_TITLE[mode], fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("Draft length γ")
        ax.set_xticks(sorted(d["gamma"].unique()))
        style_axes(ax)
        ax.legend(frameon=False, fontsize=9, loc="lower right")
    axes[0][0].set_ylabel("Tokens per target pass")
    fig.tight_layout()
    save(fig, "task1_tokens_per_pass_vs_formula", out_dir)


def fig_expb(scores_csv: str, value: str, out_dir: Path) -> None:
    """Gamma sweep by method, greedy vs sampling, mean and spread across training seeds."""
    df = pd.read_csv(scores_csv)
    modes = [m for m in ("greedy", "sample") if m in set(df["mode"])]
    methods = method_order(df["method"].unique())
    ylabel = {"tokens_per_call": "Tokens per target pass", "alpha_hat": "Acceptance rate α"}[value]
    stats = seed_stats(df, value, ["method", "mode", "gamma"])
    fig, axes = plt.subplots(1, len(modes), figsize=(4.4 * len(modes), 3.5), squeeze=False, sharey=True)
    for ax, mode in zip(axes[0], modes):
        for i, m in enumerate(methods):
            s = stats[(stats["method"] == m) & (stats["mode"] == mode)].sort_values("gamma")
            if s.empty:
                continue
            st = style_for(m, i)
            ax.fill_between(
                s["gamma"],
                s["mean"] - s["std"],
                s["mean"] + s["std"],
                color=st["color"],
                alpha=0.15,
                linewidth=0,
            )
            ax.plot(
                s["gamma"],
                s["mean"],
                color=st["color"],
                linewidth=2,
                marker=st["marker"],
                markersize=6,
                markeredgecolor="white",
                markeredgewidth=1.2,
                label=st["label"],
            )
        ax.set_title(MODE_TITLE[mode], fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("Draft length γ")
        ax.set_xticks(sorted(df["gamma"].unique()))
        style_axes(ax)
    axes[0][0].set_ylabel(ylabel)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        frameon=False,
        fontsize=9,
        loc="upper center",
        ncol=len(labels),
        bbox_to_anchor=(0.5, 1.0),
    )
    n_seeds = int(stats["count"].max())
    fig.text(
        0.01,
        0.0,
        f"Line: mean over training seeds (up to {n_seeds}); band: ±1 standard deviation.",
        fontsize=8,
        color=TEXT_2,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    save(fig, f"expB_{value}_vs_gamma", out_dir)


def fig_speedup(timing_csv: str, out_dir: Path) -> None:
    """Wall-clock speedup over the target alone: measured (solid) and Leviathan et al.'s formula (dashed).

    The cost ratio c is measured once per timing run with a short micro-benchmark and varies from run to run,
    so every dashed line uses the same pooled value (the median over runs); only alpha differs between drafts.
    """
    from .decoding import expected_speedup

    df = pd.read_csv(timing_csv)
    c = float(df["cost_ratio"].median())
    df = df[df["gamma"] > 0].copy()
    df["method"] = df["method"].fillna(df["name"])
    df["predicted_pooled"] = [expected_speedup(a, int(g), c) for a, g in zip(df["alpha_hat"], df["gamma"])]
    methods = method_order(df["method"].unique())
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.axhline(1.0, color="#bdbdbd", linewidth=1)
    ax.text(df["gamma"].min(), 1.0, " target alone = 1.0", va="bottom", ha="left", fontsize=8, color=TEXT_2)
    for i, m in enumerate(methods):
        st = style_for(m, i)
        s_ = seed_stats(df[df["method"] == m], "speedup", ["gamma"]).sort_values("gamma")
        p_ = seed_stats(df[df["method"] == m], "predicted_pooled", ["gamma"]).sort_values("gamma")
        ax.plot(
            s_["gamma"],
            s_["mean"],
            color=st["color"],
            linewidth=2,
            marker=st["marker"],
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=1.2,
            label=st["label"],
        )
        ax.plot(p_["gamma"], p_["mean"], color=st["color"], linewidth=1.2, linestyle="--", alpha=0.8)
    ax.set_xlabel("Draft length γ")
    ax.set_ylabel("Speedup over target alone (×)")
    ax.set_xticks(sorted(df["gamma"].unique()))
    style_axes(ax)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title(
        f"Solid: measured. Dashed: formula with pooled cost ratio c = {c:.2f}", fontsize=9, color=TEXT_2, loc="left"
    )
    fig.tight_layout()
    save(fig, "expB_speedup_vs_gamma", out_dir)


def fig_gain(scores_csv: str, out_dir: Path) -> None:
    """Change in tokens per target pass relative to the untrained draft (%), by method, gamma and mode.

    The methods differ by about 1 % in absolute tokens per pass, which disappears on an absolute axis;
    the relative change against the shared starting point shows the ranking directly.
    """
    df = pd.read_csv(scores_csv)
    base = df[df["method"] == "untrained"].set_index(["mode", "gamma"])["tokens_per_call"]
    df = df[df["method"] != "untrained"].copy()
    df["gain_pct"] = [
        100.0 * (v / base.loc[(m, g)] - 1.0) for v, m, g in zip(df["tokens_per_call"], df["mode"], df["gamma"])
    ]
    stats = seed_stats(df, "gain_pct", ["method", "mode", "gamma"])
    modes = [m for m in ("greedy", "sample") if m in set(df["mode"])]
    methods = method_order(df["method"].unique())
    fig, axes = plt.subplots(1, len(modes), figsize=(4.4 * len(modes), 3.4), squeeze=False, sharey=True)
    for ax, mode in zip(axes[0], modes):
        ax.axhline(0.0, color="#8c8c8c", linewidth=1)
        for i, m in enumerate(methods):
            s_ = stats[(stats["method"] == m) & (stats["mode"] == mode)].sort_values("gamma")
            st = style_for(m, i)
            ax.fill_between(
                s_["gamma"], s_["mean"] - s_["std"], s_["mean"] + s_["std"], color=st["color"], alpha=0.18, linewidth=0
            )
            ax.plot(
                s_["gamma"],
                s_["mean"],
                color=st["color"],
                linewidth=2,
                marker=st["marker"],
                markersize=6,
                markeredgecolor="white",
                markeredgewidth=1.2,
                label=st["label"],
            )
        ax.set_title(MODE_TITLE[mode], fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("Draft length γ")
        ax.set_xticks(sorted(df["gamma"].unique()))
        style_axes(ax)
    axes[0][0].set_ylabel("Tokens per target pass vs untrained (%)")
    axes[0][-1].text(
        float(df["gamma"].max()), 0.08, "untrained draft = 0 ", fontsize=8, color=TEXT_2, va="bottom", ha="right"
    )
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles, labels, frameon=False, fontsize=9, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.0)
    )
    n_seeds = int(stats["count"].max())
    fig.text(
        0.01,
        0.0,
        f"Line: mean over {n_seeds} training seeds; band: ±1 standard deviation. 300 GSM8K test prompts.",
        fontsize=8,
        color=TEXT_2,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.92))
    save(fig, "expB_gain_vs_untrained", out_dir)


def table(scores_csv: str, gamma: int, out_dir: Path) -> None:
    df = pd.read_csv(scores_csv)
    df = df[df["gamma"] == gamma]
    rows = []
    for mode in ("greedy", "sample"):
        for m in method_order(df["method"].unique()):
            d = df[(df["mode"] == mode) & (df["method"] == m)]
            if d.empty:
                continue
            rows.append(
                {
                    "mode": mode,
                    "method": style_for(m, 0)["label"],
                    "seeds": len(d),
                    "alpha_mean": d["alpha_hat"].mean(),
                    "alpha_sd": d["alpha_hat"].std(ddof=1) if len(d) > 1 else 0.0,
                    "tokens_per_pass_mean": d["tokens_per_call"].mean(),
                    "tokens_per_pass_sd": d["tokens_per_call"].std(ddof=1) if len(d) > 1 else 0.0,
                }
            )
    out = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir.parent / f"summary_gamma{gamma}.csv", index=False)
    lines = [
        "| Mode | Method | Seeds | α (mean ± sd) | Tokens per target pass (mean ± sd) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['mode']} | {r['method']} | {r['seeds']} | {r['alpha_mean']:.3f} ± {r['alpha_sd']:.3f} "
            f"| {r['tokens_per_pass_mean']:.3f} ± {r['tokens_per_pass_sd']:.3f} |"
        )
    text = "\n".join(lines)
    (out_dir.parent / f"summary_gamma{gamma}.md").write_text(text + "\n")
    print(text)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("task1")
    p.add_argument("--decode", default="results/decode.csv")
    p.add_argument("--name", default="untrained")
    p = sub.add_parser("expb")
    p.add_argument("--scores", default="results/scores.csv")
    p.add_argument("--value", default="both", choices=["tokens_per_call", "alpha_hat", "both"])
    p = sub.add_parser("speedup")
    p.add_argument("--timing", default="results/timing.csv")
    p = sub.add_parser("table")
    p.add_argument("--scores", default="results/scores.csv")
    p.add_argument("--gamma", type=int, default=4)
    for p in sub.choices.values():
        p.add_argument("--out-dir", default=str(FIG_DIR))
    args = ap.parse_args(argv)
    out = Path(args.out_dir)
    if args.cmd == "task1":
        fig_task1(args.decode, args.name, out)
    elif args.cmd == "expb":
        for v in ["tokens_per_call", "alpha_hat"] if args.value == "both" else [args.value]:
            fig_expb(args.scores, v, out)
        if (pd.read_csv(args.scores)["method"] == "untrained").any():
            fig_gain(args.scores, out)
    elif args.cmd == "speedup":
        fig_speedup(args.timing, out)
    else:
        table(args.scores, args.gamma, out)


if __name__ == "__main__":
    main()
