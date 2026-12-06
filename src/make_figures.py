"""Generate all 10 grayscale 300-DPI matplotlib figures from results CSV/JSON files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from nltk.tree import Tree

from src.cky import ParseResult, cky_parse
from src.cnf import is_preterminal
from src.evalb import strip_for_evalb

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "text.color": "black",
        "axes.labelcolor": "black",
        "axes.edgecolor": "black",
        "xtick.color": "black",
        "ytick.color": "black",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
    }
)


def _plot_len_hist(results_dir: Path, figures_dir: Path) -> None:
    df = pd.read_csv(results_dir / "length_histogram.csv")
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    df_plot = df[df["length"] <= 80]
    ax.bar(
        df_plot["length"],
        df_plot["count"],
        width=0.8,
        color="0.65",
        edgecolor="black",
        linewidth=0.5,
        label="Sentence count",
    )
    ax.axvline(15, color="black", linestyle="--", linewidth=1.4, label="Regime cap: 15 tokens")
    ax.axvline(25, color="0.25", linestyle="-.", linewidth=1.6, label="Regime cap: 25 tokens")
    ax.set_xlabel("Sentence Length (tokens, after -NONE- removal)")
    ax.set_ylabel("Number of Sentences")
    ax.set_title("WSJ Treebank Sentence Length Distribution (lengths <= 80)")
    ax.grid(axis="y", linestyle=":", color="0.75")
    ax.legend(frameon=True, edgecolor="black", facecolor="white")
    fig.savefig(figures_dir / "fig_len_hist.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_markov_ablation(results_dir: Path, figures_dir: Path) -> None:
    df_h = pd.read_csv(results_dir / "markov_horizontal_ablation.csv")
    df_v = pd.read_csv(results_dir / "markov_vertical_ablation.csv")

    # Order h cleanly: 0, 1, 2, inf
    order_map = {"0": 0, "1": 1, "2": 2, "inf": 3}
    df_h["order_idx"] = df_h["h"].astype(str).map(order_map)
    df_h = df_h.sort_values("order_idx")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))

    x = np.arange(len(df_h))
    labels = [f"h={v}" for v in df_h["h"].astype(str)]
    ax1.plot(x, df_h["f1_le25"], marker="o", linestyle="-", color="black", linewidth=1.8, label="F1 (<=25)")
    ax1.plot(x, df_h["f1_le15"], marker="s", linestyle="--", color="0.35", linewidth=1.6, label="F1 (<=15)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_xlabel("Horizontal Markov Order (v=1)")
    ax1.set_ylabel("Labeled F1 (%)")
    ax1.set_title("Horizontal Markovization Ablation")
    ax1.grid(True, linestyle=":", color="0.75")

    ax1_r = ax1.twinx()
    ax1_r.plot(
        x,
        df_h["num_total_rules"] / 1000.0,
        marker="^",
        linestyle=":",
        color="0.45",
        linewidth=1.5,
        label="Rules (k)",
    )
    ax1_r.set_ylabel("Total Grammar Rules (thousands)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="best", frameon=True, edgecolor="black", facecolor="white")

    # Right panel: Vertical Markovization
    xv = np.arange(len(df_v))
    v_labels = [f"v={int(r['v'])}, h={r['h']}" for _, r in df_v.iterrows()]
    w = 0.35
    ax2.bar(
        xv - w / 2,
        df_v["f1_le15"],
        width=w,
        color="0.75",
        edgecolor="black",
        hatch="//",
        label="F1 (<=15)",
    )
    ax2.bar(
        xv + w / 2,
        df_v["f1_le25"],
        width=w,
        color="0.35",
        edgecolor="black",
        hatch="",
        label="F1 (<=25)",
    )
    ax2.set_xticks(xv)
    ax2.set_xticklabels(v_labels, rotation=12)
    ax2.set_ylim(60, 90)
    ax2.set_ylabel("Labeled F1 (%)")
    ax2.set_title("Vertical Markovization (v=1 vs v=2)")
    ax2.grid(axis="y", linestyle=":", color="0.75")
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=2,
        frameon=True,
        edgecolor="black",
        facecolor="white",
    )

    fig.tight_layout()
    fig.savefig(figures_dir / "fig_markov_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_unk_ablation(results_dir: Path, figures_dir: Path) -> None:
    df = pd.read_csv(results_dir / "unk_ablation.csv").sort_values("k")
    x = np.arange(len(df))
    k_labels = [f"k={int(k)}" for k in df["k"]]

    fig, ax1 = plt.subplots(figsize=(7.0, 4.2))
    ax1.plot(x, df["f1_le25"], marker="o", linestyle="-", color="black", linewidth=1.8, label="Dev F1 (<=25)")
    ax1.plot(x, df["f1_le15"], marker="s", linestyle="--", color="0.35", linewidth=1.6, label="Dev F1 (<=15)")
    ax1.plot(x, df["coverage_le25"], marker="^", linestyle=":", color="0.5", linewidth=1.6, label="Coverage % (<=25)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(k_labels)
    ax1.set_xlabel("UNK Frequency Threshold k (freq < k mapped to signature)")
    ax1.set_ylabel("Score / Coverage (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title("Effect of UNK Threshold k on Dev F1 and Coverage")
    ax1.grid(True, linestyle=":", color="0.75")
    ax1.legend(loc="lower right", frameon=True, edgecolor="black", facecolor="white")
    fig.savefig(figures_dir / "fig_unk_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_learning_curve(results_dir: Path, figures_dir: Path) -> None:
    df = pd.read_csv(results_dir / "learning_curve.csv").sort_values("train_fraction_pct")
    x = df["train_fraction_pct"]

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.plot(x, df["f1_le25"], marker="o", linestyle="-", color="black", linewidth=1.8, label="Test F1 (<=25)")
    ax.plot(x, df["f1_le15"], marker="s", linestyle="--", color="0.35", linewidth=1.6, label="Test F1 (<=15)")
    ax.plot(x, df["coverage_le25"], marker="^", linestyle="-.", color="0.55", linewidth=1.5, label="Coverage % (<=25)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(v)}%" for v in x])
    ax.set_xlabel("Training Set Fraction")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("PCFG Learning Curve on Held-Out Test Set")
    ax.grid(True, linestyle=":", color="0.75")
    ax.legend(loc="lower right", frameon=True, edgecolor="black", facecolor="white")
    fig.savefig(figures_dir / "fig_learning_curve.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_runtime_vs_length(results_dir: Path, figures_dir: Path) -> None:
    df = pd.read_csv(results_dir / "runtime_vs_length.csv")
    with open(results_dir / "runtime_fit.json", encoding="utf-8") as f:
        fit = json.load(f)

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    ax.errorbar(
        df["length"],
        df["mean_time_ms"],
        yerr=df["std_time_ms"],
        fmt="o",
        color="black",
        ecolor="0.55",
        capsize=3,
        markersize=5,
        label="Observed mean +/- std (ms)",
    )
    ax.plot(
        df["length"],
        df["cubic_fit_ms"],
        linestyle="--",
        color="0.2",
        linewidth=1.8,
        label=f"Cubic fit (R^2 = {fit['r2_cubic']:.4f})",
    )
    ax.set_xlabel("Sentence Length n (tokens)")
    ax.set_ylabel("CKY Parse Time per Sentence (ms)")
    ax.set_title("CKY Runtime vs Sentence Length (Lengths 5..25)")
    ax.grid(True, linestyle=":", color="0.75")
    ax.legend(loc="upper left", frameon=True, edgecolor="black", facecolor="white")
    fig.savefig(figures_dir / "fig_runtime_vs_length.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_per_label_f1(results_dir: Path, figures_dir: Path) -> None:
    df = pd.read_csv(results_dir / "per_label_f1.csv")
    df_test = df[df["split"] == "test_best"].copy()
    if df_test.empty:
        df_test = df.copy()
    x = np.arange(len(df_test))
    w = 0.26

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.bar(x - w, df_test["precision"], width=w, color="0.82", edgecolor="black", hatch="//", label="Precision")
    ax.bar(x, df_test["recall"], width=w, color="0.55", edgecolor="black", hatch="..", label="Recall")
    ax.bar(x + w, df_test["f1"], width=w, color="0.22", edgecolor="black", hatch="", label="F1")

    ax.set_xticks(x)
    ax.set_xticklabels(df_test["label"])
    ax.set_xlabel("Constituent Label (Top 10 Most Frequent)")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Per-Label Precision, Recall, and F1 on Test Set (<=25 tokens)")
    ax.grid(axis="y", linestyle=":", color="0.75")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=3,
        frameon=True,
        edgecolor="black",
        facecolor="white",
    )
    fig.savefig(figures_dir / "fig_per_label_f1.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_pp_confusion(results_dir: Path, figures_dir: Path) -> None:
    df = pd.read_csv(results_dir / "pp_confusion.csv")
    mat = np.array(
        [
            [int(df.iloc[0]["pred_NP"]), int(df.iloc[0]["pred_VP"])],
            [int(df.iloc[1]["pred_NP"]), int(df.iloc[1]["pred_VP"])],
        ]
    )
    total = mat.sum()

    fig, ax = plt.subplots(figsize=(5.0, 4.4))
    im = ax.imshow(mat, cmap="Greys", vmin=0, vmax=max(1, mat.max() * 1.15))
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Predicted NP (Low)", "Predicted VP (High)"])
    ax.set_yticklabels(["Gold NP (Low)", "Gold VP (High)"])
    ax.set_title("PP Attachment Confusion Matrix (Test <=25)")

    thresh = mat.max() * 0.55
    for i in range(2):
        for j in range(2):
            cnt = mat[i, j]
            pct = 100.0 * cnt / total if total > 0 else 0.0
            color = "white" if cnt > thresh else "black"
            ax.text(
                j,
                i,
                f"{cnt}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=12,
                fontweight="bold",
            )

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Count")
    fig.tight_layout()
    fig.savefig(figures_dir / "fig_pp_confusion.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_pp_by_preposition(results_dir: Path, figures_dir: Path) -> None:
    df = pd.read_csv(results_dir / "pp_by_preposition.csv")
    df_sum = pd.read_csv(results_dir / "pp_summary.csv").set_index("metric")["value"]
    low_base = float(df_sum["baseline_always_low_np_acc_pct"])
    high_base = float(df_sum["baseline_always_high_vp_acc_pct"])

    df_plot = df[df["matched_np_vp"] > 0].copy()
    x = np.arange(len(df_plot))

    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    bars = ax.bar(
        x,
        df_plot["accuracy_pct"],
        width=0.62,
        color="0.55",
        edgecolor="black",
        hatch="///",
        label="PCFG attachment accuracy",
    )
    ax.axhline(low_base, color="black", linestyle="--", linewidth=1.4, label=f"Always-NP baseline ({low_base:.1f}%)")
    ax.axhline(high_base, color="0.35", linestyle="-.", linewidth=1.4, label=f"Always-VP baseline ({high_base:.1f}%)")

    for bar, (_, row) in zip(bars, df_plot.iterrows()):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 1.5,
            f"n={int(row['matched_np_vp'])}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(df_plot["preposition"])
    ax.set_xlabel("Head Preposition")
    ax.set_ylabel("Attachment Accuracy (%)")
    ax.set_ylim(0, 115)
    ax.set_title("PP Attachment Accuracy by Head Preposition")
    ax.grid(axis="y", linestyle=":", color="0.75")
    ax.legend(loc="lower right", frameon=True, edgecolor="black", facecolor="white", framealpha=0.95)
    fig.savefig(figures_dir / "fig_pp_by_preposition.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _extract_winning_cells(parse_res: ParseResult, n: int) -> Dict[Tuple[int, int], str]:
    """Trace backpointers from best_root at (0, n) to map winning (i, j) -> symbol."""
    winning: Dict[Tuple[int, int], str] = {}
    if parse_res.best_root is None:
        return winning

    def _trace(i: int, j: int, sym: str) -> None:
        winning[(i, j)] = sym
        _, bp = parse_res.chart[(i, j)][sym]
        if bp[0] == "BIN":
            _, k, b_sym, c_sym = bp
            _trace(i, int(k), str(b_sym))
            _trace(int(k), j, str(c_sym))

    _trace(0, n, parse_res.best_root)
    return winning


def _wrap_symbol(sym: str, max_len: int = 12) -> str:
    """Wrap long CNF symbol cleanly onto 2 lines inside cell boundaries."""
    if len(sym) <= max_len:
        return sym
    if "|<" in sym:
        head, tail = sym.split("|<", 1)
        tail = "|<" + tail
        if len(tail) > max_len + 2:
            tail = tail[: max_len - 1] + "...>"
        return f"{head}\n{tail}"
    return f"{sym[:max_len]}\n{sym[max_len:max_len*2]}"


def plot_cky_chart(
    tokens: List[str],
    parse_res: ParseResult,
    output_path: Path,
) -> None:
    """Draw a clean grayscale triangular CKY chart showing the single best entry per cell."""
    n = len(tokens)
    winning_cells = _extract_winning_cells(parse_res, n)

    fig, ax = plt.subplots(figsize=(max(10.0, n * 1.65), max(7.5, n * 1.12)))
    ax.set_xlim(-0.15, n + 0.15)
    ax.set_ylim(-0.9, n + 0.25)
    ax.axis("off")

    for i in range(n):
        for j in range(i + 1, n + 1):
            length = j - i
            x_center = (i + j) / 2.0 - 0.5
            y_bottom = length - 1.0
            is_win = (i, j) in winning_cells

            rect = patches.Rectangle(
                (x_center, y_bottom),
                1.0,
                1.0,
                linewidth=2.0 if is_win else 0.8,
                edgecolor="black",
                facecolor="0.86" if is_win else "white",
            )
            ax.add_patch(rect)

            cell = parse_res.chart.get((i, j), {})
            if is_win and winning_cells[(i, j)] in cell:
                sym = winning_cells[(i, j)]
                lp = cell[sym][0]
                label_txt = f"{_wrap_symbol(sym)}\n({lp:.1f})"
            elif cell:
                sym, (lp, _) = max(cell.items(), key=lambda kv: kv[1][0])
                label_txt = f"{_wrap_symbol(sym)}\n({lp:.1f})"
            else:
                label_txt = "-"

            ax.text(
                x_center + 0.5,
                y_bottom + 0.5,
                f"({i},{j})\n{label_txt}",
                ha="center",
                va="center",
                fontsize=8.2,
                fontweight="bold" if is_win else "normal",
                color="black",
                clip_on=True,
            )

    for i, tok in enumerate(tokens):
        ax.text(
            i + 0.5,
            -0.38,
            f"[{i}] {tok}",
            ha="center",
            va="center",
            fontsize=10.5,
            fontweight="bold",
        )

    ax.set_title(
        f"CKY Chart (shaded = Viterbi path, single best symbol per cell, log P = {parse_res.log_prob:.2f})",
        fontsize=12.5,
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _draw_single_tree(ax: plt.Axes, tree: Tree, title: str) -> None:
    """Draw a constituency tree on matplotlib Axes using pure black/gray styling."""
    coords: Dict[int, Tuple[float, float]] = {}
    leaf_x = 0.0

    def _layout(node: Tree, depth: int) -> Tuple[float, float]:
        nonlocal leaf_x
        if is_preterminal(node):
            x = leaf_x
            leaf_x += 1.0
            coords[id(node)] = (x, float(-depth))
            return x, x
        xs = [_layout(c, depth + 1) for c in node if isinstance(c, Tree)]
        cx = 0.5 * (xs[0][0] + xs[-1][1])
        coords[id(node)] = (cx, float(-depth))
        return xs[0][0], xs[-1][1]

    _layout(tree, 0)
    max_depth = max(-y for _, y in coords.values())
    max_x = max(x for x, _ in coords.values())

    def _draw_edges(node: Tree) -> None:
        px, py = coords[id(node)]
        if is_preterminal(node):
            # Leaf word below preterminal
            ax.plot([px, px], [py, py - 0.75], color="0.45", linewidth=1.0, linestyle=":")
            ax.text(
                px,
                py - 0.9,
                node[0],
                ha="center",
                va="top",
                fontsize=10.5,
                fontstyle="italic",
                color="black",
            )
            return
        for c in node:
            if isinstance(c, Tree):
                cx, cy = coords[id(c)]
                ax.plot([px, cx], [py, cy], color="black", linewidth=1.0)
                _draw_edges(c)

    _draw_edges(tree)

    def _draw_nodes(node: Tree) -> None:
        x, y = coords[id(node)]
        is_pp = node.label() == "PP"
        ax.text(
            x,
            y,
            node.label(),
            ha="center",
            va="center",
            fontsize=10.0,
            fontweight="bold" if is_pp else "normal",
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor="0.82" if is_pp else "white",
                edgecolor="black",
                linewidth=1.5 if is_pp else 0.9,
            ),
        )
        if not is_preterminal(node):
            for c in node:
                if isinstance(c, Tree):
                    _draw_nodes(c)

    _draw_nodes(tree)
    ax.set_xlim(-0.7, max_x + 0.7)
    ax.set_ylim(-max_depth - 1.6, 0.7)
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.axis("off")


def plot_parse_tree_comparison(
    gold_tree: Tree,
    pred_tree: Tree,
    output_path: Path,
) -> None:
    """Plot a gold vs predicted constituency tree comparison in pure grayscale."""
    g_disp = strip_for_evalb(gold_tree) or gold_tree
    p_disp = strip_for_evalb(pred_tree) or pred_tree
    n_tok = len(g_disp.leaves())

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(max(7.2, n_tok * 0.78), 8.2))
    _draw_single_tree(ax1, g_disp, "Gold Parse Tree (PP shaded in gray)")
    _draw_single_tree(ax2, p_disp, "Predicted CKY Parse Tree (PP shaded in gray)")
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(
    results_dir: Path,
    figures_dir: Path,
    worked_tokens: List[str],
    worked_parse: ParseResult,
    example_gold: Tree,
    example_pred: Tree,
) -> None:
    """Generate all 10 required grayscale PNG figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    _plot_len_hist(results_dir, figures_dir)
    _plot_markov_ablation(results_dir, figures_dir)
    _plot_unk_ablation(results_dir, figures_dir)
    _plot_learning_curve(results_dir, figures_dir)
    _plot_runtime_vs_length(results_dir, figures_dir)
    _plot_per_label_f1(results_dir, figures_dir)
    _plot_pp_confusion(results_dir, figures_dir)
    _plot_pp_by_preposition(results_dir, figures_dir)
    plot_cky_chart(worked_tokens, worked_parse, figures_dir / "fig_cky_chart.png")
    plot_parse_tree_comparison(
        example_gold, example_pred, figures_dir / "fig_parse_tree_example.png"
    )
