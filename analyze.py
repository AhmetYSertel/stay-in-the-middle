#!/usr/bin/env python3
"""
analyze.py — Visualisation & table generation for UAB experimental results.

Produces:
  Figure 1  — U-shape accuracy curve (position x model x context_length)
  Figure 2  — lambda ablation heatmap (lambda x context_length, colour = accuracy gain)
  Figure 3  — Attention flatness bar chart (vanilla vs UAB 0.10)
  Figure 4  — Latency overhead horizontal bar chart
  Table  1  — NQ-RAG results: model x method, Recall@1 / F1 (LaTeX)
  Table  2  — Best lambda per context_length per model (LaTeX)

Synced with generate_notebook.py — keep both in lockstep.

Usage:
  python analyze.py --results results.jsonl --out figures/
  python analyze.py --tables_only
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# ── Matplotlib / Seaborn ───────────────────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")  # headless rendering
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from config import PALETTE

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)

# ── Sentinel values for lambda (must match experiment.py) ─────────────────────
_VANILLA = -1.0
_REORDER = -2.0

# ── Display names for LaTeX tables ───────────────────────────────────────────
_METHOD_DISPLAY = {
    "vanilla":         "Vanilla",
    "uab_0.01":        r"UAB ($\lambda$=0.01)",
    "uab_0.03":        r"UAB ($\lambda$=0.03)",
    "uab_0.05":        r"UAB ($\lambda$=0.05)",
    "uab_0.08":        r"UAB ($\lambda$=0.08)",
    "uab_0.10":        r"UAB ($\lambda$=0.10)",
    "uab_0.15":        r"UAB ($\lambda$=0.15)",
    "uab_0.20":        r"UAB ($\lambda$=0.20)",
    "context_reorder": "Ctx-Reorder",
}


# ═══════════════════════════════════════════════════════════════════════════════
#  Data Loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_results(path: str) -> pd.DataFrame:
    """Load results.jsonl into a pandas DataFrame."""
    records: List[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    if not records:
        raise ValueError(f"No valid records found in {path}")

    df = pd.DataFrame(records)
    df["method"] = df["lambda_val"].apply(_lambda_to_method)
    df["model_short"] = df["model"].apply(lambda m: m.split("/")[-1])

    for col in [
        "accuracy", "f1", "attention_flatness", "latency_ms",
        "memory_mb", "needle_position", "lambda_val", "context_length",
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def _lambda_to_method(lv: float) -> str:
    if lv == _VANILLA:
        return "vanilla"
    if lv == _REORDER:
        return "context_reorder"
    return f"uab_{lv:.2f}"


def _best_uab_lambda(df: pd.DataFrame, model: str, ctx_len: int) -> float:
    """Return the UAB lambda with highest mean accuracy for a given model x ctx_len."""
    sub = df[
        (df["model"] == model)
        & (df["context_length"] == ctx_len)
        & (df["lambda_val"] >= 0)
    ]
    if sub.empty:
        return 0.10  # sensible default in the effective range
    return sub.groupby("lambda_val")["accuracy"].mean().idxmax()


# ═══════════════════════════════════════════════════════════════════════════════
#  Figure 1 — U-Shape Accuracy Curve
# ═══════════════════════════════════════════════════════════════════════════════

def plot_u_shape_curve(
    df: pd.DataFrame, out_dir: Path, task: str = "needle",
) -> None:
    """
    Figure 1: x=needle_position, y=accuracy, lines=method.
    Subplot grid: rows=models, cols=context_lengths.
    Shows vanilla, best-UAB, and context_reorder.
    """
    data = df[df["task"] == task].copy()
    if data.empty:
        print(f"[Figure 1] No data for task='{task}'. Skipping.")
        return

    models = sorted(data["model"].unique())
    ctx_lens = sorted(data["context_length"].unique())
    nrows, ncols = len(models), len(ctx_lens)

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(3.5 * ncols, 3.0 * nrows),
        sharey=False, sharex=True, squeeze=False,
    )
    fig.suptitle("Needle-in-Haystack Accuracy vs. Position", fontsize=14, y=1.01)

    for r, model in enumerate(models):
        for c, ctx_len in enumerate(ctx_lens):
            ax = axes[r][c]
            sub = data[
                (data["model"] == model) & (data["context_length"] == ctx_len)
            ]

            best_lv = _best_uab_lambda(df, model, ctx_len)
            plot_methods = [
                ("vanilla", _VANILLA),
                (f"uab_{best_lv:.2f}", best_lv),
                ("context_reorder", _REORDER),
            ]

            for method_label, lv in plot_methods:
                msub = sub[sub["lambda_val"] == lv]
                if msub.empty:
                    continue
                grouped = (
                    msub.groupby("needle_position")["accuracy"]
                    .agg(["mean", "sem"])
                    .sort_index()
                )
                color = PALETTE.get(method_label, "#888888")
                ax.plot(
                    grouped.index, grouped["mean"],
                    label=method_label, color=color, marker="o", markersize=3,
                    linewidth=1.5,
                )
                ax.fill_between(
                    grouped.index,
                    grouped["mean"] - grouped["sem"],
                    grouped["mean"] + grouped["sem"],
                    alpha=0.15, color=color,
                )

            ax.set_title(
                f"{model.split('/')[-1]}\n{ctx_len // 1024}K tokens",
                fontsize=8,
            )
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.05)
            ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
            ax.xaxis.set_major_locator(mticker.MultipleLocator(0.2))

            if c == 0:
                ax.set_ylabel("Accuracy")
            if r == nrows - 1:
                ax.set_xlabel("Needle position")

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=3,
        bbox_to_anchor=(0.5, -0.04), frameon=True,
    )
    fig.tight_layout()
    out_path = out_dir / "figure1_u_shape_curve.pdf"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    fig.savefig(str(out_path).replace(".pdf", ".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"[Figure 1] Saved to {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  Figure 2 — Lambda Ablation Heatmap
# ═══════════════════════════════════════════════════════════════════════════════

def plot_lambda_heatmap(
    df: pd.DataFrame, out_dir: Path, task: str = "needle",
) -> None:
    """
    Figure 2: x=lambda, y=context_length, colour=accuracy gain over vanilla.
    """
    data = df[(df["task"] == task) & (df["lambda_val"] >= 0)].copy()
    if data.empty:
        print("[Figure 2] No UAB data for heatmap. Skipping.")
        return

    models = sorted(data["model"].unique())
    fig, axes = plt.subplots(
        1, len(models), figsize=(5 * len(models), 4), squeeze=False,
    )
    fig.suptitle("UAB lambda Ablation: Accuracy Gain over Vanilla", fontsize=13)

    for col_idx, model in enumerate(models):
        ax = axes[0][col_idx]
        msub = data[data["model"] == model]

        vanilla = (
            df[
                (df["task"] == task)
                & (df["model"] == model)
                & (df["lambda_val"] == _VANILLA)
            ]
            .groupby("context_length")["accuracy"]
            .mean()
            .to_dict()
        )

        pivot_data: Dict[Tuple, float] = {}
        for (lv, ctx), grp in msub.groupby(["lambda_val", "context_length"]):
            uab_mean = grp["accuracy"].mean()
            baseline = vanilla.get(ctx, np.nan)
            pivot_data[(ctx, lv)] = (
                uab_mean - baseline if not math.isnan(baseline) else np.nan
            )

        ctx_lens = sorted(msub["context_length"].unique())
        lambda_vals = sorted(msub["lambda_val"].unique())

        matrix = np.full((len(ctx_lens), len(lambda_vals)), np.nan)
        for i, ctx in enumerate(ctx_lens):
            for j, lv in enumerate(lambda_vals):
                matrix[i, j] = pivot_data.get((ctx, lv), np.nan)

        ctx_labels = [f"{c // 1024}K" for c in ctx_lens]
        lv_labels = [f"{lv:.2f}" for lv in lambda_vals]

        sns.heatmap(
            matrix, ax=ax, xticklabels=lv_labels, yticklabels=ctx_labels,
            cmap="RdYlGn", center=0, vmin=-0.10, vmax=0.25,
            annot=True, fmt=".2f", linewidths=0.3,
            cbar_kws={"label": "Accuracy gain"},
        )
        ax.set_title(model.split("/")[-1], fontsize=9)
        ax.set_xlabel("lambda")
        ax.set_ylabel("Context length")

    fig.tight_layout()
    out_path = out_dir / "figure2_lambda_heatmap.pdf"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    fig.savefig(str(out_path).replace(".pdf", ".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"[Figure 2] Saved to {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  Figure 3 — Attention Flatness
# ═══════════════════════════════════════════════════════════════════════════════

def plot_attention_flatness(df: pd.DataFrame, out_dir: Path) -> None:
    """
    Figure 3: Grouped bar chart — vanilla vs UAB lambda=0.10 attention flatness.
    """
    models = sorted(df["model"].unique())
    ctx_lens = sorted(df["context_length"].unique())

    fig, axes = plt.subplots(
        1, len(models), figsize=(5.5 * len(models), 4), squeeze=False,
    )
    fig.suptitle(
        "Attention Flatness: Vanilla vs UAB (lambda=0.10)", fontsize=12,
    )

    bar_width = 0.35
    x = np.arange(len(ctx_lens))

    for col_idx, model in enumerate(models):
        ax = axes[0][col_idx]
        for offset, (method, lv) in enumerate(
            [("vanilla", _VANILLA), ("uab_0.10", 0.10)]
        ):
            sub = df[(df["model"] == model) & (df["lambda_val"] == lv)]
            means, errors = [], []
            for ctx in ctx_lens:
                vals = sub[sub["context_length"] == ctx][
                    "attention_flatness"
                ].dropna()
                means.append(vals.mean() if len(vals) > 0 else np.nan)
                errors.append(vals.sem() if len(vals) > 0 else 0.0)

            ax.bar(
                x + offset * bar_width, means, bar_width,
                label=method, color=PALETTE.get(method, "#888"),
                alpha=0.85, yerr=errors, capsize=3,
            )

        ax.set_xticks(x + bar_width / 2)
        ax.set_xticklabels([f"{c // 1024}K" for c in ctx_lens], fontsize=8)
        ax.set_title(model.split("/")[-1], fontsize=9)
        if col_idx == 0:
            ax.set_ylabel("1 - Gini  (more uniform)")
        ax.set_ylim(0, 1.1)
        ax.axhline(1.0, ls="--", color="gray", lw=0.7, label="Perfect uniform")
        ax.legend(fontsize=8)

    fig.tight_layout()
    out_path = out_dir / "figure3_attention_flatness.pdf"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    fig.savefig(str(out_path).replace(".pdf", ".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"[Figure 3] Saved to {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  Figure 4 — Latency Overhead
# ═══════════════════════════════════════════════════════════════════════════════

def plot_latency_overhead(results_dir: Path, out_dir: Path) -> None:
    """
    Figure 4: Horizontal bar chart comparing vanilla vs UAB latency.
    """
    lat_path = results_dir / "latency_results.json"
    if not lat_path.exists():
        print(f"[Figure 4] {lat_path} not found. Skipping.")
        return

    with open(lat_path) as f:
        lat_data = json.load(f)

    df_lat = pd.DataFrame(lat_data)
    if df_lat.empty:
        print("[Figure 4] Empty latency data. Skipping.")
        return

    models = sorted(df_lat["model"].unique())
    ctx_lens = sorted(df_lat["context_length"].unique())

    fig, axes = plt.subplots(
        1, len(models), figsize=(5.5 * len(models), 4), squeeze=False,
    )
    fig.suptitle(
        "Inference Latency: Vanilla vs. UAB (lambda=0.10)", fontsize=12,
    )

    bar_height = 0.35
    y = np.arange(len(ctx_lens))

    for col_idx, model in enumerate(models):
        ax = axes[0][col_idx]
        msub = df_lat[df_lat["model"] == model]

        for offset, method in enumerate(["vanilla", "uab_0.10"]):
            vals = []
            for ctx in ctx_lens:
                row = msub[
                    (msub["context_length"] == ctx) & (msub["method"] == method)
                ]
                vals.append(
                    row["latency_ms"].mean() if not row.empty else np.nan
                )

            ax.barh(
                y + offset * bar_height, vals, bar_height,
                label=method, color=PALETTE.get(method, "#888"), alpha=0.85,
            )

        ax.set_title(model.split("/")[-1], fontsize=9)
        ax.set_yticks(y + bar_height / 2)
        ax.set_yticklabels(
            [f"{c // 1024}K tokens" for c in ctx_lens], fontsize=8,
        )
        ax.set_xlabel("Latency (ms)")
        ax.legend(fontsize=8)
        ax.invert_yaxis()

    fig.tight_layout()
    out_path = out_dir / "figure4_latency_overhead.pdf"
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    fig.savefig(str(out_path).replace(".pdf", ".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"[Figure 4] Saved to {out_path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  Table 1 — NQ-RAG Results (LaTeX)
# ═══════════════════════════════════════════════════════════════════════════════

def generate_nq_rag_table(df: pd.DataFrame, out_dir: Path) -> None:
    """Table 1 — NQ-RAG results. Auto-detects available methods from data."""
    data = df[df["task"] == "nq_rag"].copy()
    if data.empty:
        print("[Table 1] No NQ-RAG data. Skipping.")
        return

    models = sorted(data["model"].unique())
    # Auto-detect available methods
    methods = [
        m
        for m in (
            ["vanilla"]
            + [
                f"uab_{lv:.2f}"
                for lv in sorted(
                    data[data["lambda_val"] > 0]["lambda_val"].unique()
                )
            ]
            + ["context_reorder"]
        )
        if m in data["method"].values
    ]

    rows: List[dict] = []
    for method in methods:
        row = {"Method": _METHOD_DISPLAY.get(method, method)}
        for model in models:
            sub = data[(data["method"] == method) & (data["model"] == model)]
            r1 = sub["accuracy"].mean() if not sub.empty else float("nan")
            f1 = sub["f1"].mean() if not sub.empty else float("nan")
            short = model.split("/")[-1]
            row[f"{short}_R1"] = r1
            row[f"{short}_F1"] = f1
        rows.append(row)

    model_shorts = [m.split("/")[-1] for m in models]
    col_spec = "l" + "cc" * len(models)

    header_top = " & ".join(
        [r"\multicolumn{2}{c}{" + s + "}" for s in model_shorts]
    )
    header_sub = " & ".join(["Recall@1 & F1"] * len(models))

    lines: List[str] = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{NQ-RAG evaluation results. Best result per column in \textbf{bold}.}",
        r"\label{tab:nq_rag}",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        rf"Method & {header_top} \\",
        rf" & {header_sub} \\",
        r"\midrule",
    ]

    max_r1 = {
        s: max(
            (
                r[f"{s}_R1"]
                for r in rows
                if not math.isnan(r.get(f"{s}_R1", float("nan")))
            ),
            default=0,
        )
        for s in model_shorts
    }
    max_f1 = {
        s: max(
            (
                r[f"{s}_F1"]
                for r in rows
                if not math.isnan(r.get(f"{s}_F1", float("nan")))
            ),
            default=0,
        )
        for s in model_shorts
    }

    for row in rows:
        cells = [row["Method"]]
        for s in model_shorts:
            r1 = row.get(f"{s}_R1", float("nan"))
            f1 = row.get(f"{s}_F1", float("nan"))
            r1_str = _fmt_cell(
                r1, bold=(not math.isnan(r1) and abs(r1 - max_r1[s]) < 1e-4)
            )
            f1_str = _fmt_cell(
                f1, bold=(not math.isnan(f1) and abs(f1 - max_f1[s]) < 1e-4)
            )
            cells += [r1_str, f1_str]
        lines.append(" & ".join(cells) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    out_path = out_dir / "table1_nq_rag.tex"
    out_path.write_text("\n".join(lines) + "\n")
    print(f"[Table 1] Saved to {out_path}")
    print("\n".join(lines))


# ═══════════════════════════════════════════════════════════════════════════════
#  Table 2 — Best Lambda per Context Length per Model (LaTeX)
# ═══════════════════════════════════════════════════════════════════════════════

def generate_lambda_ablation_table(df: pd.DataFrame, out_dir: Path) -> None:
    """Table 2 — Best UAB lambda per (model x context_length)."""
    data = df[(df["task"] == "needle") & (df["lambda_val"] >= 0)].copy()
    if data.empty:
        print("[Table 2] No NIH data for lambda ablation. Skipping.")
        return

    models = sorted(data["model"].unique())
    ctx_lens = sorted(data["context_length"].unique())

    col_spec = "l" + "c" * len(ctx_lens)
    ctx_hdrs = " & ".join(f"{c // 1024}K" for c in ctx_lens)

    lines: List[str] = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\caption{Best UAB $\lambda$ per model and context length "
        r"(NIH task, mean accuracy $\pm$ s.e.). "
        r"$\lambda$ in parentheses.}",
        r"\label{tab:lambda_ablation}",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        rf"Model & {ctx_hdrs} \\",
        r"\midrule",
    ]

    for model in models:
        row_cells = [model.split("/")[-1]]
        for ctx in ctx_lens:
            sub = data[
                (data["model"] == model) & (data["context_length"] == ctx)
            ]
            if sub.empty:
                row_cells.append("---")
                continue
            agg = sub.groupby("lambda_val")["accuracy"].agg(["mean", "sem"])
            best_lv = agg["mean"].idxmax()
            best_m = agg.loc[best_lv, "mean"]
            best_se = agg.loc[best_lv, "sem"]
            row_cells.append(
                rf"${best_m:.2f}_{{\pm{best_se:.2f}}}$ ($\lambda$={best_lv:.2f})"
            )
        lines.append(" & ".join(row_cells) + r" \\")

    # Vanilla baseline row
    vanilla_data = df[
        (df["task"] == "needle") & (df["lambda_val"] == _VANILLA)
    ].copy()
    if not vanilla_data.empty:
        row_cells = ["Vanilla (baseline)"]
        for ctx in ctx_lens:
            sub = vanilla_data[vanilla_data["context_length"] == ctx]
            if sub.empty:
                row_cells.append("---")
                continue
            m = sub["accuracy"].mean()
            se = sub["accuracy"].sem()
            row_cells.append(rf"${m:.2f}_{{\pm{se:.2f}}}$ (---)")
        lines.append(" & ".join(row_cells) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    out_path = out_dir / "table2_lambda_ablation.tex"
    out_path.write_text("\n".join(lines) + "\n")
    print(f"[Table 2] Saved to {out_path}")
    print("\n".join(lines))


# ═══════════════════════════════════════════════════════════════════════════════
#  Summary
# ═══════════════════════════════════════════════════════════════════════════════

def print_summary_stats(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("  QUICK SUMMARY")
    print("=" * 60)

    for task in ["needle", "multi_needle", "nq_rag"]:
        sub = df[df["task"] == task]
        if sub.empty:
            continue
        print(f"\nTask: {task}")
        pivot = (
            sub.groupby(["model_short", "method"])["accuracy"]
            .mean()
            .unstack(fill_value=float("nan"))
        )
        print(pivot.to_string(float_format=lambda x: f"{x:.3f}"))

    print()


def _fmt_cell(val: float, bold: bool = False, digits: int = 3) -> str:
    if math.isnan(val):
        return "---"
    s = f"{val:.{digits}f}"
    return rf"\textbf{{{s}}}" if bold else s


# ═══════════════════════════════════════════════════════════════════════════════
#  CLI
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate figures and tables from UAB experiment results.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--results", default="results.jsonl")
    parser.add_argument("--out", default="figures", help="Figures output dir")
    parser.add_argument("--tables", default="tables", help="Tables output dir")
    parser.add_argument(
        "--task", default="needle",
        choices=["needle", "multi_needle", "nq_rag"],
        help="Primary task for Figures 1 & 2",
    )
    parser.add_argument("--figures_only", action="store_true")
    parser.add_argument("--tables_only", action="store_true")
    parser.add_argument("--no_latency", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out)
    tables_dir = Path(args.tables)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    df = load_results(args.results)
    print(f"Loaded {len(df):,} trial records.")
    print_summary_stats(df)

    if not args.tables_only:
        plot_u_shape_curve(df, out_dir, task=args.task)
        plot_lambda_heatmap(df, out_dir, task=args.task)
        plot_attention_flatness(df, out_dir)
        if not args.no_latency:
            results_dir = Path(args.results).parent
            plot_latency_overhead(results_dir, out_dir)

    if not args.figures_only:
        generate_nq_rag_table(df, tables_dir)
        generate_lambda_ablation_table(df, tables_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
