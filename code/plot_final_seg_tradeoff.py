#!/usr/bin/env python
"""Plot paired SSIM and inpainted-region SegDice changes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def case_values(path: Path, key: str) -> dict[str, float]:
    payload = json.loads(path.read_text())
    return {str(row["case"]): float(row[key]) for row in payload["cases"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control-image", type=Path, required=True)
    parser.add_argument("--seg-image", type=Path, required=True)
    parser.add_argument("--control-dice", type=Path, required=True)
    parser.add_argument("--seg-dice", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument(
        "--selected",
        nargs="*",
        default=["BraTS-GLI-00823-000", "BraTS-GLI-00048-000"],
    )
    args = parser.parse_args()
    for path in (args.out, args.summary):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")

    control_ssim = case_values(args.control_image, "ssim")
    seg_ssim = case_values(args.seg_image, "ssim")
    healthy = case_values(args.control_image, "healthy_voxels")
    control_dice = case_values(args.control_dice, "seg_dice_void_32_macro_fg")
    seg_dice = case_values(args.seg_dice, "seg_dice_void_32_macro_fg")
    case_sets = [set(x) for x in (control_ssim, seg_ssim, healthy, control_dice, seg_dice)]
    if any(case_set != case_sets[0] for case_set in case_sets[1:]):
        raise RuntimeError("paired result files do not contain identical cases")
    cases = sorted(case_sets[0])
    delta_ssim = np.asarray([seg_ssim[c] - control_ssim[c] for c in cases])
    delta_dice = np.asarray([seg_dice[c] - control_dice[c] for c in cases])
    delta_dice_pp = 100.0 * delta_dice
    void_size = np.asarray([healthy[c] for c in cases])

    groups = (
        ("$<10$k", void_size < 10_000, "#8C8C8C", "o"),
        ("10--45k", (void_size >= 10_000) & (void_size < 45_000), "#0072B2", "^"),
        (r"$\geq45$k", void_size >= 45_000, "#D55E00", "s"),
    )
    strata = (
        ("$<10$k", void_size < 10_000),
        ("10--45k", (void_size >= 10_000) & (void_size < 45_000)),
        ("45--90k", (void_size >= 45_000) & (void_size < 90_000)),
        (r"$\geq90$k", void_size >= 90_000),
    )
    stratum_delta_ssim = np.asarray(
        [float(delta_ssim[selected].mean()) for _, selected in strata]
    )
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 9,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure, (bar_axis, axis) = plt.subplots(
        1,
        2,
        figsize=(4.9, 2.35),
        gridspec_kw={"width_ratios": [0.92, 1.28], "wspace": 0.40},
    )

    # Panel (a): the same four void-size strata used in the manuscript table.
    positions = np.arange(len(strata))
    scaled_means = 1_000.0 * stratum_delta_ssim
    bar_colors = ["#009E73" if value >= 0 else "#D55E00" for value in scaled_means]
    bars = bar_axis.bar(
        positions,
        scaled_means,
        width=0.68,
        color=bar_colors,
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
    )
    bar_axis.axhline(0, color="#555555", linewidth=0.75)
    bar_axis.grid(True, axis="y", color="#999999", alpha=0.18, linewidth=0.55)
    bar_axis.set_axisbelow(True)
    bar_axis.set_xticks(positions)
    bar_axis.set_xticklabels([label for label, _ in strata], rotation=18, ha="right")
    bar_axis.set_xlabel("Healthy-void voxels")
    bar_axis.set_ylabel(r"$\Delta$SSIM ($\times 10^{-3}$)")
    bar_axis.set_ylim(-1.65, 3.45)
    bar_axis.set_title("(a) SSIM by void size", loc="left", fontweight="bold", pad=4)
    for bar, value in zip(bars, scaled_means):
        bar_axis.text(
            bar.get_x() + bar.get_width() / 2,
            value + (0.10 if value >= 0 else -0.11),
            f"{value:+.2f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=7.2,
        )

    # Panel (b): per-case changes for the same paired comparison.
    for label, selected, color, marker in groups:
        axis.scatter(
            delta_ssim[selected],
            delta_dice_pp[selected],
            s=19,
            alpha=0.66,
            c=color,
            marker=marker,
            edgecolors="white",
            linewidths=0.35,
            label=label,
        )
    axis.axhline(0, color="#555555", linewidth=0.75, linestyle="--")
    axis.axvline(0, color="#555555", linewidth=0.75, linestyle="--")
    axis.grid(True, color="#999999", alpha=0.16, linewidth=0.55)
    axis.set_axisbelow(True)
    axis.set_xlabel(r"$\Delta$SSIM (seg. $-$ control)")
    axis.set_ylabel(r"$\Delta$SegDice$_{\Omega_h}$ (%)")
    axis.set_title("(b) Case-level trade-off", loc="left", fontweight="bold", pad=4)

    for index, case_id in enumerate(args.selected):
        if case_id not in control_ssim:
            raise KeyError(case_id)
        position = cases.index(case_id)
        axis.scatter(
            [delta_ssim[position]],
            [delta_dice_pp[position]],
            s=55,
            facecolors="none",
            edgecolors="black",
            linewidths=1.0,
            zorder=5,
        )
        axis.annotate(
            f"({chr(97 + index)})",
            (delta_ssim[position], delta_dice_pp[position]),
            xytext=((-8, 8) if index == 0 else (0, 8)),
            textcoords="offset points",
            ha=("right" if index == 0 else "center"),
            fontsize=7.5,
            fontweight="bold",
        )

    dice_improves = delta_dice > 0
    both_improve = dice_improves & (delta_ssim > 0)
    dice_only = dice_improves & (delta_ssim < 0)
    axis.text(
        0.985,
        0.035,
        f"SegDice improves: {100 * dice_improves.mean():.1f}%\n"
        f"Both improve: {100 * both_improve.mean():.1f}%\n"
        f"SSIM declines: {100 * dice_only.mean():.1f}%",
        transform=axis.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.0,
        color="#333333",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.8},
    )
    axis.legend(frameon=False, loc="upper left", ncol=1)
    axis.set_xlim(-0.022, 0.026)
    axis.set_ylim(-16, 26)

    # Preserve the full paired range without allowing a few outliers to
    # compress the main comparison around the origin.
    inset = axis.inset_axes([0.74, 0.64, 0.24, 0.32])
    for _, selected, color, marker in groups:
        inset.scatter(
            delta_ssim[selected],
            delta_dice_pp[selected],
            s=7,
            alpha=0.55,
            c=color,
            marker=marker,
            edgecolors="none",
        )
    inset.axhline(0, color="#666666", linewidth=0.45, linestyle="--")
    inset.axvline(0, color="#666666", linewidth=0.45, linestyle="--")
    inset.set_title("Full range", loc="left", fontsize=7, pad=1.5)
    inset.tick_params(axis="both", labelsize=7, pad=1)
    inset.grid(True, color="#999999", alpha=0.12, linewidth=0.35)
    inset.patch.set_alpha(0.95)
    figure.subplots_adjust(left=0.095, right=0.995, bottom=0.23, top=0.91)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, bbox_inches="tight", pad_inches=0.03)
    figure.savefig(args.out.with_suffix(".png"), dpi=400, bbox_inches="tight", pad_inches=0.03)
    plt.close(figure)

    summary = {
        "schema": "brats_final_seg_tradeoff_scatter_v1",
        "n_cases": len(cases),
        "mean_delta_ssim": float(delta_ssim.mean()),
        "mean_delta_segdice": float(delta_dice.mean()),
        "stratum_mean_delta_ssim": {
            label: float(value)
            for (label, _), value in zip(strata, stratum_delta_ssim)
        },
        "segdice_improved": int(dice_improves.sum()),
        "both_improved": int(both_improve.sum()),
        "segdice_improved_ssim_declined": int(dice_only.sum()),
        "selected": [
            {
                "case": case_id,
                "healthy_voxels": int(healthy[case_id]),
                "delta_ssim": float(seg_ssim[case_id] - control_ssim[case_id]),
                "delta_segdice": float(seg_dice[case_id] - control_dice[case_id]),
            }
            for case_id in args.selected
        ],
    }
    args.summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
