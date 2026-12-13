"""Clean diagnostic figures from a completed study report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def plot_subset_curve(report: dict[str, Any], path: Path) -> Path:
    """Plot decoding accuracy vs subset size k against random null and full population."""
    df = pd.DataFrame(report["subset_curve"])
    full = report["full_population"]["accuracy"]

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for method, grp in df.groupby("method", sort=False):
        ax.errorbar(
            grp["k"],
            grp["accuracy"],
            yerr=grp["accuracy_std"],
            marker="o",
            capsize=3,
            label=method,
        )

    null = df.drop_duplicates("k").sort_values("k")
    ax.plot(null["k"], null["null_mean"], linestyle="--", color="gray", label="random-k")
    ax.fill_between(
        null["k"],
        null["null_mean"] - 2 * null["null_std"],
        null["null_mean"] + 2 * null["null_std"],
        color="gray",
        alpha=0.2,
    )

    ax.axhline(full, color="black", linestyle=":", label=f"all ({report['n_neurons']})")
    if "jadbio_25" in report.get("external", {}):
        j = report["external"]["jadbio_25"]
        ax.scatter([j["k"]], [j["accuracy"]], marker="D", s=55, color="black", zorder=5, label="jadbio-25 (ext)")

    ax.set_xscale("log")
    ax.set_xlabel("Number of selected neurons (k)")
    ax.set_ylabel("16-direction accuracy")
    ax.set_title(f"{report['name']} ({report['cv_strategy']})")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_ablation(report: dict[str, Any], path: Path) -> Path:
    """Plot accuracy as top-k neurons are progressively removed."""
    df = pd.DataFrame(report["ablation"]["rows"])
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.errorbar(
        df["removed_k"],
        df["accuracy"],
        yerr=df["accuracy_std"],
        marker="o",
        capsize=3,
        color="#1f77b4",
    )
    ax.set_xlabel(f"Top-k {report['ablation']['selector']} neurons removed")
    ax.set_ylabel("Remaining-population accuracy")
    ax.set_title(f"Population ablation: {report['name']}")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_angular_errors(report: dict[str, Any], path: Path) -> Path:
    """Plot distribution of angular errors in 22.5-degree bins."""
    by_deg = report["angular_errors"]["error_fraction_by_deg"]
    labels = list(by_deg.keys())
    values = [100.0 * by_deg[k] for k in labels]

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.bar(x, values, color="#4c72b0")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Circular angular error (deg)")
    ax.set_ylabel("% of errors")
    ax.set_title(f"Error structure: {report['name']} (n={report['angular_errors']['n_errors']})")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_all_plots(report: dict[str, Any], out_dir: Path) -> list[Path]:
    """Write all three diagnostic plots into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_subset_curve(report, out_dir / "subset_curve.png"),
        plot_ablation(report, out_dir / "ablation.png"),
        plot_angular_errors(report, out_dir / "angular_errors.png"),
    ]
