"""Plot the tradeoff between repairing cached failures and introducing new ones."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark import write_csv


def main():
    roots = [Path("results/warp-tolerance-full"), Path("results/warp-tolerance-refined")]
    rows = {}
    for root in roots:
        for row in json.loads((root / "summary.json").read_text())["results"]:
            key = row["epsilon"], row["sliver"]
            if key in rows and row != rows[key]:
                raise AssertionError(f"Repeated configuration differs: {key}")
            rows[key] = row
    ranked = sorted(rows.values(), key=lambda row: (row["away_bad"], row["away_introduced"]))
    write_csv(roots[1] / "combined_summary.csv", ranked)
    curve = sorted(
        [r for r in ranked if r["sliver"] == 1e-6 and r["epsilon"] > 0], key=lambda r: r["epsilon"]
    )
    x = [r["epsilon"] for r in curve]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    ax = axes[0]
    ax.loglog(
        x,
        [r["away_baseline_bad"] - r["away_resolved"] for r in curve],
        "o-",
        label="Original failures still wrong",
        color="#176fa3",
    )
    ax.loglog(
        x,
        [max(r["away_introduced"], 0.5) for r in curve],
        "o-",
        label="New failures (0 drawn at 0.5)",
        color="#d06424",
    )
    ax.loglog(x, [r["away_bad"] for r in curve], "o-", label="Total failures", color="#2e3338")
    ax.axvline(1e-3, color="#555555", linestyle=":", label="Default epsilon")
    ax.set(
        xlabel="Relative epsilon (sliver threshold fixed at 1e-6)",
        ylabel="Disagreements",
        title="Full set reverses the failure-only ranking",
    )
    ax.grid(alpha=0.18)
    ax.legend(fontsize=8)
    ax = axes[1]
    epsilons = sorted({r["epsilon"] for r in ranked if 1e-4 <= r["epsilon"] <= 6e-4})
    slivers = [1e-6, 1e-5, 3e-5, 1e-4, 3e-4]
    grid = np.array([[rows[e, s]["away_bad"] for e in epsilons] for s in slivers])
    im = ax.imshow(grid, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(epsilons)), [f"{e:g}" for e in epsilons], rotation=35)
    ax.set_yticks(range(len(slivers)), [f"{s:g}" for s in slivers])
    ax.set(xlabel="Relative epsilon", ylabel="Sliver threshold", title="Refined full-set sweep")
    for i in range(len(slivers)):
        for j in range(len(epsilons)):
            ax.text(
                j,
                i,
                f"{grid[i, j]:,}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if grid[i, j] > np.median(grid) else "black",
            )
    fig.colorbar(im, ax=ax, label="Total disagreements")
    fig.suptitle("49,630,000 cached queries; count only d > 1e-5 × bounding-box diagonal")
    fig.savefig(roots[1] / "tolerance_tradeoff.png", dpi=180)
    svg = roots[1] / "tolerance_tradeoff.svg"
    fig.savefig(svg)
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)


if __name__ == "__main__":
    main()
