"""Visualize saved champion genomes and per-generation training metrics.

Two modes:
  * default       -- heatmap + bar charts of champion genomes from best_genomes.json
  * ``--metrics`` -- fitness + genome-diversity curves over generations, with the
                     background shaded by the season active in each generation
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

from survival_common import GENE_LABELS, LABELS, SEASON_TINTS


TEAM_COLORS = {
    "red": (1.0, 0.2, 0.2),
    "yellow": (1.0, 0.72, 0.05),
    "purple": (0.7, 0.3, 1.0),
}


def load_genomes(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    teams = data.get("teams", [])
    if not teams:
        raise ValueError(f"{path} does not contain any saved teams")

    names = [team["team"] for team in teams]
    scores = [float(team["best_score"]) for team in teams]
    genomes = np.array([team["genome"] for team in teams], dtype=float)

    if genomes.ndim != 2 or genomes.shape[1] != len(GENE_LABELS):
        raise ValueError(
            f"expected genomes with {len(GENE_LABELS)} genes, got shape {genomes.shape}"
        )

    return data, names, scores, genomes


def plot_genomes(data, names, scores, genomes):
    import matplotlib.pyplot as plt

    max_abs = max(2.0, float(np.max(np.abs(genomes))))

    fig = plt.figure(figsize=(14, 8))
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.25])

    ax_heat = fig.add_subplot(grid[0, :])
    heat = ax_heat.imshow(genomes, cmap="coolwarm", vmin=-max_abs, vmax=max_abs, aspect="auto")
    ax_heat.set_title("Champion genome heatmap")
    ax_heat.set_xticks(range(len(GENE_LABELS)), GENE_LABELS, rotation=35, ha="right")
    ax_heat.set_yticks(range(len(names)), names)
    ax_heat.set_xlabel("gene")

    for row in range(genomes.shape[0]):
        for col in range(genomes.shape[1]):
            value = genomes[row, col]
            text_color = "white" if abs(value) > max_abs * 0.55 else "black"
            ax_heat.text(col, row, f"{value:.2f}", ha="center", va="center",
                         color=text_color, fontsize=8)

    cbar = fig.colorbar(heat, ax=ax_heat, shrink=0.9)
    cbar.set_label("gene value")

    for idx, (name, score, genome) in enumerate(zip(names, scores, genomes)):
        ax = fig.add_subplot(grid[1, idx])
        color = TEAM_COLORS.get(name, "tab:blue")
        ax.bar(range(len(genome)), genome, color=color)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylim(-max_abs, max_abs)
        ax.set_title(f"{name} champion | score {score:.1f}")
        ax.set_xticks(range(len(GENE_LABELS)), range(len(GENE_LABELS)))
        ax.set_xlabel("gene index")
        if idx == 0:
            ax.set_ylabel("value")
        ax.grid(axis="y", alpha=0.25)

    generation = data.get("generation", "?")
    saved_at = data.get("saved_at", "unknown time")
    fig.suptitle(f"Survival Trio champion genomes | generation {generation} | saved {saved_at}")
    fig.tight_layout()
    return fig


def load_metrics(path):
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"{path} contains no metric rows")
    return rows


def _season_bands(ax, rows):
    for r in rows:
        g = int(r["generation"])
        season = r["season"]
        ax.axvspan(g - 0.5, g + 0.5, color=SEASON_TINTS.get(season, (1, 1, 1)),
                   alpha=0.5, zorder=0)


def plot_metrics(path):
    import matplotlib.pyplot as plt

    rows = load_metrics(path)
    gens = [int(r["generation"]) for r in rows]

    fig, (ax_fit, ax_div) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    _season_bands(ax_fit, rows)
    _season_bands(ax_div, rows)

    for name in LABELS:
        color = TEAM_COLORS.get(name, "tab:blue")
        best = [float(r[f"{name}_best"]) for r in rows]
        mean = [float(r[f"{name}_mean"]) for r in rows]
        div = [float(r[f"{name}_diversity"]) for r in rows]
        ax_fit.plot(gens, best, color=color, linewidth=2, label=f"{name} best")
        ax_fit.plot(gens, mean, color=color, linewidth=1, alpha=0.4, linestyle="--",
                    label=f"{name} mean")
        ax_div.plot(gens, div, color=color, linewidth=1.6, label=name)

    ax_fit.set_ylabel("fitness")
    ax_fit.set_title("Fitness over generations (background = season)")
    ax_fit.legend(ncol=3, fontsize=8, loc="upper left")
    ax_fit.grid(alpha=0.3)

    ax_div.set_ylabel("genome diversity")
    ax_div.set_xlabel("generation")
    ax_div.set_title("Population genome diversity (convergence)")
    ax_div.legend(ncol=3, fontsize=8, loc="upper right")
    ax_div.grid(alpha=0.3)

    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "genomes_file",
        nargs="?",
        type=Path,
        default=Path(__file__).with_name("outputs") / "best_genomes.json",
        help="Path to best_genomes.json (genome mode)",
    )
    parser.add_argument("--metrics", type=Path,
                        help="Path to metrics.csv -> plot fitness + diversity over generations")
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional image path to save the visualization, for example genomes.png",
    )
    args = parser.parse_args()

    if args.output:
        matplotlib.use("Agg")

    if args.metrics:
        fig = plot_metrics(args.metrics)
    else:
        data, names, scores, genomes = load_genomes(args.genomes_file)
        fig = plot_genomes(data, names, scores, genomes)

    if args.output:
        fig.savefig(args.output, dpi=160)
        print(f"saved visualization to {args.output}")
    else:
        import matplotlib.pyplot as plt

        plt.show()


if __name__ == "__main__":
    main()
