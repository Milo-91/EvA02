"""Plot mean population length distributions for each algorithm and crossover."""

import argparse
from pathlib import Path
from pickle import UnpicklingError
from zipfile import is_zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch

from gnn_setup.utils.storage import dated_dir

LOGS = Path(__file__).resolve().parents[1] / "data" / "logs"
ALGORITHMS = {"nsga2": "NSGA-II", "moead": "MOEA/D"}


def read_snapshots(path, interval, selected_algorithm=None):
    report = torch.load(path, map_location="cpu", weights_only=True, mmap=is_zipfile(path))
    config = report.get("attack_configs") or {}
    algorithm = config.get("algorithm")
    if selected_algorithm is not None and algorithm != selected_algorithm:
        return None
    if algorithm not in ALGORITHMS:
        raise ValueError("expected 'nsga2' or 'moead' in attack_configs.algorithm")
    method = config.get("crossover_method")
    if not method:
        raise ValueError("no crossover method in attack_configs.crossover_method")

    # The initial population is step -1; step 0 is after the first generation.
    history = {row["step"] + 1: row for row in report.get("debug_info") or []}
    if not history:
        raise ValueError("no population history. Run the experiment with debug_active=True.")
    last_generation = max(history)
    snapshots = {}
    for generation, row in history.items():
        if generation % interval and generation != last_generation:
            continue
        evals = row.get("evals")
        if evals is not None and evals.ndim == 2 and evals.shape[1] >= 2:
            lengths = evals[:, 1].numpy()
        elif row.get("population") is not None:
            lengths = (row["population"] != -1).sum(dim=1).numpy()
        else:
            raise ValueError(f"generation {generation} has no recorded lengths")
        if not lengths.size or not np.all(np.isfinite(lengths) & (lengths >= 0) & (lengths % 1 == 0)):
            raise ValueError(f"generation {generation} has invalid population lengths")
        snapshots[generation] = lengths.astype(np.int64)
    return (algorithm, method), snapshots


def summarize(experiments, generations, bin_width, n_bins):
    """Average each experiment's proportions and median with equal weight."""
    distribution = np.zeros((n_bins, len(generations)))
    medians = np.zeros(len(generations))
    for snapshots in experiments:
        for col, generation in enumerate(generations):
            lengths = snapshots[generation]
            counts = np.bincount(lengths // bin_width, minlength=n_bins)
            distribution[:, col] += counts / lengths.size
            medians[col] += np.median(lengths)
    return distribution / len(experiments), medians / len(experiments)


def plot_heatmap(label, count, generations, distribution, medians, bin_width, norm, output):
    n_bins, n_snapshots = distribution.shape
    first = np.arange(n_bins) * bin_width
    last = first + bin_width - 1
    columns = np.arange(n_snapshots)

    fig, ax = plt.subplots(figsize=(11, 5.9), layout="constrained")
    heatmap = ax.imshow(
        distribution, origin="lower", aspect="auto", interpolation="nearest",
        extent=(-0.5, n_snapshots - 0.5, -0.5, last[-1] + 0.5),
        cmap="YlGnBu", norm=norm,
    )
    ax.plot(columns, medians, color="white", lw=3.4)
    ax.plot(columns, medians, color="#c2410c", lw=1.7, label="Mean of experiment medians")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.005), frameon=False)
    ax.set_title(f"{label} · mean of {count} experiments", loc="left", pad=12)
    ax.set_xticks(columns, generations, rotation=45, ha="right")
    ax.set_yticks((first + last) / 2, [f"{lo}–{hi}" for lo, hi in zip(first, last)])
    ax.set_xlabel("Generation (population snapshot)")
    ax.set_ylabel("Individual length (genes)")
    ax.tick_params(length=0, labelsize=9)
    colorbar = fig.colorbar(heatmap, ax=ax, format=PercentFormatter(1), pad=0.02)
    colorbar.set_label("Mean share of individuals")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+", help="NSGA-II or MOEA/D .pt experiment reports")
    parser.add_argument("--algorithm", choices=ALGORITHMS,
                        help="Only include reports for this algorithm (default: include both)")
    parser.add_argument("--generation-interval", type=int, default=50, help="Snapshot interval (default: 50)")
    parser.add_argument("--length-bin", type=int, default=20, help="Length bin width (default: 20)")
    parser.add_argument("--output-dir", type=Path,
                        help="Directory for one PNG per algorithm and crossover (default: today's data/logs/YYYYMMDD)")
    args = parser.parse_args()
    if args.generation_interval < 1 or args.length_bin < 1:
        parser.error("--generation-interval and --length-bin must be positive")
    paths = list(dict.fromkeys(path.resolve() for path in args.reports if path.suffix.lower() == ".pt"))
    if not paths:
        parser.error("no .pt reports were supplied")

    groups = {}
    for path in paths:
        try:
            result = read_snapshots(path, args.generation_interval, args.algorithm)
        except (EOFError, KeyError, OSError, RuntimeError, UnpicklingError, ValueError) as exc:
            parser.error(f"could not read {path}\n{exc}")
        if result is not None:
            group, snapshots = result
            groups.setdefault(group, []).append(snapshots)
    if not groups:
        parser.error(f"no reports for {ALGORITHMS[args.algorithm]}")

    experiments = [snapshots for group in groups.values() for snapshots in group]
    generations = sorted(set.intersection(*(set(snapshots) for snapshots in experiments)))
    if not generations:
        parser.error("the reports share no generation checkpoints")
    max_length = max(int(snapshots[generation].max()) for snapshots in experiments for generation in generations)
    n_bins = max_length // args.length_bin + 1
    summaries = {
        group: summarize(snapshots, generations, args.length_bin, n_bins)
        for group, snapshots in groups.items()
    }
    # Shared normalization makes the same color represent the same share in both figures.
    peak_share = max(distribution.max() for distribution, _ in summaries.values())
    norm = PowerNorm(gamma=0.6, vmin=0, vmax=peak_share)
    output_dir = args.output_dir or Path(dated_dir(LOGS))
    output_dir.mkdir(parents=True, exist_ok=True)
    for group, (distribution, medians) in summaries.items():
        algorithm, method = group
        label = f"{ALGORITHMS[algorithm]} · {method}"
        count = len(groups[group])
        output = output_dir / f"{algorithm}_length_{method}.png"
        plot_heatmap(label, count, generations, distribution, medians, args.length_bin, norm, output)
        print(f"{label}: {count} experiments, {len(generations)} checkpoints ({generations[0]}–{generations[-1]})")
        print(f"  Mean of experiment medians: {medians[0]:.1f} → {medians[-1]:.1f} genes")
        print(f"  Final checkpoint, length-bin shares: {np.round(distribution[:, -1] * 100, 1).tolist()}")
        print(f"  Saved {output}")


if __name__ == "__main__":
    main()
