"""Plot length distributions and Pareto fronts from an EvA population log."""

import argparse
import glob
from collections import Counter
import json
import math
from pathlib import Path
from pickle import UnpicklingError
import re
from zipfile import is_zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import MaxNLocator

from gnn_setup.utils.storage import dated_dir

LOGS = Path(__file__).resolve().parents[1] / "data" / "logs"
FIXED_LENGTH_EVA = {"evattack", "evattackaccelerated", "evattackaccelerateddebug"}
SPLIT_ID = re.compile(r"-([0-9a-f]{10})\.pt--(?:\d{6})?\.pt$")


def read_generation(path, generation):
    last = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            last = record["generation"]
            if last == generation:
                return last, record["individuals"]
    if last is None:
        raise ValueError("the population log is empty")
    if generation is None:
        return last, record["individuals"]
    raise ValueError(f"generation {generation} is unavailable (recorded generations: 0 to {last})")


def load_report(path):
    import torch

    return torch.load(path, map_location="cpu", weights_only=True, mmap=is_zipfile(path))


def read_report_step(path, step):
    report = load_report(path)
    history = report.get("debug_info")
    if not history:
        raise ValueError("the report has no debug_info records")
    if step is None:
        record = history[-1]
    else:
        record = next((row for row in history if row["step"] == step), None)
        if record is None:
            raise ValueError(f"step {step} is unavailable (recorded steps: {history[0]['step']} to {history[-1]['step']})")

    return record["step"], record_individuals(record), report.get("n_attack_edges")


def record_individuals(record, fixed_length=None):
    evals = record.get("evals")
    if fixed_length is not None and evals is not None:
        # The fixed-length EvA reference uses total genome length for every individual.
        accuracy = evals[:, 0] if evals.ndim == 2 else evals
        return [{"length": fixed_length, "fitness": acc} for acc in accuracy.tolist()]
    if evals is not None and evals.ndim == 2 and evals.shape[1] >= 2:
        # Use the stored objectives so the plot matches what the GA compared.
        return [{"length": length, "fitness": acc} for acc, length in evals[:, :2].tolist()]

    population = record.get("population")
    if population is not None:
        lengths = (population != -1).sum(dim=1).tolist()
    else:
        raise ValueError(f"step {record['step']} has no recorded lengths")
    fitness = evals.reshape(-1).tolist() if evals is not None else [None] * len(lengths)
    return [{"length": length, "fitness": acc} for length, acc in zip(lengths, fitness, strict=True)]


def read_eva_best(path):
    """Return (length, accuracy) for the lowest recorded accuracy, breaking ties by length."""
    report = load_report(path)
    fixed_length = None
    if report.get("attack_name", "").lower() in FIXED_LENGTH_EVA:
        fixed_length = report.get("n_attack_edges")
    scores = (
        (individual["length"], individual["fitness"])
        for record in report.get("debug_info") or [] if record.get("evals") is not None
        for individual in record_individuals(record, fixed_length)
    )
    best = min((point for point in scores if all(map(math.isfinite, point))),
               key=lambda point: (point[1], point[0]), default=None)
    if best is not None:
        return best

    accuracy = report.get("pert_acc")
    if fixed_length is not None and accuracy is not None and math.isfinite(accuracy):
        return fixed_length, float(accuracy)
    raise ValueError(f"{path.name} has no paired accuracy and length for an EvA reference point")


def pareto_ranks(points):
    """Assign one-based Pareto ranks for two minimization objectives."""
    ranks = {}
    for point in sorted(set(points)):
        # Earlier distinct points already have length <= this point's length.
        ranks[point] = 1 + max(
            (rank for other, rank in ranks.items() if other[1] <= point[1]),
            default=0,
        )
    return ranks


def population_scores(individuals):
    return [
        (row["length"], row["fitness"]) for row in individuals
        if row.get("fitness") is not None and math.isfinite(row["fitness"])
    ]


def mark_eva(ax, eva_best):
    length, accuracy = eva_best
    ax.scatter(length, accuracy, s=220, marker="*", color="#ec6b39", edgecolors="#333333",
               linewidths=0.8, zorder=5, label=f"EvA best ({length:g} genes, {accuracy:.2%})")


def plot_pareto(ax, scores, score_label, eva_best=None):
    counts = Counter(scores)
    ranks = pareto_ranks(counts)
    last_rank = max(ranks.values())
    points = list(counts)
    scale = min(22, 130 / max(counts.values()))
    colors = plt.get_cmap("viridis", last_rank)
    norm = BoundaryNorm([rank + 0.5 for rank in range(last_rank + 1)], colors.N)
    scatter = ax.scatter(
        [p[0] for p in points], [p[1] for p in points],
        s=[18 + scale * counts[p] for p in points],
        c=[ranks[p] for p in points], cmap=colors, norm=norm,
        edgecolors=["#222222" if ranks[p] == 1 else "#dddddd" for p in points],
    )
    tick_step = max(1, math.ceil((last_rank - 1) / 6))
    ticks = sorted(set(range(1, last_rank, tick_step)) | {last_rank})
    ax.figure.colorbar(scatter, ax=ax, ticks=ticks, label="Pareto rank (1 = first front)")
    first_front_count = sum(counts[p] for p in points if ranks[p] == 1)
    front_label = "front" if last_rank == 1 else "fronts"
    ax.set_title(f"{last_rank} Pareto {front_label}  ·  {first_front_count} individuals on front 1", loc="left")
    ax.set_ylabel(score_label)
    ax.set_xlabel("Length (genes)")
    if eva_best is not None:
        length, accuracy = eva_best
        mark_eva(ax, eva_best)
        comparable = [point for point in points if ranks[point] == 1 and point[0] <= length]
        print(f"EvA best: {length:g} genes, accuracy {accuracy:.4f}")
        if comparable:
            front_length, front_accuracy = min(comparable, key=lambda point: (point[1], point[0]))
            gene_gap = front_length - length
            accuracy_gap = (front_accuracy - accuracy) * 100
            gap = f"{gene_gap:+g} genes, {accuracy_gap:+.2f} pp"
            ax.plot([length, front_length], [accuracy, front_accuracy], "--", color="#b74625", lw=1.2,
                    zorder=3, label=f"Front − EvA ({gap})")
            print(f"Best front point at length ≤ {length:g}: {front_length:g} genes, accuracy {front_accuracy:.4f}")
            print(f"Front minus EvA: {gap}")
        else:
            print(f"No front point at length ≤ {length:g} genes.")
        ax.legend(loc="upper right", frameon=True)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.margins(x=0.08, y=0.15)
    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)


def plot_generation(individuals, title, output, score_label="Fitness", eva_best=None, x_limits=None):
    if not individuals:
        raise ValueError("the selected generation is empty")
    lengths = Counter(row["length"] for row in individuals)
    scores = population_scores(individuals)
    if eva_best is not None and not scores:
        raise ValueError("the selected generation has no evaluated individuals to compare with EvA")
    fig, axes = plt.subplots(2 if scores else 1, 1, squeeze=False,
                             figsize=(8.5, 7.2 if scores else 4), layout="constrained")
    fig.suptitle(f"{title}  ·  {len(individuals)} individuals")
    if scores:
        plot_pareto(axes[0, 0], scores, score_label, eva_best)
        fig.supxlabel("Marker area increases with the number of individuals at each objective pair.",
                      fontsize=9, color="#48525a")
    ax = axes[-1, 0]
    ax.bar(list(lengths), list(lengths.values()), width=0.82, color="#187879")
    ax.set_title("Length distribution", loc="left")
    ax.set_xlabel("Length (genes)")
    ax.set_ylabel("Individuals")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    if x_limits is not None:
        for ax in axes[:, 0]:
            ax.set_xlim(*x_limits)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_fronts(runs, output, x_limits, eva_best=None):
    fronts = []
    for log, checkpoint, individuals, _ in runs:
        ranks = pareto_ranks(population_scores(individuals))
        front = [point for point, rank in ranks.items() if rank == 1]
        if not front:
            raise ValueError(f"{log.name} has no evaluated individuals at {checkpoint}")
        match = SPLIT_ID.search(log.name)
        label = f"Split {match[1]}" if match else log.stem
        fronts.append((log, label, checkpoint, front))

    checkpoints = {checkpoint for _, _, checkpoint, _ in fronts}
    label_counts = Counter(label for _, label, _, _ in fronts)
    colors = plt.get_cmap("tab10" if len(fronts) <= 10 else "turbo", len(fronts))
    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    for index, (log, label, checkpoint, front) in enumerate(fronts):
        if label_counts[label] > 1:
            label = f"{label} · report {index + 1}"
        if len(checkpoints) > 1:
            label = f"{label} · {checkpoint}"
        lengths, scores = zip(*front)
        ax.step(lengths, scores, where="post", marker="o", ms=3, lw=1.6, color=colors(index), label=label)
        print(f"{label}: {len(front)} distinct front points in {log.name}")
    if eva_best is not None:
        mark_eva(ax, eva_best)

    title = "Pareto fronts by report"
    if len(checkpoints) == 1:
        title = f"{title} · {next(iter(checkpoints))}"
    ax.set_title(title, loc="left")
    ax.set_xlabel("Length (genes)")
    ax.set_ylabel("Accuracy (obj0)" if all(run[0].suffix == ".pt" for run in runs) else "Fitness")
    ax.set_xlim(*x_limits)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_axisbelow(True)
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+",
                        help="Log paths or filenames in data/logs. Pass multiple reports to overlay their first fronts.")
    parser.add_argument("--generation", "--step", "-g", type=int,
                        help="Generation to plot (default: final). Initialization is -1 for .pt and 0 for JSONL.")
    parser.add_argument("--eva", type=Path, help="EvA .pt report to mark as a reference point")
    parser.add_argument("--x-min", type=int, default=0, help="Minimum plotted length (default: 0)")
    parser.add_argument("--x-max", type=int, help="Maximum plotted length (default: largest report budget or plotted length)")
    parser.add_argument("--output", "-o", type=Path, help="Default: a PNG in today's folder, data/logs/YYYYMMDD")
    args = parser.parse_args()

    if args.x_max is not None and args.x_max <= args.x_min:
        parser.error("--x-max must be greater than --x-min")
    logs = []
    for log in args.logs:
        if log.parent == Path(".") and not log.is_file():
            matches = [path for path in (LOGS / log, *LOGS.glob(f"*/{glob.escape(log.name)}")) if path.is_file()]
            if not matches:
                parser.error(f"{log} was not found in {LOGS} or its date folders")
            log = max(matches, key=lambda path: path.stat().st_mtime)
        logs.append(log)

    try:
        eva_best = read_eva_best(args.eva) if args.eva is not None else None
        suffix = "_vs_eva" if eva_best is not None else ""
        runs = []
        largest_length = max(args.x_min + 1, eva_best[0] if eva_best is not None else 0)
        for log in logs:
            if log.suffix == ".pt":
                step, individuals, budget = read_report_step(log, args.generation)
                checkpoint = f"Step {step}"
            else:
                step, individuals = read_generation(log, args.generation)
                budget = None
                checkpoint = f"Generation {step}"
            largest_length = max(largest_length, budget or 0,
                                 max((row["length"] for row in individuals), default=0))
            runs.append((log, checkpoint, individuals, step))
        x_limits = (args.x_min, args.x_max if args.x_max is not None else largest_length)

        log, checkpoint, individuals, step = runs[0]
        if len(runs) > 1:
            tag = f"_step{step}" if all(run[1] == checkpoint for run in runs) else ""
            output = args.output or Path(dated_dir(LOGS)) / f"{log.stem}{tag}_fronts{suffix}.png"
            plot_fronts(runs, output, x_limits, eva_best)
        else:
            is_report = log.suffix == ".pt"
            title = "Initialization (step -1)" if is_report and step == -1 else checkpoint
            score_label = "Accuracy (obj0)" if is_report else "Fitness"
            tag = "step" if is_report else "gen"
            output = args.output or Path(dated_dir(LOGS)) / f"{log.stem}_{tag}{step}{suffix}.png"
            plot_generation(individuals, title, output, score_label, eva_best, x_limits)
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, UnpicklingError) as exc:
        parser.exit(1, f"Cannot plot population: {exc}\n")
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
