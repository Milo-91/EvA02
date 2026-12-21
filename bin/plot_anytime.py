"""Plot anytime behaviour (best accuracy so far per generation) from EvA reports.

Report filenames identify the attack, configuration, budget and run. The thick line is
the mean over splits and the thin lines are the single splits. The legend uses the
crossover method stored in the report when available.

    python bin/plot_anytime.py data/logs/*/EvA02-5c28be5735-*.pt data/logs/*/EvA02-099951690c-*.pt
"""

import argparse
from collections import Counter
from itertools import cycle
from pathlib import Path
from pickle import UnpicklingError
import re
import sys
from zipfile import is_zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from gnn_setup.utils.storage import dated_dir

LOGS = Path(__file__).resolve().parents[1] / "data" / "logs"
REPORT_NAME = re.compile(
    r"(?P<config>(?P<attack>.+?)-[0-9a-f]{10}-eps_[0-9_]+)-.*?"
    r"(?:--(?P<run>\d{6}))?\.pt"
)
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", *plt.get_cmap("tab20").colors]
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


def read_report(path):
    """Return the best-so-far accuracy curve and the configured crossover method."""
    report = torch.load(path, map_location="cpu", weights_only=True, mmap=is_zipfile(path))
    best = []
    for record in report.get("debug_info") or []:
        evals = record.get("evals")
        if evals is None:  # EvA02 stores its initialization before evaluating it
            continue
        # EvA02 stores [accuracy, edge count]. EvAttackAccelerated stores accuracy only.
        best.append((evals[:, 0] if evals.ndim == 2 else evals).min().item())
    if not best:
        raise ValueError("no recorded evals. Run with debug_active=True.")
    crossover = (report.get("attack_configs") or {}).get("crossover_method")
    return np.minimum.accumulate(best), crossover


def generation_reaching(curve, fraction):
    """First generation (1-based) with `fraction` of the total improvement."""
    target = curve[0] - fraction * (curve[0] - curve[-1])
    return int(np.argmax(curve <= target + 1e-7)) + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reports", type=Path, nargs="+", help="Saved .pt reports. Other files matched by a glob are skipped.")
    parser.add_argument("--output", "-o", type=Path,
                        help="Default: anytime.png in today's folder, data/logs/YYYYMMDD")
    parser.add_argument("--fraction", type=float, default=0.95,
                        help="Share of the total improvement that counts as converged (default: 0.95)")
    parser.add_argument("--window", type=int, default=100,
                        help="Report the improvement over this many final generations")
    args = parser.parse_args()
    if not 0 < args.fraction <= 1:
        parser.error("--fraction must be in (0, 1]")

    report_paths = [path for path in args.reports if path.suffix.lower() == ".pt"]
    if not report_paths:
        parser.error("no .pt reports were supplied")
    skipped = len(args.reports) - len(report_paths)
    if skipped:
        print(f"Skipping {skipped} input(s) without a .pt extension.", file=sys.stderr)

    filename_counts = Counter(path.name for path in report_paths)
    groups = {}
    for path in report_paths:
        match = REPORT_NAME.fullmatch(path.name)
        attack = match["attack"] if match else path.stem
        name = match["config"] if match else path.stem
        run = match["run"] if match else None
        # Older reports have no run time. Their splits may sit in several date folders, so
        # separate those by folder only if the same report was given more than once.
        folder = path.resolve().parent.name if run or filename_counts[path.name] > 1 else ""
        name = f"{name}-{run}" if run else name
        key = f"{folder}/{name}" if folder else name
        try:
            curve, crossover = read_report(path)
        except (EOFError, OSError, RuntimeError, UnpicklingError, ValueError) as exc:
            parser.error(f"could not read {path}\n{exc}")
        label = f"{attack} · {crossover}" if crossover else attack
        groups.setdefault((key, label), []).append((path, curve))

    label_counts = Counter(label for _, label in groups)
    percent = f"{args.fraction:.0%}"
    fig, ax = plt.subplots(figsize=(9, 5.2), layout="constrained")
    for ((key, label), reports), color in zip(groups.items(), cycle(COLORS)):
        if label_counts[label] > 1:
            label = f"{label}\n{key}"
        curves = [curve for _, curve in sorted(reports, key=lambda item: item[0])]
        if len({len(curve) for curve in curves}) > 1:
            parser.error(f"{key}: the reports have different numbers of generations")
        curves = np.stack(curves)
        mean = curves.mean(axis=0)
        x = np.arange(1, curves.shape[1] + 1)

        for curve in curves:
            ax.plot(x, curve, color=color, lw=0.8, alpha=0.35)
        ax.plot(x, mean, color=color, lw=2,
                label=f"{label} (mean of {len(curves)})\nFinal accuracy {mean[-1]:.3f}")
        reached = generation_reaching(mean, args.fraction)
        ax.plot(reached, mean[reached - 1], "o", ms=9, color=color, mec="white", mew=2, zorder=5)
        ax.annotate(f"gen {reached}", (reached, mean[reached - 1]), xytext=(0, 10),
                    textcoords="offset points", ha="center", color=INK, fontsize=9)

        window = min(args.window, len(mean) - 1)
        print(f"\n{key}: {len(curves)} splits, {len(mean)} generations")
        print(f"  mean best accuracy: {mean[0]:.4f} -> {mean[-1]:.4f}")
        for fraction in sorted({0.5, 0.9, args.fraction}):
            single = [generation_reaching(curve, fraction) for curve in curves]
            print(f"  {fraction:.0%} of improvement: generation {generation_reaching(mean, fraction)} (splits: {single})")
        print(f"  improvement in the last {window} generations: {mean[-1 - window] - mean[-1]:.4f}")

    ax.set_title(f"Anytime behaviour  ·  dot = {percent} of total improvement", loc="left", color=INK)
    ax.set_xlabel("Generation", color=MUTED)
    ax.set_ylabel("Best accuracy so far (lower is better)", color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.02, 1), labelspacing=1.0)
    output = args.output or Path(dated_dir(LOGS)) / "anytime.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    print(f"\nSaved {output}")


if __name__ == "__main__":
    main()
