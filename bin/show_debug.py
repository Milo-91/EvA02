"""Print each generation from a saved EvA debug report."""

import argparse
from pathlib import Path


def show_history(history):
    for record in history:
        step = record["step"]
        evals = record.get("evals")
        population = record.get("population")
        print(f"\n=== {'Initialization' if step == -1 else f'Step {step}'} ===")

        genes = population.tolist() if population is not None else None
        if evals is None:
            print("Fitness has not been recorded.")
            if genes is not None:
                for index, row in enumerate(genes):
                    print(f"  [{index}] genes={row}")
            continue

        if evals.ndim == 1:
            evals = evals.unsqueeze(1)
        scores = evals.tolist()
        if not scores:
            print("No individuals evaluated.")
            continue

        best_index = min(range(len(scores)), key=scores.__getitem__)
        print(f"Best individual: [{best_index}]")
        if genes is None:
            print("This generation contains fitness scores only.")

        for index, objectives in enumerate(scores):
            fields = [f"accuracy={objectives[0]:.6f}"]
            if len(objectives) == 2:
                fields.append(f"edge_count={objectives[1]:g}")
            elif len(objectives) > 2:
                fields.append(f"other_objectives={objectives[1:]}")
            if genes is not None:
                fields.append(f"genes={genes[index]}")
            marker = "  <-- best" if index == best_index else ""
            print(f"  [{index}] {', '.join(fields)}{marker}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Path to the saved .pt report")
    args = parser.parse_args()
    if not args.report.is_file():
        parser.error(f"report not found: {args.report}")

    try:
        import torch
    except ImportError:
        parser.exit(1, "PyTorch is required. Run this with your EvA Python environment.\n")

    report = torch.load(args.report, map_location="cpu", weights_only=True)
    history = report.get("debug_info")
    if not history:
        parser.exit(1, "No debug records found. Run EvA with debug_active=True.\n")

    show_history(history)


if __name__ == "__main__":
    main()
