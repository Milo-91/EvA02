"""Summarize EvA02 offspring generation and rejection from a SQLite report."""

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3


def summarize(connection, *, threshold=120, step=None):
    where = "" if step is None else "WHERE step = ?"
    front1_where = "WHERE front1 = 1" if step is None else "WHERE step = ? AND front1 = 1"
    params = () if step is None else (step,)
    generations, generated, rejected = connection.execute(
        f"SELECT COUNT(*), SUM(generated), SUM(rejected) FROM generations {where}", params,
    ).fetchone()
    if not generations:
        raise ValueError("no completed generations in the report" if step is None else f"step {step} is not recorded")

    long_generated = connection.execute(
        f"SELECT COALESCE(SUM(CASE WHEN length > ? THEN count ELSE 0 END), 0) FROM offspring_lengths {where}",
        (threshold, *params),
    ).fetchone()[0]
    long_rejected, long_duplicates = connection.execute(
        f"""
        SELECT COALESCE(SUM(length > ?), 0),
               COALESCE(SUM(length > ? AND unique_gene_count < length), 0)
        FROM rejected_offspring {where}
        """,
        (threshold, threshold, *params),
    ).fetchone()
    front1_lengths = dict(connection.execute(
        f"""
        SELECT length, COUNT(*)
        FROM rejected_offspring {front1_where}
        GROUP BY length ORDER BY length
        """,
        params,
    ))
    return {
        "generations": generations, "generated": generated, "rejected": rejected,
        "long_generated": long_generated, "long_rejected": long_rejected,
        "long_duplicates": long_duplicates, "front1_lengths": front1_lengths,
    }


def describe_ratio(count, total):
    return f"{count:,}/{total:,} ({count / total:.2%})" if total else f"{count:,}/{total:,} (n/a)"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Path to an EvA02 .rejected.sqlite3 report")
    parser.add_argument("--step", type=int, help="Summarize one step (default: all completed steps)")
    parser.add_argument("--long-threshold", type=int, default=120,
                        help="Long offspring have length greater than this value (default: 120)")
    args = parser.parse_args()
    if args.long_threshold < 0:
        parser.error("--long-threshold must be nonnegative")
    try:
        with closing(sqlite3.connect(args.report.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
            connection.execute("BEGIN")
            stats = summarize(connection, threshold=args.long_threshold, step=args.step)
    except (sqlite3.Error, ValueError) as exc:
        parser.exit(1, f"Cannot analyze offspring log: {exc}\n")

    threshold = args.long_threshold
    generated, rejected = stats["generated"], stats["rejected"]
    long_generated, long_rejected = stats["long_generated"], stats["long_rejected"]
    front1_lengths = stats["front1_lengths"]
    front1_count = sum(front1_lengths.values())
    print(f"Completed generations: {stats['generations']:,}")
    print(f"Generated long (len > {threshold}):   {describe_ratio(long_generated, generated)}")
    print(f"Generated short (len <= {threshold}): {describe_ratio(generated - long_generated, generated)}")
    print(f"Rejected long:  {describe_ratio(long_rejected, long_generated)}")
    print(f"Rejected short: {describe_ratio(rejected - long_rejected, generated - long_generated)}")
    print(f"Rejected long with duplicate genes: {describe_ratio(stats['long_duplicates'], long_rejected)}")
    print(f"Front 1 among rejected offspring:   {describe_ratio(front1_count, rejected)}")
    if front1_lengths:
        long_front1 = sum(count for length, count in front1_lengths.items() if length > threshold)
        print(f"Long among rejected Front 1 offspring: {describe_ratio(long_front1, front1_count)}")
        print("Length distribution of rejected Front 1 offspring (length: count)")
        for length, count in front1_lengths.items():
            print(f"  {length:4d}: {count:,}")


if __name__ == "__main__":
    main()
