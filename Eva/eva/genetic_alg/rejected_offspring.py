"""Write per-generation offspring diagnostics to a separate SQLite report."""

from collections import Counter
from pathlib import Path
import sqlite3
from uuid import uuid4
import zlib

import numpy as np


class RejectedOffspringLog:
    def __init__(self, path, *, genome_width, max_gene):
        self.path = Path(path)
        self.genome_width = genome_width
        self.gene_dtype = np.dtype("<i4" if max_gene <= np.iinfo(np.int32).max else "<i8")

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.path.touch(exist_ok=False)
        except FileExistsError:
            self.path = self.path.with_name(f"{self.path.stem}-{uuid4().hex[:12]}{self.path.suffix}")
            self.path.touch(exist_ok=False)
        connection = sqlite3.connect(self.path)
        try:
            connection.executescript("""
                CREATE TABLE metadata (genome_width INTEGER, gene_dtype TEXT);
                CREATE TABLE generations (
                    step INTEGER PRIMARY KEY, generated INTEGER, rejected INTEGER
                );
                CREATE TABLE offspring_lengths (
                    step INTEGER, length INTEGER, count INTEGER, PRIMARY KEY (step, length)
                );
                CREATE TABLE rejected_offspring (
                    step INTEGER, child_index INTEGER, accuracy REAL, length INTEGER,
                    unique_gene_count INTEGER, front1 INTEGER, genes BLOB,
                    PRIMARY KEY (step, child_index)
                );
                PRAGMA user_version = 1;
            """)
            with connection:
                connection.execute("INSERT INTO metadata VALUES (?, ?)", (self.genome_width, self.gene_dtype.str))
        except BaseException:
            connection.close()
            raise
        self.connection = connection
        return self

    def __exit__(self, *_):
        self.connection.close()

    def record(self, step, candidates, parent_count, survivor_indices, first_front):
        # EvoTorch concatenates parents first, then the evaluated children.
        scores = candidates.evals[parent_count:, :2].detach().cpu().numpy()
        lengths = scores[:, 1].astype(int)
        generated = len(lengths)
        survivor_mask = self._child_mask(survivor_indices, parent_count, generated)
        front1_mask = self._child_mask(first_front, parent_count, generated)
        rejected_ids = np.flatnonzero(~survivor_mask)
        genes = candidates.values[(rejected_ids + parent_count).tolist()].detach().cpu().numpy()

        rejected_rows = []
        for child_id, row in zip(rejected_ids, genes, strict=True):
            occupied = np.flatnonzero(row != -1)
            # Preserve order, duplicates, and internal padding. Trim only trailing padding.
            end = occupied[-1] + 1 if len(occupied) else 0
            packed = zlib.compress(row[:end].astype(self.gene_dtype, copy=False).tobytes(), level=1)
            rejected_rows.append((
                step, int(child_id), float(scores[child_id, 0]), int(lengths[child_id]),
                len(set(row[occupied].tolist())), int(front1_mask[child_id]), packed,
            ))

        with self.connection:
            self.connection.execute("INSERT INTO generations VALUES (?, ?, ?)", (step, generated, len(rejected_rows)))
            self.connection.executemany(
                "INSERT INTO offspring_lengths VALUES (?, ?, ?)",
                [(step, length, count) for length, count in Counter(lengths.tolist()).items()],
            )
            self.connection.executemany(
                "INSERT INTO rejected_offspring VALUES (?, ?, ?, ?, ?, ?, ?)", rejected_rows,
            )

    @staticmethod
    def _child_mask(indices, parent_count, child_count):
        mask = np.zeros(child_count, dtype=bool)
        child_indices = indices.detach().cpu().numpy() - parent_count
        mask[child_indices[child_indices >= 0]] = True
        return mask
