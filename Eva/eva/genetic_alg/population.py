import torch


class PackedPopulation:
    """Integer genomes stored in one flat tensor and delimited by offsets."""

    def __init__(self, genes, offsets):
        if genes.ndim != 1 or genes.dtype != torch.long:
            raise ValueError("genes must be a 1-D int64 tensor")
        if offsets.ndim != 1 or offsets.dtype != torch.long or not offsets.numel():
            raise ValueError("offsets must be a nonempty 1-D int64 tensor")
        if offsets.device != genes.device:
            raise ValueError("genes and offsets must be on the same device")
        if offsets[0] != 0 or offsets[-1] != genes.numel() or (offsets.diff() < 0).any():
            raise ValueError("offsets must increase monotonically from zero to len(genes)")
        self.genes = genes
        self.offsets = offsets
        self.evals = None

    def set_evals(self, scores: torch.Tensor) -> None:
        """Store a detached copy of one finite, real score per individual."""
        if scores.shape != (len(self),):
            raise ValueError("expected one score per individual in a 1-D tensor")
        if scores.is_complex() or not scores.isfinite().all():
            raise ValueError("scores must be finite and real")
        self.evals = scores.detach().to(device=self.genes.device, copy=True)

    @classmethod
    def from_individuals(cls, individuals, *, device=None):
        """Pack sequences in order, retaining duplicate genes and empty genomes."""
        rows = [torch.as_tensor(row, dtype=torch.long, device=device) for row in individuals]
        if any(row.ndim != 1 for row in rows):
            raise ValueError("each individual must be a 1-D sequence")
        genes = torch.cat(rows) if rows else torch.empty(0, dtype=torch.long, device=device)
        lengths = genes.new_tensor([row.numel() for row in rows])
        offsets = torch.cat((genes.new_zeros(1), lengths.cumsum(0)))
        return cls(genes, offsets)

    def __len__(self):
        return self.offsets.numel() - 1

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("individual index out of range")
        return self.genes[self.offsets[index]:self.offsets[index + 1]]

    def select(self, indices):
        """Return a new packed population in the requested order."""
        indices = list(indices)
        result = self.from_individuals((self[i] for i in indices), device=self.genes.device)
        if self.evals is not None:
            result.evals = self.evals[indices]
        return result

    def unique_genes(self):
        """Keep the first occurrence of each gene within each individual."""
        device = self.genes.device
        owners = torch.arange(len(self), device=device).repeat_interleave(self.offsets.diff())
        pairs = torch.stack((owners, self.genes), dim=1)
        if not self.genes.numel():
            return PackedPopulation(self.genes.clone(), self.offsets.clone())
        unique_pairs, groups = torch.unique(pairs, dim=0, return_inverse=True)
        positions = torch.arange(self.genes.numel(), device=device)
        first = positions.new_full((len(unique_pairs),), self.genes.numel())
        first.scatter_reduce_(0, groups, positions, reduce="amin")
        keep = positions == first[groups]
        # The prefix sum translates every old boundary into its new position.
        prefix = torch.cat((self.offsets.new_zeros(1), keep.cumsum(0)))
        return PackedPopulation(self.genes[keep], prefix[self.offsets])
