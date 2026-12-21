from typing import Optional

import numpy as np
import torch

from eva.genetic_alg.operators import PackedCrossover, nsga2_survivors
from eva.genetic_alg.population import PackedPopulation


class PackedProblem:
    """Evaluate packed batches. The callback supplies one score per genome in order."""

    def __init__(self, evaluate_batch, *, capacity=1):
        if not callable(evaluate_batch):
            raise TypeError("evaluate_batch must be callable")
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self.capacity = capacity
        self.evaluate_batch = evaluate_batch

    def evaluate(self, population: PackedPopulation) -> torch.Tensor:
        if len(population) == 0:
            return torch.empty(0, device=population.genes.device)
        scores = []
        for start in range(0, len(population), self.capacity):
            stop = min(start + self.capacity, len(population))
            batch = population.select(range(start, stop))
            scores.append(_external_scores(batch, self.evaluate_batch(batch)))
        return torch.cat(scores)


def _external_scores(population, scores):
    """Read one externally evaluated, real-valued score per genome."""
    if not isinstance(scores, torch.Tensor):
        scores = np.asarray(scores)
    scores = torch.as_tensor(scores, device=population.genes.device).detach()
    if scores.shape != (len(population),) or scores.is_complex() or not scores.isfinite().all():
        raise ValueError("expected one finite real score per individual")
    return scores


class PackedPopulationSearcher:
    """Track NSGA-II survivors of externally scored populations.

    Generation zero is the supplied population. Each step pools the current
    population with the supplied offspring, minimizing gene count and score.
    The population size stays equal to the initial number of individuals.
    """

    def __init__(self, population: PackedPopulation, scores):
        self.scores = _external_scores(population, scores).clone()
        self.population = PackedPopulation(population.genes.clone(), population.offsets.clone())
        self.generation = 0

    def step(self, offspring: PackedPopulation, offspring_scores):
        """Advance one generation and return its packed population and aligned scores."""
        parents = self.population
        if offspring.genes.device != parents.genes.device:
            raise ValueError("parents and offspring must be on the same device")
        offspring_scores = _external_scores(offspring, offspring_scores)

        # Both populations start their offsets at zero. Keep the shared boundary once.
        genes = torch.cat((parents.genes, offspring.genes))
        offsets = torch.cat((parents.offsets, offspring.offsets[1:] + parents.genes.numel()))
        candidates = PackedPopulation(genes, offsets)
        scores = torch.cat((self.scores, offspring_scores))
        self.population, self.scores = nsga2_survivors(candidates, scores, len(parents))
        self.generation += 1
        return self.population, self.scores


class PackedGeneticAlgorithm(PackedPopulationSearcher):
    """Generational GA over packed integer genomes.

    Supply a packed problem to evaluate the initial population and the new
    children in each step(). Alternatively, supply scores explicitly for
    generation zero and for each step(children, scores). Parent scores are
    reused until the corresponding individuals are replaced.
    """

    def __init__(self, population, scores=None, *, problem: Optional[PackedProblem] = None,
                 tournament_size=2, p_c=0.5, generator=None, operators=None):
        if len(population) == 0 or (population.offsets.diff() == 0).any():
            raise ValueError("initial population must contain nonempty genomes")
        if not isinstance(tournament_size, int) or tournament_size < 1:
            raise ValueError("tournament_size must be a positive integer")
        if not 0 <= p_c <= 1:
            raise ValueError("p_c must be between 0 and 1")
        self.problem = problem
        if scores is None:
            if problem is None:
                raise ValueError("provide initial scores or a packed problem")
            population = population.unique_genes()
            scores = problem.evaluate(population)
        super().__init__(population, scores)
        self.tournament_size = tournament_size
        # A supplied sequence defines the entire pipeline, including crossover.
        self.p_c = p_c
        self.operators = None if operators is None else tuple(operators)
        if self.operators is not None and not all(callable(operator) for operator in self.operators):
            raise TypeError("each packed operator must be callable")
        self.generator = generator

    def make_offspring(self) -> PackedPopulation:
        """Sample parents with replacement and produce two children per mating."""
        size = len(self.population)
        device = self.scores.device
        # EvoTorch rounds an odd population up to an even number of tournaments.
        n_parents = size + size % 2
        contestants = torch.randint(
            size, (n_parents, self.tournament_size), device=device, generator=self.generator
        )
        # Same ordering as centered utility for a minimization problem.
        # Integer ranks also work for a single parent and for tied scores.
        worst_to_best = self.scores.argsort(descending=True)
        ranks = torch.empty_like(worst_to_best)
        ranks[worst_to_best] = torch.arange(size, device=device)
        winning_slots = ranks[contestants].argmax(dim=1, keepdim=True)
        winners = contestants.gather(1, winning_slots).flatten()
        batch = self.population.select(winners.tolist()).unique_genes()
        operators = self.operators
        if operators is None:
            operators = (PackedCrossover(self.p_c, generator=self.generator),)
        for operator in operators:
            batch = operator(batch)
            if not isinstance(batch, PackedPopulation):
                raise TypeError("each operator must return a PackedPopulation")
            batch = batch.unique_genes()
        return batch

    def step(self, offspring: Optional[PackedPopulation] = None, offspring_scores=None):
        """Generate and evaluate children, or accept an explicitly evaluated batch."""
        if offspring is None:
            if offspring_scores is not None or self.problem is None:
                raise ValueError("step() requires a packed problem, or supply offspring and scores")
            offspring = self.make_offspring()
        if (offspring.offsets.diff() == 0).any():
            raise ValueError("offspring genomes must be nonempty")
        if offspring_scores is None:
            if self.problem is None:
                raise ValueError("provide offspring scores or a packed problem")
            offspring_scores = self.problem.evaluate(offspring)
        return super().step(offspring, offspring_scores)
