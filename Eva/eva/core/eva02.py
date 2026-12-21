import math
from contextlib import nullcontext
import torch

from evotorch.core import Problem, SolutionBatch
from evotorch import operators as evo_ops
from evotorch.algorithms import GeneticAlgorithm
from evotorch.logging import StdOutLogger

from eva.core.evattack import EvAttack
from eva.genetic_alg.operators import VariableLengthCrossover
from eva.genetic_alg.operators import MOEADVariableLengthCrossover
from eva.genetic_alg.operators import MOEADR3Crossover
from eva.genetic_alg.operators import R3Crossover
from eva.genetic_alg.rejected_offspring import RejectedOffspringLog
from eva.utils import linear_to_triu_idx, triu_to_linear_idx
import numpy as np
from tqdm import tqdm
from gnn_setup.attacks.prbcd import PRBCD
from gnn_setup.attacks.prbcd_constrained import LRBCD
from eva.utils import pad_random_prefixes
from eva.utils import pad_random_prefixes_by_lambda
import random


def triangular_matrix_index(M, rows):
    indices_all = []
    for row in (rows):
        start_index = (M * (M - 1)) // 2 - ((M - row) * (M - row - 1)) // 2
        if row < M - 1:
            indices = list(range(start_index, start_index + (M - row - 1)))
        else:
            indices = []
        indices_all.extend(indices)
    return indices_all

# Values of algorithm and crossover_method in conf/attack-configs.yaml.
# Each algorithm has its own crossovers: MOEA/D mates neighbours of a subproblem,
# NSGA-II uses a tournament on Pareto rank and crowding distance.
CROSSOVERS = {
    "moead": {
        "variable_length": MOEADVariableLengthCrossover,
        "r3": MOEADR3Crossover,
    },
    "nsga2": {
        "variable_length": VariableLengthCrossover,
        "r3": R3Crossover,
    },
}

class GraphBatchProblem(Problem):
    def __init__(self, attack_class, capacity=1, *args, **kwargs):
        self.capacity = capacity
        self.attack_class = attack_class
        super().__init__(*args, **kwargs)

    def _evaluate_batch(self, solutions: SolutionBatch):
        evaluation_result = []
        start_ind = 0
        while start_ind < len(solutions):
            end_ind = min(start_ind + self.capacity, len(solutions))
            batch = solutions[start_ind:end_ind]

            result = self.attack_class._create_perturbed_graph(
                attr=self.attack_class.attr, adj=self.attack_class.adj,
                perturbation=batch.values, device=self.attack_class.device)

            attr_batch, adj_batch = result

            bulk_eval = self.attack_class.batch_evaluation(
                attr_batch=attr_batch, adj_batch=adj_batch,
                labels_batch=self.attack_class.labels,
                model=self.attack_class.model, mask_attack=self.attack_class.mask_attack)
            edge_counts = (batch.values != -1).sum(dim=1)
            scores = torch.stack((bulk_eval, edge_counts.to(bulk_eval)), dim=1)
            evaluation_result.append(scores)
            start_ind = end_ind
        evaluation_result = torch.cat(evaluation_result, dim=0)
        solutions.set_evals(evaluation_result)

class NSGAIIGeneticAlgorithm(GeneticAlgorithm):
    rejected_offspring_log = None
    def _step(self):
        parent_count = len(self.population)
        candidates = self._make_extended_population(split=False)

        # skip duplicated genes
        seen = set()
        unique_indices = []
        for i, genes in enumerate(candidates.values.detach().cpu().tolist()):
            edge_set = tuple(sorted(edge for edge in genes if edge >= 0))
            '''
            if len(edge_set) < 5:
                continue
            '''
            if edge_set in seen:
                continue
            seen.add(edge_set)
            unique_indices.append(i)

        unique_candidates = candidates.take(unique_indices)
        fronts = unique_candidates.arg_pareto_sort(crowdsort=True).fronts
        survivor_indices = torch.cat(fronts)[:self._popsize]
        self._population = unique_candidates.take(survivor_indices)
        if self.rejected_offspring_log is not None:
            self.rejected_offspring_log.record(self.step_count, candidates, parent_count, survivor_indices, fronts[0])
    '''
    rejected_offspring_log = None

    def _step(self):
        parent_count = len(self.population)
        candidates = self._make_extended_population(split=False)

        fronts = candidates.arg_pareto_sort(crowdsort=True).fronts
        survivor_indices = torch.cat(fronts)[:self._popsize]
        self._population = candidates.take(survivor_indices)
        if self.rejected_offspring_log is not None:
            self.rejected_offspring_log.record(self.step_count, candidates, parent_count, survivor_indices, fronts[0])
    '''

class MOEADGeneticAlgorithm(GeneticAlgorithm):
    def __init__(self, problem, max_len, *, T=5, theta=9, **kwargs):
        super().__init__(problem, **kwargs)
        self._T = T
        self._theta = theta
        self._ep = None
        self._z = None
        self._max_len = max_len

    def init_lamb(self):
        w = torch.linspace(0, 1, self._popsize)
        self._lamb = torch.stack([w, 1-w], dim=1)
        indices = torch.arange(self._popsize)
        start = (indices - self._T // 2).clamp(0, self._popsize - self._T)
        self._neighbors = start[:, None] + torch.arange(self._T)
        return self._lamb, self._neighbors

    def _step(self):
        parent_count = len(self.population)
        parents, children = self._make_extended_population(split=True)
 
        candidates = SolutionBatch.cat([parents, children])
        objectives = candidates.evals[:, :2].clone().float()
        self._lamb = self._lamb.to(objectives.device)
        self._neighbors = self._neighbors.to(objectives.device)


        # update z
        if self._z is None:
            self._update_z(objectives[:parent_count])

        # update EP
        if self._ep is None:
            self._update_ep(parents)

        survivor_indices = torch.arange(parent_count, device=objectives.device)

        # update neighbor
        self._acc_range = (objectives[:parent_count, 0].max() - self._z[0]).clamp_min(1e-6)
        for i in range(len(children)):
            child_idx = parent_count + i
            self._update_z(objectives[child_idx])
            self._update_neighbors(objectives, child_idx, survivor_indices)

        self._population = candidates.take(survivor_indices)
        self._update_ep(children)

    @torch.no_grad()
    def _update_ep(self, candidates):
        if self._ep is not None:
            candidates = SolutionBatch.cat([self._ep, candidates])
    
        # Remove identical chromosomes
        seen = set()
        unique_indices = []
    
        for i, genes in enumerate(
            candidates.values.detach().cpu().tolist()
        ):
            key = tuple(sorted(edge for edge in genes if edge >= 0))
    
            if key in seen:
                continue
    
            seen.add(key)
            unique_indices.append(i)
    
        candidates = candidates.take(unique_indices)
    
        # Pareto sorting with crowding distance
        fronts = candidates.arg_pareto_sort(crowdsort=True).fronts
    
        # Keep at most 512 non-dominated individuals
        self._ep = candidates.take(fronts[0][:self._popsize])

    def _update_z(self, objectives):
        current_z = objectives.reshape(-1, 2).amin(dim=0)
        if self._z is None:
            self._z = current_z.clone()
        else:
            self._z = torch.minimum(self._z, current_z)

    def _update_neighbors(self, objectives, child_index, survivor_indices):
        child = objectives[child_index]
        closest_lamb = self._PBI(child, slice(None)).argmin()
        neighbors = self._neighbors[closest_lamb]
        parents_indices = survivor_indices[neighbors]
        child_score = self._PBI(child, neighbors)
        parent_score = self._PBI(objectives[parents_indices], neighbors)

        improved = child_score < parent_score
        survivor_indices[neighbors[improved]] = child_index


    def _PBI(self, objectives, lamb_index):
        scale = torch.stack([self._acc_range, objectives.new_tensor(float(self._max_len))])
        diff = (objectives - self._z).float() / scale
        direction = self._lamb[lamb_index].to(diff)
        direction = direction / torch.norm(direction, dim=-1, keepdim=True)

        d1 = (diff * direction).sum(dim=-1)
        d2 = torch.norm(diff - d1.unsqueeze(-1) * direction, dim=-1)
        return d1 + self._theta * d2

class EvA02(EvAttack):
    def __init__(self, capacity=1, smart_init=True, rejected_offspring_log_path=None,
                 algorithm="moead", crossover_method="variable_length", theta=9, **kwargs):
        super().__init__(**kwargs)
        if algorithm not in CROSSOVERS:
            raise ValueError(f"unknown algorithm {algorithm!r}, expected one of {list(CROSSOVERS)}")
        if crossover_method not in CROSSOVERS[algorithm]:
            raise ValueError(f"unknown crossover_method {crossover_method!r}, expected one of {list(CROSSOVERS[algorithm])}")
        self.algorithm = algorithm
        self.crossover_method = crossover_method
        self.theta = theta
        self.searcher = None
        self.problem = None
        self.smart_init = smart_init
        self.rejected_offspring_log_path = rejected_offspring_log_path
        self.capacity = capacity
        self.prob_edge = None
        self.modified_edge_index=None
        self.control_nodes = kwargs.get("control_nodes", None)
        print(f'my capacity right now: {capacity}')

    def _unique_and_pad(self, genes):
        unique_edges = torch.unique(genes[genes != -1], sorted=True)
        padded = torch.full_like(genes, -1)
        padded[:unique_edges.numel()] = unique_edges
        return padded

    def find_optimal_perturbation(self, n_perturbations: int, **kwargs):
        evaluate_ga = lambda x: self._evaluate_mo_sparse_perturbation(
            attr=self.attr, adj=self.adj, labels=self.labels,
            mask_attack=self.mask_attack, perturbation=x, model=self.model, device=self.device)

        self.problem = GraphBatchProblem(
            objective_sense=["min", "min"],
            objective_func=evaluate_ga,
            solution_length=n_perturbations,
            dtype=torch.int64,
            bounds=(0, (self.n_nodes * (self.n_nodes - 1)) // 2 - 1), device=self.device,
            capacity=self.capacity, attack_class=self
        )
        crossover_operator = CROSSOVERS[self.algorithm][self.crossover_method](self.problem, tournament_size=self.tournament_size)
        idx_attack = torch.where(self.mask_attack == 1)[0]
        mutation_operator = self._define_mutation_class(self.problem, idx_attack=idx_attack, n_nodes=self.n_nodes)
        
        if self.algorithm == "nsga2":
            self.searcher = NSGAIIGeneticAlgorithm(
                self.problem,
                operators=[crossover_operator, mutation_operator],
                popsize=self.num_population,
                re_evaluate=False
            )
        else:
            self.searcher = MOEADGeneticAlgorithm(
                self.problem,
                operators=[crossover_operator, mutation_operator],
                max_len=n_perturbations,
                theta=self.theta,
                popsize=self.num_population,
                re_evaluate=False
            )
            lamb, neighbors = self.searcher.init_lamb()
            crossover_operator.set_neighbor(lamb, neighbors)
        if self.smart_init:
            if self.control_nodes is not None:
                number_idx_attack = self.mask_attack.sum().item()

                i_j_temp = torch.stack(
                    [torch.tensor(self.idx_attack)[torch.randint(0, number_idx_attack, self.searcher.population.values.shape)],
                     torch.tensor(self.control_nodes)[torch.randint(0, len(self.control_nodes), self.searcher.population.values.shape)]
                ]).permute(1, 2, 0)

                mask_swap = (i_j_temp[:,:,0] > i_j_temp[:, :, 1])
                i_j_temp[mask_swap] = i_j_temp[mask_swap][:, [1, 0]]
                mask_equal = (i_j_temp[:,:,0] == i_j_temp[:, :, 1])
                i_j_temp[mask_equal] = torch.tensor([idx_attack[0], idx_attack[1]])
                new_pop = triu_to_linear_idx(self.n_nodes, i_j_temp[:, :, 0], i_j_temp[:, :, 1])
            else:
                number_idx_attack = self.mask_attack.sum().item()

                i_j_temp = torch.stack(
                    [torch.tensor(self.idx_attack)[torch.randint(0, number_idx_attack, self.searcher.population.values.shape)],
                    torch.randint(0, self.n_nodes, self.searcher.population.values.shape)
                ]).permute(1, 2, 0)

                mask_swap = (i_j_temp[:,:,0] > i_j_temp[:, :, 1])
                i_j_temp[mask_swap] = i_j_temp[mask_swap][:, [1, 0]]
                mask_equal = (i_j_temp[:,:,0] == i_j_temp[:, :, 1])
                i_j_temp[mask_equal] = torch.tensor([idx_attack[0], idx_attack[1]])
                new_pop = triu_to_linear_idx(self.n_nodes, i_j_temp[:, :, 0], i_j_temp[:, :, 1])
        else:
            num_possible_edges = self.n_nodes * (self.n_nodes - 1) // 2
            edge_ids = range(num_possible_edges)
        
            new_pop = torch.tensor(
                [random.sample(edge_ids, n_perturbations) for _ in range(self.num_population)], dtype=self.searcher.population.values.dtype,
                device=self.searcher.population.values.device,
            )
        
        if self.algorithm == "nsga2":
            initial_values = pad_random_prefixes(new_pop)  # uniform random lengths
        else:
            initial_values = pad_random_prefixes_by_lambda(new_pop, lamb)  # length follows each subproblem's lambda
        # initial_values = torch.stack([self._unique_and_pad(row) for row in initial_values])

        self.searcher.population.set_values(initial_values)

        logger = StdOutLogger(self.searcher, interval=self.stdout_interval)

        print(self.mutation_method, type(mutation_operator).__name__)
        print("algorithm:", self.algorithm, type(self.searcher).__name__,
              "| crossover:", self.crossover_method, type(crossover_operator).__name__,
              "| theta:", self.theta if self.algorithm == "moead" else "unused")

        if self.debug_active:
            self.debug_info.append({
                "step": -1,
                "population": self.searcher.population.values.detach().cpu().clone(),
                "evals": None,
            })
        
        log_context = nullcontext()
        if self.rejected_offspring_log_path is not None:
            log_context = RejectedOffspringLog(
                self.rejected_offspring_log_path,
                genome_width=n_perturbations,
                max_gene=(self.n_nodes * (self.n_nodes - 1)) // 2 - 1,
            )
        with log_context as rejected_log:
            self.searcher.rejected_offspring_log = rejected_log
            try:
                if rejected_log is not None:
                    self.rejected_offspring_log_path = rejected_log.path
                    print(f"Rejected offspring log: {rejected_log.path}")
                for i in range(self.n_steps):
                    self.searcher.step()
                    population = self.searcher.population
                    if self.debug_active:
                        self.debug_info.append({
                            "step": i,
                            "population": population.values.detach().cpu().clone(),
                            "evals": population.evals[:, :2].detach().cpu().clone(),
                        })
                    mutation_operator.update_locals(population)
            finally:
                self.searcher.rejected_offspring_log = None
        
        # Keep the Pareto front, shortest first: MOEA/D's external archive (EP), or the first
        # front of NSGA-II's final population. The returned attack is its member with the lowest
        # accuracy (ties: fewer edges).
        if self.algorithm == "nsga2":
            population = self.searcher.population
            ep = population.take(population.arg_pareto_sort().fronts[0])
        else:
            ep = self.searcher._ep
        ep_values = ep.values.detach()
        ep_evals = ep.evals[:, :2].detach()
        order = torch.argsort(ep_evals[:, 1] * 2 + ep_evals[:, 0], stable=True)  # by length, then accuracy
        ep_values, ep_evals = ep_values[order], ep_evals[order]
        self.pareto_front = {
            "perturbations": ep_values.cpu().clone(),   # padded with -1, linear upper-triangular indices
            "accuracy": ep_evals[:, 0].cpu().clone(),
            "n_edges": torch.tensor([len(torch.unique(g[g >= 0])) for g in ep_values]),
        }
        best_idx = min(
            range(len(ep_evals)),
            key=lambda i: (ep_evals[i, 0].item(), ep_evals[i, 1].item()),
        )
        return ep_values[best_idx]

    def _create_perturbed_graph(self, attr, adj, perturbation, device=None):
        perturbation_serial = perturbation.reshape(-1, )
        perturbation_serial = perturbation_serial[perturbation_serial >= 0]

        perturbation_rows, perturbation_cols = linear_to_triu_idx(self.n_nodes, perturbation_serial)

        if perturbation.ndim == 1:
            perturbation_layer_idx_count = torch.tensor([(perturbation >= 0).sum().item()])
        else:
            perturbation_layer_idx_count = (perturbation >= 0).sum(dim=1)

        perturbation_layer_idx = torch.concat([
            torch.ones(size=(perturbation_layer_idx_count[i],), dtype=torch.long) * i
            for i in range(perturbation_layer_idx_count.shape[0])
        ]).to(perturbation.device)
        pert_matrix = torch.sparse_coo_tensor(
            indices=torch.stack(
                [
                    torch.cat([perturbation_rows, perturbation_cols]),
                    torch.cat([perturbation_cols, perturbation_rows]),
                    torch.cat([perturbation_layer_idx, perturbation_layer_idx]),
                ]),
            values=torch.ones_like(torch.cat([perturbation_rows, perturbation_cols])),
            size=(self.n_nodes, self.n_nodes, perturbation_layer_idx_count.shape[0],)
        ).coalesce()

        new_values = torch.where(pert_matrix.values() > 0, torch.tensor(1., device=attr.device), torch.tensor(0., device=pert_matrix.device))
        pert_matrix = torch.sparse_coo_tensor(indices=pert_matrix.indices(), values=new_values, size=pert_matrix.size(), device=pert_matrix.device).coalesce()

        broadcasted_adj = (torch.stack([adj] * pert_matrix.shape[-1], dim=-1)).coalesce()
        pert_adjs = ((broadcasted_adj + pert_matrix) - (broadcasted_adj * pert_matrix * 2)).coalesce()

        batch_pert_indices = pert_adjs.coalesce().indices()[:2, :] + pert_adjs.coalesce().indices()[2, :] * self.n_nodes
        pert_adjs_batch = torch.sparse_coo_tensor(
            indices=batch_pert_indices,
            values=pert_adjs.coalesce().values(),
            size=(self.n_nodes * perturbation_layer_idx_count.shape[0], self.n_nodes * perturbation_layer_idx_count.shape[0])
        ).coalesce()
        if perturbation.ndim == 1:
            pert_attr_batch = attr
        else:
            pert_attr_batch = attr.repeat(perturbation_layer_idx_count.shape[0], 1)

        return pert_attr_batch, pert_adjs_batch

    def batch_evaluation(self, attr_batch, adj_batch, labels_batch, model, mask_attack):
        model.eval()

        with torch.no_grad():
            pred = model(attr_batch, adj_batch).argmax(dim=-1)
        torch.cuda.empty_cache()
        pred_batch = pred.reshape(-1, self.n_nodes)
        del pred
        torch.cuda.empty_cache()
        hits = (pred_batch == labels_batch)
        hits_masked = hits[:, mask_attack]

        accs = hits_masked.float().mean(dim=1)
        return accs


class SparseSmoothingModel(torch.nn.Module):

    def __init__(self, model, attr):
        super().__init__()
        self.model = model
        self.attr = attr

    def forward(self, attr_idx, edge_idx, n, d):
        batch_size = n // self.attr.shape[0]
        return self.model(self.attr.repeat(batch_size, 1), (edge_idx, None))
