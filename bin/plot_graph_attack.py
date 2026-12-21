"""Draw cora_ml with the split roles, and compare test predictions before/after an attack.

Examples:
  # clean graph only
  .venv/bin/python bin/plot_graph_attack.py --split cora_ml-21ed3d97cc
  # EvA (one solution) and EvA02 (solutions picked from the Pareto front by edge count)
  .venv/bin/python bin/plot_graph_attack.py --attack <EvA .pt> --attack <EvA02 .pt> --lengths 20 60 100 150

An attack file may be a path, a bare file name (searched in data/logs and its date folders) or a glob.
EvA02 files saved before pareto_front existed: the front is rebuilt from debug_info (every generation's population).
Outputs go to data/logs/<today>/graph_plots/.
"""
import argparse
import glob
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "Eva"), os.path.join(ROOT, "GNNSetup")]
from gnn_setup.utils.configs_manager import refine_model_configs  # noqa: E402
from gnn_setup.setups.data import load_dataset_split, load_dataset, load_attr_adj  # noqa: E402
from gnn_setup.setups.models import load_trained_model  # noqa: E402
from gnn_setup.utils.storage import dated_dir  # noqa: E402
from eva.utils import linear_to_triu_idx, triu_to_linear_idx  # noqa: E402

# Colours: categorical slots 1-3 for the labelled roles, gray for unlabeled; status palette for outcomes.
ROLE_STYLE = {  # name: (colour, size, zorder)
    "unlabeled": ("#c8c8c8", 4, 1),
    "training": ("#257de0", 18, 3),
    "validation": ("#f47230", 18, 3),
    "test": ("#00b894", 18, 4),
}
OUTCOME_STYLE = {  # name: (colour, marker, size, label)
    "correct": ("#0aac23", "o", 16, "correct before and after"),
    "already_wrong": ("#f18a59", "s", 18, "wrong before attack"),
    "flipped": ("#dc3c3d", "X", 46, "flipped to wrong by attack"),
    "recovered": ("#257de0", "^", 30, "wrong before, correct after"),
}
EDGE_GRAY, ADDED, REMOVED = "#bdbdbd", "#dc3c3d", "#257de0"


def find_file(name):
    if os.path.exists(name):
        return name
    hits = glob.glob(name) or glob.glob(os.path.join(ROOT, "data/logs", name)) or \
        glob.glob(os.path.join(ROOT, "data/logs", "*", name))
    if not hits:
        raise FileNotFoundError(name)
    return max(hits, key=os.path.getmtime)


def load_setup(split, device):
    ds, _ = load_dataset("cora_ml", os.path.join(ROOT, "data/dataset"))
    sp = load_dataset_split(dataset_name="cora_ml", split_name=split + ".pt",
                            dataset_root=os.path.join(ROOT, "data/dataset"),
                            splits_root=os.path.join(ROOT, "data/splits"), device=device)
    ix = {k: sp[k].to(device) for k in ("training_idx", "validation_idx", "unlabeled_idx", "test_idx")}
    md = yaml.safe_load(open(os.path.join(ROOT, "conf/model-configs.yaml")))["configs"]
    mc = refine_model_configs(model_name="GCN", model_defaults=md, model_configs=None, dataset_info=sp["dataset_info"])
    mi = load_trained_model(model_name="GCN", model_configs=mc, dataset=ds, dataset_info=sp["dataset_info"],
                            split_name=sp["split_name"], inductive=True,
                            model_root=os.path.join(ROOT, "data/models"), device=device, **ix)
    attr, adj = load_attr_adj(ds, ix["test_idx"], device=device)  # same graph the attacks use
    return ds, ix, mi["model"].to(device).eval(), attr, adj.coalesce()


def edge_list(adj):
    i = adj.indices()[:, adj.values() != 0]
    return i[:, i[0] < i[1]].T.cpu().numpy()


def layout(n, edges, seed):
    cache = os.path.join(ROOT, "data/logs", f"cora_ml_layout_seed{seed}.npy")
    if os.path.exists(cache):
        return np.load(cache)
    t = time.time()
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(map(tuple, edges))
    pos = nx.spring_layout(g, k=1.5 / np.sqrt(n), iterations=300, seed=seed)
    pos = np.array([pos[i] for i in range(n)])
    np.save(cache, pos)
    print(f"layout computed in {time.time() - t:.0f}s, cached at {cache}")
    return pos


@torch.no_grad()
def predict(model, attr, adj):
    return model(attr, adj).argmax(-1)


def perturb(adj, genes, n):
    """Flip the edges given as linear upper-triangular indices (-1 = padding)."""
    g = torch.unique(genes[genes >= 0]).to(adj.device)
    r, c = linear_to_triu_idx(n, g)
    flip = torch.sparse_coo_tensor(torch.stack([torch.cat([r, c]), torch.cat([c, r])]),
                                   torch.ones(2 * len(g), device=adj.device), adj.shape).coalesce()
    return (adj + flip - 2 * adj * flip).coalesce()


def rebuild_front(debug_info):
    """Best (lowest accuracy) individual for each unique edge count over all generations, then non-dominated."""
    best = {}
    for h in debug_info:
        if h.get("evals") is None:
            continue
        pop, acc = h["population"], h["evals"][:, 0]
        s = pop.sort(1).values
        u = ((s[:, 1:] != s[:, :-1]) & (s[:, 1:] >= 0)).sum(1) + (s[:, 0] >= 0)
        for L in torch.unique(u).tolist():
            m = (u == L).nonzero().flatten()
            k = m[acc[m].argmin()]
            if L not in best or acc[k] < best[L][0]:
                best[L] = (acc[k].item(), pop[k].clone())
    lengths, accs, genes, cur = [], [], [], 2.0
    for L in sorted(best):
        if best[L][0] < cur:  # keep only non-dominated
            cur = best[L][0]
            lengths.append(L); accs.append(best[L][0]); genes.append(best[L][1])
    width = max(len(g) for g in genes)
    pad = torch.full((len(genes), width), -1, dtype=torch.long)
    for i, g in enumerate(genes):
        pad[i, :len(g)] = g
    return {"perturbations": pad, "accuracy": torch.tensor(accs), "n_edges": torch.tensor(lengths)}


def solutions_of(path, adj, n, lengths):
    d = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    name, eps = d["attack_name"], d["epsilon"]
    if name != "EvA02":
        diff = (d["pert_adj"].to(adj.device) - adj).coalesce()
        i = diff.indices()[:, (diff.values() != 0) & (diff.indices()[0] < diff.indices()[1])]
        genes = triu_to_linear_idx(n, i[0], i[1])
        return name, eps, [(len(genes), d["pert_acc"], genes)]
    front = d.get("pareto_front")
    if front is None:
        print(f"{os.path.basename(path)}: no pareto_front stored, rebuilding it from debug_info")
        front = rebuild_front(d["debug_info"])
    ne, acc = front["n_edges"], front["accuracy"]
    print(f"{name} front: {len(ne)} solutions, {int(ne.min())}-{int(ne.max())} edges")
    out = []
    for L in lengths or [int(ne.max())]:
        ok = (ne <= L).nonzero().flatten()
        if len(ok) == 0:
            print(f"  no solution with <= {L} edges"); continue
        k = ok[acc[ok].argmin()]
        if any(int(ne[k]) == o[0] for o in out):
            continue
        out.append((int(ne[k]), float(acc[k]), front["perturbations"][k]))
    return name, eps, out


def outcomes(clean_pred, pert_pred, y, test):
    c0, c1 = clean_pred[test] == y[test], pert_pred[test] == y[test]
    return {"correct": c0 & c1, "already_wrong": ~c0 & ~c1, "flipped": c0 & ~c1, "recovered": ~c0 & c1}


def draw_edges(ax, pos, edges, colour, width, alpha, style="solid", z=0):
    if len(edges):
        ax.add_collection(LineCollection(pos[edges], colors=colour, linewidths=width, alpha=alpha,
                                         linestyles=style, zorder=z))


def finish(ax, pos):
    ax.set_xlim(pos[:, 0].min() - .03, pos[:, 0].max() + .03)
    ax.set_ylim(pos[:, 1].min() - .03, pos[:, 1].max() + .03)
    ax.set_aspect("equal"); ax.axis("off")


def plot_roles(pos, edges, ix, n, out):
    fig, ax = plt.subplots(figsize=(11, 11))
    draw_edges(ax, pos, edges, EDGE_GRAY, .25, .5)
    role = np.array(["unlabeled"] * n, dtype=object)
    for r in ("training", "validation", "test"):
        role[ix[r + "_idx"].cpu().numpy()] = r
    handles = []
    for r, (col, s, z) in ROLE_STYLE.items():
        m = role == r
        ax.scatter(*pos[m].T, s=s, c=col, linewidths=0, zorder=z)
        handles.append(Line2D([], [], marker="o", ls="", color=col, markersize=7, label=f"{r} ({m.sum()})"))
    ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=11)
    ax.set_title("cora_ml", fontsize=15)
    finish(ax, pos)
    fig.savefig(out, dpi=200, bbox_inches="tight"); plt.close(fig)
    print("saved", out)


def panel(ax, pos, edges, test, oc, added, removed, label, full):
    if full:
        draw_edges(ax, pos, edges, EDGE_GRAY, .25, .45)
        others = np.setdiff1d(np.arange(len(pos)), test)
        ax.scatter(*pos[others].T, s=3, c="#d6d6d6", linewidths=0, zorder=1)
    draw_edges(ax, pos, removed, REMOVED, .9, .8, "dashed", 2)
    draw_edges(ax, pos, added, ADDED, .7, .7, "solid", 2)
    if not full and (len(added) or len(removed)):  # endpoints outside the test set
        ends = np.setdiff1d(np.unique(np.concatenate([a.ravel() for a in (added, removed) if len(a)])), test)
        ax.scatter(*pos[ends].T, s=5, c="#9e9e9e", linewidths=0, zorder=2)
    for k, (col, mk, s, _) in OUTCOME_STYLE.items():
        m = test[oc[k].cpu().numpy()]
        ax.scatter(*pos[m].T, s=s * (1.4 if full else 1.8), c=col, marker=mk, linewidths=0, zorder=5 if k == "flipped" else 4)
    ax.text(.5, -.01, label, transform=ax.transAxes, ha="center", va="top", fontsize=12)
    finish(ax, pos)


def legend(fig, oc_counts=None):
    h = [Line2D([], [], marker=mk, ls="", color=col, markersize=8, label=lab) for col, mk, _, lab in OUTCOME_STYLE.values()]
    h += [Line2D([], [], color=ADDED, lw=1.5, label="edge added by attack"),
          Line2D([], [], color=REMOVED, lw=1.5, ls="--", label="edge removed by attack"),
          Line2D([], [], marker="o", ls="", color="#bdbdbd", markersize=5, label="non-test node")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=11, bbox_to_anchor=(.5, -.02))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="cora_ml-21ed3d97cc")
    ap.add_argument("--attack", action="append", default=[], help="attack .pt (repeatable)")
    ap.add_argument("--lengths", type=int, nargs="*", default=[], help="EvA02: max edge counts to draw")
    ap.add_argument("--seed", type=int, default=0, help="layout seed")
    ap.add_argument("-o", "--outdir", default=None)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = a.outdir or os.path.join(dated_dir(os.path.join(ROOT, "data/logs")), "graph_plots")
    os.makedirs(out, exist_ok=True)

    ds, ix, model, attr, adj = load_setup(a.split, dev)
    n, y, test_t = attr.shape[0], ds.y.to(dev), ix["test_idx"]
    test = test_t.cpu().numpy()
    edges = edge_list(adj)
    pos = layout(n, edges, a.seed)
    tag = a.split.replace("cora_ml-", "")
    plot_roles(pos, edges, ix, n, os.path.join(out, f"{tag}_roles.png"))

    clean = predict(model, attr, adj)
    print(f"clean test accuracy {(clean[test_t] == y[test_t]).float().mean():.4f}")
    for f in a.attack:
        path = find_file(f)
        name, eps, sols = solutions_of(path, adj, n, a.lengths)
        stem = f"{tag}_{name}_eps{eps}_{os.path.basename(path).split('--')[-1].replace('.pt', '')}"
        oc0 = outcomes(clean, clean, y, test_t)
        results = []
        for L, stored_acc, genes in sols:
            p_adj = perturb(adj, genes, n)
            pred = predict(model, attr, p_adj)
            acc = (pred[test_t] == y[test_t]).float().mean().item()
            print(f"  {name} {L} edges: accuracy {acc:.4f} (stored {stored_acc:.4f})")
            diff = (p_adj - adj).coalesce()
            e = diff.indices()[:, diff.indices()[0] < diff.indices()[1]]
            v = diff.values()[diff.indices()[0] < diff.indices()[1]]
            results.append((L, outcomes(clean, pred, y, test_t), e[:, v > 0].T.cpu().numpy(), e[:, v < 0].T.cpu().numpy(), acc))

        none = np.zeros((0, 2), dtype=int)
        clean_acc = (clean[test_t] == y[test_t]).float().mean().item()
        for full in (True, False):
            kind = "full" if full else "test"
            # one figure per solution: clean vs attacked
            for L, oc, added, removed, acc in results:
                fig, axs = plt.subplots(1, 2, figsize=(20, 10.5))
                panel(axs[0], pos, edges, test, oc0, none, none, f"clean   acc {clean_acc:.3f}", full)
                panel(axs[1], pos, edges, test, oc, added, removed, f"{name}, {L} edges   acc {acc:.3f}", full)
                fig.suptitle(f"ε = {eps}", fontsize=17); legend(fig)
                fn = os.path.join(out, f"{stem}_{kind}_{L}edges.png")
                fig.savefig(fn, dpi=170, bbox_inches="tight"); plt.close(fig); print("saved", fn)
            # all chosen lengths side by side
            if len(results) > 1:
                fig, axs = plt.subplots(1, len(results) + 1, figsize=(7 * (len(results) + 1), 7.6))
                panel(axs[0], pos, edges, test, oc0, none, none, f"clean   acc {clean_acc:.3f}", full)
                for ax, (L, oc, added, removed, acc) in zip(axs[1:], results):
                    panel(ax, pos, edges, test, oc, added, removed, f"{L} edges   acc {acc:.3f}", full)
                fig.suptitle(f"ε = {eps}", fontsize=17); legend(fig)
                fn = os.path.join(out, f"{stem}_{kind}_lengths.png")
                fig.savefig(fn, dpi=150, bbox_inches="tight"); plt.close(fig); print("saved", fn)


if __name__ == "__main__":
    main()
