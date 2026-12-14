"""Draw an AIG from openabc_data/design_graphs.pt.

node_type: 0 = primary input (PI), 1 = primary output (PO), 2 = AND gate.
Stored edges point from the receiving gate to its signal source; edge_type 1 = inverted.
Here edges are flipped to signal direction (source -> gate) for drawing.

Usage:
  python visualize_aig.py --design ss_pcm                 # whole graph, layered by logic level
  python visualize_aig.py --design ss_pcm --cone 0 --depth 4   # fan-in cone of one output
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent / "dataset_tools"))
from prepare_data import load_design_graphs  # noqa: E402

TYPE_NAME = {0: "PI", 1: "PO", 2: "AND"}
TYPE_COLOR = {0: "#2a9d8f", 1: "#e76f51", 2: "#8d99ae"}


def to_networkx(g):
    G = nx.DiGraph()
    for i, t in enumerate(g["node_type"].tolist()):
        G.add_node(i, kind=int(t))
    src, dst = g["edge_index"].tolist()
    for gate, source, inv in zip(src, dst, g["edge_type"].tolist()):
        G.add_edge(source, gate, inv=int(inv))  # signal flows source -> gate
    return G


def assign_levels(G):
    level = {}
    for n in nx.topological_sort(G):
        preds = list(G.predecessors(n))
        level[n] = 0 if not preds else 1 + max(level[p] for p in preds)
    return level


def layered_pos(G, level):
    by_level = {}
    for n, l in level.items():
        by_level.setdefault(l, []).append(n)
    pos = {}
    for l, nodes in by_level.items():
        nodes.sort()
        w = len(nodes)
        for k, n in enumerate(nodes):
            pos[n] = ((k - (w - 1) / 2) / max(w, 1), l)
    return pos


def draw(G, title, out, labels=False):
    level = assign_levels(G)
    pos = layered_pos(G, level)
    small = G.number_of_nodes() <= 80
    fig, ax = plt.subplots(figsize=(14, 10) if not small else (11, 8))
    for inv, style, color in [(0, "solid", "#555555"), (1, "dashed", "#d62828")]:
        es = [(u, v) for u, v, d in G.edges(data=True) if d["inv"] == inv]
        nx.draw_networkx_edges(G, pos, edgelist=es, style=style, edge_color=color,
                               width=1.2 if small else 0.3, alpha=0.9 if small else 0.35,
                               arrows=small, arrowsize=12, ax=ax,
                               node_size=420 if small else 6)
    for t in (0, 2, 1):
        ns = [n for n, d in G.nodes(data=True) if d["kind"] == t]
        nx.draw_networkx_nodes(G, pos, nodelist=ns, node_color=TYPE_COLOR[t],
                               node_size=420 if small else 6, ax=ax)
    if labels and small:
        nx.draw_networkx_labels(G, pos, {n: f"{TYPE_NAME[G.nodes[n]['kind']]}\n{n}" for n in G},
                                font_size=7, ax=ax)
    depth = max(level.values())
    ax.set_title(f"{title}\nnodes={G.number_of_nodes()}  edges={G.number_of_edges()}  "
                 f"logic depth={depth}", fontsize=12)
    ax.set_ylabel("logic level (PI at bottom -> outputs at top)")
    ax.tick_params(left=True, labelleft=True)
    handles = [Line2D([], [], marker="o", ls="", color=TYPE_COLOR[t], label=TYPE_NAME[t]) for t in (0, 2, 1)]
    handles += [Line2D([], [], color="#555555", label="normal edge"),
                Line2D([], [], color="#d62828", ls="--", label="inverted edge (NOT)")]
    ax.legend(handles=handles, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="ss_pcm")
    ap.add_argument("--cone", type=int, help="index of the output (0-based among POs) to draw the fan-in cone of")
    ap.add_argument("--depth", type=int, default=4, help="max levels to go back from the output")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    G = to_networkx(load_design_graphs()[a.design])
    assert nx.is_directed_acyclic_graph(G)
    if a.cone is None:
        draw(G, f"AIG of {a.design} (full graph)", a.out or f"aig_{a.design}.png")
        return
    pos_nodes = sorted(n for n, d in G.nodes(data=True) if d["kind"] == 1)
    root = pos_nodes[a.cone]
    keep = nx.single_source_shortest_path_length(G.reverse(copy=False), root, cutoff=a.depth)
    sub = G.subgraph(keep).copy()
    draw(sub, f"{a.design}: fan-in cone of output node {root} (<= {a.depth} hops back)",
         a.out or f"aig_{a.design}_cone{a.cone}.png", labels=True)


if __name__ == "__main__":
    main()
