"""Graph-theoretic features of the 27 initial AIGs, plus their synthesis outcomes.

Outputs
  results/graph_features.csv      one row per design: graph features + outcome columns
  results/feature_correlation.csv Spearman rho and permutation p-value, feature vs. outcome
  figures/feature_correlation.png heatmap of the above
  figures/feature_scatter.png     scatter plots of the strongest feature/outcome pairs

Graph conventions (checked for all 27 designs before relying on them):
  node_type 0 = PI (0 fan-ins), 1 = PO (1 fan-in), 2 = AND (2 fan-ins)
  stored edge (gate, source): signal flows source -> gate; edge_type 1 = inverted
  node ids are already a topological order (every source id < its gate id)

Usage:  python graph_features.py
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "dataset_tools"))
from data import load_synthesis_statistics  # noqa: E402
from prepare_data import load_design_graphs  # noqa: E402

PI, PO, AND = 0, 1, 2


def fanin_table(g):
    """fin[v] = (first source, second source), -1 where absent; inv[v] = inversion flags."""
    n = g["node_type"].numel()
    gate, src = g["edge_index"].numpy()
    flags = g["edge_type"].numpy()
    order = np.lexsort((src, gate))  # group by gate, stable inside
    gate, src, flags = gate[order], src[order], flags[order]
    fin = np.full((n, 2), -1, dtype=np.int64)
    inv = np.zeros((n, 2), dtype=np.int64)
    first = np.r_[True, gate[1:] != gate[:-1]]  # first edge of each gate
    slot = np.where(first, 0, 1)
    fin[gate, slot] = src
    inv[gate, slot] = flags
    return fin, inv


def levels(fin, node_type):
    """Logic level: PI = 0, AND = 1 + max(fan-in levels), PO = level of its driver."""
    n = len(node_type)
    lev = np.zeros(n, dtype=np.int64)
    a, b = fin[:, 0], fin[:, 1]
    for v in range(n):  # ids are topological, so fan-ins are already done
        t = node_type[v]
        if t == AND:
            lev[v] = 1 + max(lev[a[v]], lev[b[v]])
        elif t == PO:
            lev[v] = lev[a[v]]
    return lev


def reconvergence_ratio(fin, node_type):
    """Share of AND gates whose two fan-in cones meet within 2 levels.

    Gate g = AND(a, b) is counted when {a} U fanins(a) and {b} U fanins(b) overlap,
    i.e. two distinct paths leave one node and join again at g: a small reconvergent subgraph.
    """
    g = np.flatnonzero(node_type == AND)
    a, b = fin[g, 0], fin[g, 1]
    sa = np.stack([a, fin[a, 0], fin[a, 1]], 1)
    sb = np.stack([b, fin[b, 0], fin[b, 1]], 1)
    hit = np.zeros(len(g), dtype=bool)
    for i in range(3):
        for j in range(3):
            hit |= (sa[:, i] == sb[:, j]) & (sa[:, i] >= 0)
    return hit.mean()


def graph_features(g):
    nt = g["node_type"].numpy()
    n = len(nt)
    gate, src = g["edge_index"].numpy()
    fin, inv = fanin_table(g)
    fanout = np.bincount(src, minlength=n)
    lev = levels(fin, nt)

    is_and, is_pi, is_po = nt == AND, nt == PI, nt == PO
    drivers = ~is_po  # nodes that can drive something
    fo = fanout[drivers]
    and_lev = lev[is_and]
    po_lev = lev[is_po]
    width = np.bincount(and_lev)[1:]  # AND gates per level
    ninv_and = inv[is_and].sum(1)

    n_and = is_and.sum()
    return {
        # size: vertices and edges
        "n_nodes": n,
        "n_edges": len(gate),
        "n_pi": is_pi.sum(),
        "n_po": is_po.sum(),
        "n_and": n_and,
        "io_ratio": (is_pi.sum() + is_po.sum()) / n,
        # paths
        "depth": and_lev.max(),
        "depth_over_log2_and": and_lev.max() / np.log2(n_and),
        "mean_and_level": and_lev.mean(),
        "mean_po_level": po_lev.mean(),
        "std_po_level": po_lev.std(),
        "max_level_width_ratio": width.max() / n_and,
        # degree (fan-out)
        "mean_fanout": fo.mean(),
        "std_fanout": fo.std(),
        "max_fanout": fo.max(),
        "max_fanout_ratio": fo.max() / n,
        "multi_fanout_ratio": (fo >= 2).mean(),
        "pi_mean_fanout": fanout[is_pi].mean(),
        # edge attribute (inversion)
        "inv_edge_ratio": g["edge_type"].numpy().mean(),
        "and_0inv_ratio": (ninv_and == 0).mean(),
        "and_1inv_ratio": (ninv_and == 1).mean(),
        "and_2inv_ratio": (ninv_and == 2).mean(),
        "po_inv_ratio": inv[is_po, 0].mean(),
        # subgraph
        "reconv2_ratio": reconvergence_ratio(fin, nt),
    }


def outcomes(stats, init_and):
    """Per-design result summary over the 1500 recipes (AND count = official target)."""
    ands = np.asarray(stats[0], dtype=float)
    path = np.asarray(stats[2], dtype=float)
    area = np.asarray(stats[3], dtype=float)
    delay = np.asarray(stats[4], dtype=float)
    return {
        "init_and": init_and,
        "best_and_reduction_pct": (init_and - ands.min()) / init_and * 100,
        "median_and_reduction_pct": (init_and - np.median(ands)) / init_and * 100,
        "and_cv_pct": ands.std() / ands.mean() * 100,  # recipe sensitivity
        "and_range_pct": (ands.max() - ands.min()) / init_and * 100,
        "best_path": path.min(),
        "area_cv_pct": area.std() / area.mean() * 100,
        "delay_cv_pct": delay.std() / delay.mean() * 100,
    }


def spearman_perm(x, y, n_perm=10000, seed=0):
    """Spearman rho and two-sided permutation p-value (small n, so no normal approximation)."""
    rx = pd.Series(x).rank().to_numpy()
    ry = pd.Series(y).rank().to_numpy()
    rho = np.corrcoef(rx, ry)[0, 1]
    rng = np.random.default_rng(seed)
    perms = np.array([np.corrcoef(rx, rng.permutation(ry))[0, 1] for _ in range(n_perm)])
    p = (np.sum(np.abs(perms) >= abs(rho) - 1e-12) + 1) / (n_perm + 1)
    return rho, p


def main():
    graphs = load_design_graphs()
    stats = load_synthesis_statistics()
    with open(ROOT / "openabc_data/root/OPENABC2_DATASET/origAIGNodesDict.pickle", "rb") as f:
        init = pickle.load(f)

    rows = []
    for d in sorted(graphs, key=lambda k: graphs[k]["node_type"].numel()):
        feat = graph_features(graphs[d])
        # Baseline = AND count of the step-0 graph the recipes were run on. origAIGNodesDict
        # agrees for 26 designs; mem_ctrl differs (18092 vs 16307), so both are kept.
        if feat["n_and"] != init[d]:
            print(f"  note: {d} graph AND={feat['n_and']} but origAIGNodesDict={init[d]:.0f}; using graph")
        rows.append({"design": d, **feat, **outcomes(stats[d], feat["n_and"]),
                     "orig_dict_and": init[d]})
        print(f"done {d:14s} nodes={feat['n_nodes']:>7d} depth={feat['depth']:>3d}")
    df = pd.DataFrame(rows).set_index("design")

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    df.to_csv(out_dir / "graph_features.csv", float_format="%.6g")
    print("saved", out_dir / "graph_features.csv")

    feature_cols = list(graph_features(graphs["ss_pcm"]).keys())
    outcome_cols = ["best_and_reduction_pct", "median_and_reduction_pct", "and_cv_pct",
                    "and_range_pct", "delay_cv_pct"]
    rec = []
    for f in feature_cols:
        for o in outcome_cols:
            rho, p = spearman_perm(df[f].to_numpy(), df[o].to_numpy())
            rec.append({"feature": f, "outcome": o, "spearman_rho": rho, "perm_p": p})
    corr = pd.DataFrame(rec)
    # many tests on 27 designs: add Benjamini-Hochberg q-values (false discovery rate)
    p = corr.perm_p.to_numpy()
    order = np.argsort(p)
    q = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    corr["bh_q"] = np.empty_like(q)
    corr.loc[order, "bh_q"] = np.minimum(q, 1)
    corr.to_csv(out_dir / "feature_correlation.csv", index=False, float_format="%.4g")
    print("saved", out_dir / "feature_correlation.csv")
    plot(df, corr, feature_cols, outcome_cols)


def plot(df, corr, feature_cols, outcome_cols):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = ROOT / "figures"
    fig_dir.mkdir(exist_ok=True)
    rho = corr.pivot(index="feature", columns="outcome", values="spearman_rho").loc[feature_cols, outcome_cols]
    pv = corr.pivot(index="feature", columns="outcome", values="perm_p").loc[feature_cols, outcome_cols]
    fig, ax = plt.subplots(figsize=(9, 11))
    im = ax.imshow(rho.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(outcome_cols)), outcome_cols, rotation=30, ha="right")
    ax.set_yticks(range(len(feature_cols)), feature_cols)
    for i in range(len(feature_cols)):
        for j in range(len(outcome_cols)):
            r, p = rho.iat[i, j], pv.iat[i, j]
            mark = "**" if p < 0.01 else "*" if p < 0.05 else ""
            ax.text(j, i, f"{r:.2f}{mark}", ha="center", va="center", fontsize=8,
                    color="white" if abs(r) > 0.6 else "black")
    fig.colorbar(im, ax=ax, label="Spearman rho")
    ax.set_title("Graph feature vs. synthesis outcome (27 designs)\n"
                 "* perm p<0.05, ** p<0.01 (uncorrected); see bh_q in feature_correlation.csv")
    fig.tight_layout()
    fig.savefig(fig_dir / "feature_correlation.png", dpi=130)
    print("saved", fig_dir / "feature_correlation.png")

    top = corr.reindex(corr.spearman_rho.abs().sort_values(ascending=False).index).head(6)
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (_, r) in zip(axes.flat, top.iterrows()):
        x, y = df[r.feature], df[r.outcome]
        ax.scatter(x, y, color="#2a9d8f")
        for name in df.index:
            ax.annotate(name, (x[name], y[name]), fontsize=6, alpha=0.7)
        ax.set_xlabel(r.feature)
        ax.set_ylabel(r.outcome)
        ax.set_title(f"rho={r.spearman_rho:.2f}, perm p={r.perm_p:.4f}")
        if x.max() / max(x.min(), 1e-9) > 100:
            ax.set_xscale("log")
    fig.suptitle("Strongest feature/outcome pairs (27 designs)")
    fig.tight_layout()
    fig.savefig(fig_dir / "feature_scatter.png", dpi=130)
    print("saved", fig_dir / "feature_scatter.png")


if __name__ == "__main__":
    main()
