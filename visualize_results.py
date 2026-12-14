"""Show the synthesis results: what each of the 1500 recipes produced for each design.

synthesisStatistics.pickle: design -> [AND gates, NOT edges, longest path, area, delay], 1500 values each.
origAIGNodesDict.pickle:    design -> AND-gate count of the initial AIG (before any recipe).

Usage:
  python visualize_results.py --design aes      # 5 result histograms + best/worst recipes for one design
  python visualize_results.py --all              # AND-gate reduction of all 27 designs side by side
"""
import argparse
import pickle
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "dataset_tools"))
from data import load_recipe_table, load_synthesis_statistics  # noqa: E402

NAMES = ["AND gates", "NOT edges", "longest path (levels)", "area", "delay"]


def load_initial_and():
    """AND count of each design's step-0 graph (the graph the recipes start from).

    origAIGNodesDict.pickle agrees for 26 of the 27 designs; for mem_ctrl it says 16307
    while the step-0 graph has 18092 AND gates, so the graph count is used.
    """
    from prepare_data import load_design_graphs
    with open(ROOT / "openabc_data/root/OPENABC2_DATASET/origAIGNodesDict.pickle", "rb") as f:
        init = pickle.load(f)
    for d, g in load_design_graphs().items():
        init[d] = float((g["node_type"] == 2).sum())
    return init


def one_design(design, out):
    stats = load_synthesis_statistics()[design]
    init = load_initial_and()[design]
    recipes = load_recipe_table()
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    for ax, name, vals in zip(axes, NAMES, stats):
        vals = np.asarray(vals)
        ax.hist(vals, bins=40, color="#8d99ae")
        ax.set_title(name)
        ax.set_xlabel("value after recipe")
        if name == "AND gates":
            ax.axvline(init, color="#e76f51", ls="--", label=f"initial = {init:.0f}")
            ax.legend()
    axes[0].set_ylabel("# of recipes (out of 1500)")
    fig.suptitle(f"{design}: results of the 1500 synthesis recipes", fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print("saved", out)

    ands = np.asarray(stats[0])
    order = np.argsort(ands, kind="stable")
    print(f"\n{design}: initial AND = {init:.0f}")
    for tag, idx in [("best", order[:3]), ("worst", order[-3:])]:
        for i in idx:
            row = [stats[k][i] for k in range(5)]
            print(f"  {tag:5s} syn_id={i:4d}  AND={row[0]:.0f} ({(row[0]-init)/init:+.1%})  "
                  f"NOT={row[1]:.0f}  path={row[2]:.0f}  area={row[3]:.1f}  delay={row[4]:.1f}  "
                  f"recipe={recipes[i].tolist()}")


def all_designs(out):
    stats = load_synthesis_statistics()
    init = load_initial_and()
    # the statistics file also holds designs outside the 27 bundled ones; keep only the bundled ones
    from prepare_data import load_design_graphs
    designs = sorted(load_design_graphs(), key=lambda d: init[d])
    red = [(np.asarray(stats[d][0]) - init[d]) / init[d] * 100 for d in designs]
    fig, ax = plt.subplots(figsize=(16, 6))
    ax.boxplot(red, showfliers=False)
    ax.set_xticks(range(1, len(designs) + 1),
                  [f"{d}\n({init[d]:.0f})" for d in designs], rotation=60, fontsize=8)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_ylabel("AND-gate change vs. initial AIG (%)")
    ax.set_title("AND-gate change over 1500 recipes per design (sorted by initial AND count, in brackets)")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--design", default="aes")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.all:
        all_designs(a.out or "figures/results_all_designs.png")
    else:
        one_design(a.design, a.out or f"figures/results_{a.design}.png")


if __name__ == "__main__":
    main()
