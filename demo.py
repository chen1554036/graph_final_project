"""Live demo: recommend recipes for one circuit treated as unseen (leave-one-out).

Shows, in a few seconds:
  1. the circuit's key graph features,
  2. its nearest circuits by graph structure,
  3. the top recipe of each method, decoded into ABC commands, and where that recipe
     actually ranks among the circuit's 1500 recipes (looked up from the dataset).

Requires results/graph_features.csv (python graph_features.py).

Usage:
  python demo.py fpu              # a circuit where graph similarity helps
  python demo.py aes              # a circuit where it hurts
  python demo.py --list           # list the 27 circuits
"""
import argparse
import sys
import time

import numpy as np

import recommend as R
from data import load_recipe_table  # noqa: E402  (path set by recommend)

OPS = ["refactor", "refactor -z", "rewrite", "rewrite -z", "resub", "resub -z", "balance"]
SHOW_FEATURES = [("n_and", "AND gates", "{:,.0f}"), ("depth", "depth (longest path)", "{:.0f}"),
                 ("std_po_level", "std of output levels", "{:.2f}"),
                 ("max_fanout", "max fan-out", "{:,.0f}"),
                 ("inv_edge_ratio", "inverted-edge ratio", "{:.2f}"),
                 ("reconv2_ratio", "reconvergence ratio", "{:.2f}")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("design", nargs="?")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--group", default="all", choices=list(R.FEATURE_GROUPS))
    a = ap.parse_args()

    t0 = time.time()
    designs, X, ands, score, better, init_and, potential = R.load()
    feats = R.pd.read_csv(R.ROOT / "results/graph_features.csv", index_col="design")
    if a.list or not a.design:
        print("circuits:", ", ".join(designs))
        return
    if a.design not in designs:
        sys.exit(f"unknown circuit {a.design!r}; try --list")
    test = a.design
    train = [d for d in designs if d != test]
    cols = R.FEATURE_GROUPS[a.group]

    print(f"\n=== {test}: treated as an unseen circuit (the other 26 are known) ===\n")
    for c, name, fmt in SHOW_FEATURES:
        print(f"  {name:24s} {fmt.format(feats.at[test, c])}")
    col = ands[test].to_numpy()
    print(f"  {'initial AND':24s} {init_and[test]:,.0f}   best possible after a recipe: "
          f"{col.min():,.0f} ({(init_and[test] - col.min()) / init_and[test]:.1%} smaller)")

    nn = R.knn_neighbours(X, cols, train, test, len(train))
    Z = R.standardise(X, cols, train)
    dist = np.sqrt(((Z.loc[train] - Z.loc[test]) ** 2).sum(axis=1))
    print(f"\n  nearest circuits by graph features [{a.group}]:")
    for d in nn[:3]:
        print(f"    {d:14s} distance {dist[d]:.2f}")

    rows = []
    for m in ["global", f"knn[{a.group}]", "gate[path]", f"kernel[{a.group}]", "oracle-knn"]:
        s, info = R.method_scores(m, X, score, train, test, better=better, potential=potential)
        pick = int(np.argsort(s, kind="stable")[0])
        rows.append((m, pick, info))
    rng = np.random.default_rng(R.SEED)
    rnd = rng.integers(len(col))
    rows.insert(0, ("random", int(rnd), []))

    print(f"\n  {'method':20s} {'recipe':>6s} {'AND after':>10s} {'better recipes':>15s}  note")
    for m, pick, info in rows:
        note = {"random": "one random draw", "global": "best on average over 26 circuits",
                "oracle-knn": "cheats: uses this circuit's answers (upper bound)"}.get(m, "")
        if m.startswith("kernel"):
            note = f"nested CV chose {info[0]}" + (" (= global)" if info[0] == "c=inf" else "")
        if m == "gate[path]":
            note = info[0]
        print(f"  {m:20s} {pick:6d} {col[pick]:10,.0f} {better[test].iat[pick]:14.1%}  {note}")

    best = int(np.argmin(col))
    print(f"  {'(true best)':20s} {best:6d} {col[best]:10,.0f} {0:14.1%}")

    g_pick = rows[1][1]
    k_pick = rows[2][1]
    recipes = load_recipe_table()
    print("\n  recipes as ABC commands:")
    for label, pick in [("global", g_pick), (f"knn[{a.group}]", k_pick)]:
        print(f"    {label:12s} #{pick}: " + "; ".join(OPS[i] for i in recipes[pick].tolist()))

    g, k = better[test].iat[g_pick], better[test].iat[k_pick]
    verdict = ("graph similarity helped" if k < g - 1e-12 else
               "graph similarity hurt" if k > g + 1e-12 else "same result")
    print(f"\n  -> {verdict}: knn pick beats {1 - k:.1%} of recipes, global pick beats {1 - g:.1%}")
    print(f"  ({time.time() - t0:.1f} s)\n")


if __name__ == "__main__":
    main()
