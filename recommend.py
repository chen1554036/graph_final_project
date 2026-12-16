"""Graph-similarity recipe recommendation for unseen circuits.

Research question
  For a circuit never seen before, can its AIG structure pick out similar known circuits
  whose good recipes transfer, beating the recipe that is best on average over all circuits?

Hypotheses
  H1  Circuits with similar AIG structure prefer similar recipes.
  H2  Path features (level distribution) identify useful neighbours better than size features.

Method (graph-kNN)
  1. Describe each circuit by graph features from results/graph_features.csv
     (run graph_features.py first). Heavy-tailed counts are log-transformed, then
     z-scored with the mean/std of the TRAINING circuits only.
  2. Find the k training circuits nearest in Euclidean distance.
  3. Score every recipe by its mean within-circuit percentile on those neighbours;
     recommend the K lowest-scoring recipes.

Baselines
  random       K recipes drawn at random (expected value by simulation)
  global       mean percentile over ALL training circuits (structure ignored)
  knn[size]    kNN on size features only (n_nodes, n_and, ...)
  oracle-knn   neighbours chosen with the test circuit's own answers: an upper bound
               for any neighbour-based method, not a real method

Hybrid (graph-kernel), added after the first round showed kNN and global are complementary
  Every training circuit votes, weighted by w = exp(-d^2 / (2 h^2)) on the same feature
  distance. h -> infinity is exactly the global baseline, small h approaches 1-NN, so h sets
  how much to trust structural similarity. h = c * (median pairwise training distance), with
  c chosen by an inner leave-one-out over the TRAINING circuits only (nested CV); ties go to
  the larger c (closer to global). The test circuit never influences the choice of c.

Potential gate (gate[path]), added so a flat circuit is not handed a neighbour's recipe
  Predict best AND reduction (%) with the same path-feature ridge as predict_potential.py,
  fit on the training circuits only. If that prediction is under LOW_POTENTIAL_PCT (5),
  the circuit is treated as barely optimisable and the global recipe scores are used.
  Otherwise scores come from knn[all]. The 5-point cutoff is fixed in advance; it is not
  chosen from the recommendation scores. The test circuit's true reduction is never used.

Evaluation
  Leave-one-circuit-out over the 27 circuits (main), and the course set2 split
  (train = set2 train + val circuits, test = the 9 set2 test circuits).
  For each test circuit and budget K, the best of the K recommended recipes is scored by
    pct     share of the 1500 recipes that are strictly better (0 = found the best)
    regret  (AND of that recipe - best AND) / initial AND * 100
  Paired Wilcoxon signed-rank test against the global baseline, per circuit.

Usage:  python recommend.py            (writes results/recommend/ and figures/recommend_*.png)
"""
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "dataset_tools"))
from data import load_synthesis_statistics  # noqa: E402

SEED = 0
K_NEIGHBOURS = 3
BUDGETS = [1, 5, 10, 20]
N_RANDOM_DRAWS = 2000
N_PERM = 5000

FEATURE_GROUPS = {
    "size": ["n_nodes", "n_edges", "n_pi", "n_po", "n_and", "io_ratio"],
    "path": ["depth", "depth_over_log2_and", "mean_and_level", "mean_po_level",
             "std_po_level", "max_level_width_ratio"],
    "degree": ["mean_fanout", "std_fanout", "max_fanout", "max_fanout_ratio",
               "multi_fanout_ratio", "pi_mean_fanout"],
    "inversion": ["inv_edge_ratio", "and_0inv_ratio", "and_1inv_ratio", "and_2inv_ratio",
                  "po_inv_ratio"],
    "subgraph": ["reconv2_ratio"],
}
FEATURE_GROUPS["all"] = sum(FEATURE_GROUPS.values(), [])
LOG_COLS = ["n_nodes", "n_edges", "n_pi", "n_po", "n_and", "depth", "depth_over_log2_and",
            "mean_and_level", "mean_po_level", "std_po_level", "std_fanout", "max_fanout"]

KERNEL_C_GRID = [0.25, 0.5, 1.0, 2.0, 4.0, np.inf]  # inf = uniform weights = global
INNER_K = 1  # inner selection objective: pct@INNER_K
LOW_POTENTIAL_PCT = 5.0  # predicted best AND reduction below this -> use global

SET2_TEST = ["aes_secworks", "aes_xcrypt", "bp_be", "ethernet", "jpeg", "picosoc",
             "tinyRocket", "vga_lcd", "wb_conmax"]


# --------------------------------------------------------------------------- data
def load():
    feats = pd.read_csv(ROOT / "results/graph_features.csv", index_col="design")
    designs = list(feats.index)
    stats = load_synthesis_statistics()
    ands = pd.DataFrame({d: np.asarray(stats[d][0], dtype=float) for d in designs})
    # score used to rank recipes inside one circuit (ties share the average rank)
    score = ands.rank(pct=True, method="average")
    # metric: share of recipes strictly better than the chosen one
    better = (ands.rank(method="min") - 1) / len(ands)
    X = feats[FEATURE_GROUPS["all"]].copy()
    X[LOG_COLS] = np.log(X[LOG_COLS])
    return designs, X, ands, score, better, feats["init_and"], feats["best_and_reduction_pct"]


# --------------------------------------------------------------------------- methods
def knn_neighbours(X, cols, train, test, k):
    Xt = X.loc[train, cols]
    mu, sd = Xt.mean(), Xt.std(ddof=0).replace(0, 1)  # train statistics only
    Z = (X[cols] - mu) / sd
    dist = np.sqrt(((Z.loc[train] - Z.loc[test]) ** 2).sum(axis=1))
    return list(dist.sort_values(kind="stable").index[:k])


def standardise(X, cols, train):
    Xt = X.loc[train, cols]
    return (X[cols] - Xt.mean()) / Xt.std(ddof=0).replace(0, 1)  # train statistics only


def kernel_scores(X, cols, score, train, test, c):
    """Similarity-weighted mean percentile over all training circuits."""
    if np.isinf(c):
        w = pd.Series(1.0, index=train)
    else:
        Z = standardise(X, cols, train)
        Zt = Z.loc[train].to_numpy()
        pair = np.sqrt(((Zt[:, None, :] - Zt[None, :, :]) ** 2).sum(-1))
        h = c * np.median(pair[np.triu_indices(len(train), 1)])
        d = np.sqrt(((Z.loc[train] - Z.loc[test]) ** 2).sum(axis=1))
        w = np.exp(-0.5 * (d / h) ** 2)
        if w.sum() < 1e-300:  # test far from everything: fall back to nearest circuit
            w = (d == d.min()).astype(float)
    w = w / w.sum()
    return score[train].to_numpy() @ w.to_numpy(), w


def select_c(X, cols, score, better, train):
    """Nested CV: pick c by leave-one-out over the training circuits only."""
    res = {}
    for c in KERNEL_C_GRID:
        vals = []
        for t in train:
            inner = [x for x in train if x != t]
            s, _ = kernel_scores(X, cols, score, inner, t, c)
            pick = np.argsort(s, kind="stable")[:INNER_K]
            vals.append(better[t].to_numpy()[pick].min())
        res[c] = np.mean(vals)
    best = min(res.values())
    return max(c for c, v in res.items() if v <= best + 1e-12), res


def path_potential(X, potential, train, test):
    """Ridge prediction of best AND reduction (%) from path features. Training circuits only."""
    from predict_potential import choose_alpha, ridge_predict

    cols = FEATURE_GROUPS["path"]
    Xtr = X.loc[train, cols].to_numpy()
    ytr = potential.loc[train].to_numpy(dtype=float)
    Xte = X.loc[[test], cols].to_numpy()
    alpha = choose_alpha(Xtr, ytr)
    return float(ridge_predict(Xtr, ytr, Xte, alpha)[0]), alpha


def method_scores(name, X, score, train, test, k=K_NEIGHBOURS, better=None, potential=None):
    """Recipe scores (lower = recommend first) for one test circuit, plus the neighbours used."""
    if name == "gate[path]":
        pred, alpha = path_potential(X, potential, train, test)
        branch = "global" if pred < LOW_POTENTIAL_PCT else "knn[all]"
        s, nn = method_scores(branch, X, score, train, test, k=k, better=better, potential=potential)
        tag = f"{branch}(pred={pred:.1f}%,a={alpha:g})"
        return s, [tag] if branch == "global" else [tag] + nn
    if name.startswith("kernel[") and name.endswith("]"):
        cols = FEATURE_GROUPS[name[7:-1]]
        c, _ = select_c(X, cols, score, better, train)
        s, w = kernel_scores(X, cols, score, train, test, c)
        top = w.sort_values(ascending=False).head(3)
        return s, [f"c={c}"] + [f"{n}({v:.2f})" for n, v in top.items()]
    if name == "global":
        nn = list(train)
    elif name.startswith("knn[") and name.endswith("]"):
        nn = knn_neighbours(X, FEATURE_GROUPS[name[4:-1]], train, test, k)
    elif name == "oracle-knn":  # uses the test circuit's answers: upper bound only
        sim = score[train].corrwith(score[test], method="spearman")
        nn = list(sim.sort_values(ascending=False, kind="stable").index[:k])
    else:
        raise ValueError(name)
    return score[nn].mean(axis=1).to_numpy(), nn


def evaluate(recipe_scores, test, ands, better, init_and):
    order = np.argsort(recipe_scores, kind="stable")
    col = ands[test].to_numpy()
    out = {}
    for K in BUDGETS:
        pick = order[:K][np.argmin(col[order[:K]])]
        out[f"pct@{K}"] = better[test].iat[pick]
        out[f"regret@{K}"] = (col[pick] - col.min()) / init_and[test] * 100
    return out


def random_expectation(test, ands, better, init_and, rng):
    col, b = ands[test].to_numpy(), better[test].to_numpy()
    out = {}
    for K in BUDGETS:
        picks = np.array([rng.choice(len(col), K, replace=False) for _ in range(N_RANDOM_DRAWS)])
        best = picks[np.arange(len(picks)), np.argmin(col[picks], axis=1)]
        out[f"pct@{K}"] = b[best].mean()
        out[f"regret@{K}"] = ((col[best] - col.min()) / init_and[test] * 100).mean()
    return out


def run_protocol(folds, methods, designs, X, ands, score, better, init_and, rng, potential):
    rows = []
    for test, train in folds:
        rows.append({"test": test, "method": "random",
                     **random_expectation(test, ands, better, init_and, rng), "neighbours": ""})
        for m in methods:
            s, nn = method_scores(m, X, score, train, test, better=better, potential=potential)
            rows.append({"test": test, "method": m, **evaluate(s, test, ands, better, init_and),
                         "neighbours": ";".join(nn) if m != "global" else "all"})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- H1 test
def mantel(X, score, designs, rng):
    """Across circuit pairs: graph-feature distance vs. recipe-preference similarity.

    H1 predicts a negative rank correlation (closer graphs -> more similar preferences).
    p-value: permute which feature vector belongs to which circuit.
    """
    sim = score[designs].corr(method="spearman").to_numpy()
    iu = np.triu_indices(len(designs), 1)
    rows = []
    for g, cols in FEATURE_GROUPS.items():
        Z = X.loc[designs, cols]
        Z = ((Z - Z.mean()) / Z.std(ddof=0).replace(0, 1)).to_numpy()
        D = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
        rho = spearmanr(D[iu], sim[iu])[0]
        null = np.empty(N_PERM)
        for i in range(N_PERM):
            p = rng.permutation(len(designs))
            null[i] = spearmanr(D[np.ix_(p, p)][iu], sim[iu])[0]
        pval = (np.sum(null <= rho) + 1) / (N_PERM + 1)  # one-sided: H1 says rho < 0
        rows.append({"feature_group": g, "n_features": len(cols), "mantel_rho": rho,
                     "perm_p_one_sided": pval})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- summary
def summarise(df, label):
    metric_cols = [c for c in df.columns if c.startswith(("pct@", "regret@"))]
    summ = df.groupby("method", sort=False)[metric_cols].mean()
    base = df[df.method == "global"].set_index("test")
    tests = []
    for m in df.method.unique():
        if m in ("global",):
            continue
        cur = df[df.method == m].set_index("test").loc[base.index]
        for K in BUDGETS:
            a, b = cur[f"pct@{K}"].to_numpy(), base[f"pct@{K}"].to_numpy()
            diff = a - b
            p = wilcoxon(a, b, zero_method="zsplit").pvalue if np.any(diff != 0) else 1.0
            tests.append({"protocol": label, "method": m, "K": K,
                          "mean_pct": a.mean(), "global_mean_pct": b.mean(),
                          "wins": int((diff < -1e-12).sum()), "ties": int((np.abs(diff) <= 1e-12).sum()),
                          "losses": int((diff > 1e-12).sum()), "wilcoxon_p": p})
    return summ, pd.DataFrame(tests)


def plots(loo, set2, mantel_df, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["random", "global", "knn[size]", "knn[path]", "knn[degree]", "knn[inversion]",
             "knn[subgraph]", "knn[all]", "gate[path]", "kernel[size]", "kernel[path]", "kernel[degree]",
             "kernel[inversion]", "kernel[subgraph]", "kernel[all]", "oracle-knn"]
    colors = {"random": "#bbbbbb", "global": "#8d99ae", "knn[size]": "#e9c46a",
              "kernel[size]": "#e9c46a", "kernel[all]": "#e76f51", "gate[path]": "#1d3557",
              "oracle-knn": "#555555"}
    for o in order:
        if o.startswith("kernel[") and o not in colors:
            colors[o] = "#f4a261"

    # 1. method comparison at K=1 and K=10 (LOO and set2)
    fig, axes = plt.subplots(1, 2, figsize=(20, 5.5), sharey=True)
    for ax, (df, title) in zip(axes, [(loo, "leave-one-circuit-out (27 circuits)"),
                                       (set2, "course set2 split (9 test circuits)")]):
        x = np.arange(len(order))
        for j, K in enumerate([1, 10]):
            g = df.groupby("method")[f"pct@{K}"]
            m, se = g.mean().reindex(order), (g.std(ddof=1) / np.sqrt(g.count())).reindex(order)
            ax.bar(x + (j - 0.5) * 0.38, m, 0.38, yerr=se, capsize=2,
                   color=[colors.get(o, "#2a9d8f") for o in order], alpha=1 if K == 1 else 0.55,
                   label=f"best of top-{K}")
        ax.set_xticks(x, order, rotation=35, ha="right")
        ax.set_title(title)
        ax.legend()
    axes[0].set_ylabel("share of recipes better than the pick (lower = better)")
    fig.suptitle("Recipe recommendation for unseen circuits (mean ± s.e. over circuits)")
    fig.tight_layout()
    fig.savefig(fig_dir / "recommend_methods.png", dpi=130)

    # 2. per-circuit: graph-kNN vs global (LOO, K=1)
    a = loo[loo.method == "kernel[all]"].set_index("test")["pct@1"]
    kn = loo[loo.method == "knn[all]"].set_index("test")["pct@1"]
    b = loo[loo.method == "global"].set_index("test")["pct@1"]
    o = loo[loo.method == "oracle-knn"].set_index("test")["pct@1"]
    idx = (a - b).sort_values().index
    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(len(idx))
    ax.scatter(x, b[idx], marker="s", color="#8d99ae", label="global")
    ax.scatter(x, kn[idx], marker=".", color="#999999", label="knn[all] (first round)")
    ax.scatter(x, a[idx], color="#2a9d8f", label="kernel[all] (hybrid)")
    ax.scatter(x, o[idx], marker="x", color="#555555", label="oracle-knn (upper bound)")
    for i, d in enumerate(idx):
        ax.plot([i, i], [b[d], a[d]], color="#2a9d8f" if a[d] < b[d] else "#e76f51", lw=1.5)
    ax.set_xticks(x, idx, rotation=60, ha="right", fontsize=8)
    ax.set_ylabel("share of recipes better than top-1 pick")
    ax.set_title("Per circuit, leave-one-out, top-1: green line = hybrid better than global, orange = worse")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "recommend_per_circuit.png", dpi=130)

    # 3. budget curve (LOO)
    fig, ax = plt.subplots(figsize=(7, 5))
    for m in ["random", "global", "knn[all]", "gate[path]", "kernel[size]", "kernel[all]", "oracle-knn"]:
        y = [loo[loo.method == m][f"regret@{K}"].mean() for K in BUDGETS]
        ax.plot(BUDGETS, y, marker="o", label=m, color=colors.get(m, "#2a9d8f"),
                ls="--" if m == "oracle-knn" else "-")
    ax.set_xlabel("budget K (recipes actually run)")
    ax.set_ylabel("regret: AND gap to best recipe (% of initial AND)")
    ax.set_title("Regret vs. budget (leave-one-out, mean over 27 circuits)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "recommend_budget.png", dpi=130)

    # 4. H1 Mantel test
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(mantel_df.feature_group, mantel_df.mantel_rho, color="#2a9d8f")
    for i, r in mantel_df.reset_index(drop=True).iterrows():
        ax.text(i, r.mantel_rho - 0.01, f"p={r.perm_p_one_sided:.3f}", ha="center", va="top", fontsize=8)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_ylabel("Spearman(graph distance, preference similarity)")
    ax.set_title("H1: do structurally close circuits prefer similar recipes?\n(negative = yes; one-sided permutation p)")
    fig.tight_layout()
    fig.savefig(fig_dir / "recommend_h1_mantel.png", dpi=130)


def main():
    rng = np.random.default_rng(SEED)
    designs, X, ands, score, better, init_and, potential = load()
    out_dir = ROOT / "results/recommend"
    fig_dir = ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(exist_ok=True)

    methods = (["global"] + [f"knn[{g}]" for g in FEATURE_GROUPS] + ["gate[path]"]
               + [f"kernel[{g}]" for g in FEATURE_GROUPS] + ["oracle-knn"])

    loo_folds = [(d, [x for x in designs if x != d]) for d in designs]
    loo = run_protocol(loo_folds, methods, designs, X, ands, score, better, init_and, rng, potential)
    set2_train = [d for d in designs if d not in SET2_TEST]
    set2 = run_protocol([(d, set2_train) for d in SET2_TEST], methods, designs, X, ands,
                        score, better, init_and, rng, potential)
    mantel_df = mantel(X, score, designs, rng)

    loo.to_csv(out_dir / "per_circuit_loo.csv", index=False, float_format="%.5g")
    set2.to_csv(out_dir / "per_circuit_set2.csv", index=False, float_format="%.5g")
    mantel_df.to_csv(out_dir / "h1_mantel.csv", index=False, float_format="%.4g")
    tests = []
    for df, label in [(loo, "loo"), (set2, "set2")]:
        summ, t = summarise(df, label)
        summ.to_csv(out_dir / f"summary_{label}.csv", float_format="%.4g")
        tests.append(t)
        print(f"\n== {label}: mean over test circuits (pct: lower is better) ==")
        print(summ[[f"pct@{K}" for K in BUDGETS] + ["regret@1", "regret@10"]].round(3).to_string())
    tests = pd.concat(tests)
    tests.to_csv(out_dir / "vs_global_tests.csv", index=False, float_format="%.4g")
    print("\n== paired vs. global (K=1) ==")
    print(tests[tests.K == 1].round(3).to_string(index=False))
    print("\n== H1 Mantel ==")
    print(mantel_df.round(3).to_string(index=False))

    with open(out_dir / "run_config.json", "w") as f:
        json.dump({"seed": SEED, "k_neighbours": K_NEIGHBOURS, "budgets": BUDGETS,
                   "n_random_draws": N_RANDOM_DRAWS, "n_perm": N_PERM,
                   "kernel_c_grid": [str(c) for c in KERNEL_C_GRID], "inner_k": INNER_K,
                   "low_potential_pct": LOW_POTENTIAL_PCT,
                   "feature_groups": FEATURE_GROUPS, "log_cols": LOG_COLS,
                   "set2_test": SET2_TEST, "python": platform.python_version(),
                   "numpy": np.__version__, "pandas": pd.__version__}, f, indent=2)
    plots(loo, set2, mantel_df, fig_dir)
    print("\nsaved results/recommend/ and figures/recommend_*.png")


if __name__ == "__main__":
    main()
