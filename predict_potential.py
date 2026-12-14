"""Predict a circuit's optimisation potential from its AIG structure.

Origin (stated honestly): the exploration in graph_features.py found, on the same 27
circuits, that path features correlate with AND reduction while size features do not.
This experiment checks whether that pattern predicts circuits that were left out.
Because the hypothesis came from the same data, the result is a held-out check of an
exploratory finding, not an independent confirmation.

Fixed before running
  H3        path features predict an unseen circuit's best AND reduction better than
            size features do.
  target    best_and_reduction_pct (secondary: median_and_reduction_pct)
  primary   leave-one-circuit-out Spearman rho between predicted and true values
  secondary MAE and median absolute error (percentage points)
  model     ridge regression on log-transformed, train-standardised features;
            alpha chosen by inner leave-one-out on the training circuits only
  baselines mean of the training circuits; ridge on size features
  test      permutation test: shuffle targets, rerun the whole nested pipeline

Caveat found while running: leave-one-out Spearman is biased NEGATIVE for predictors close
to the training mean (dropping a high value lowers the mean, so predictions anti-rank the
truth; the pure mean predictor gets exactly -1). The permutation null runs the same
pipeline, so p-values account for this, but raw rho of heavily shrunk models is not
meaningful. The mean baseline's rho is therefore reported as NaN; compare it by MAE.

Usage:  python predict_potential.py   (needs results/graph_features.csv)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

from recommend import FEATURE_GROUPS, LOG_COLS, SEED, SET2_TEST

ROOT = Path(__file__).resolve().parent
ALPHAS = [0.1, 1.0, 10.0, 100.0, 1000.0]
TARGETS = ["best_and_reduction_pct", "median_and_reduction_pct"]
N_PERM = 1000


def load():
    df = pd.read_csv(ROOT / "results/graph_features.csv", index_col="design")
    X = df[FEATURE_GROUPS["all"]].copy()
    X[LOG_COLS] = np.log(X[LOG_COLS])
    return X, df[TARGETS]


def ridge_predict(Xtr, ytr, Xte, alpha):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    A, B = (Xtr - mu) / sd, (Xte - mu) / sd
    ym = ytr.mean()
    w = np.linalg.solve(A.T @ A + alpha * np.eye(A.shape[1]), A.T @ (ytr - ym))
    return B @ w + ym


def choose_alpha(Xtr, ytr):
    """Inner leave-one-out over the training circuits; ties go to the larger alpha.

    Uses the closed-form ridge LOO residual e_i / (1 - H_ii), with an unpenalised intercept
    (H = 11'/n + A (A'A + aI)^-1 A', A column-centred). Features are standardised once with
    the statistics of the outer training set; the outer test circuit is never used.
    """
    n = len(ytr)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd == 0] = 1
    A = (Xtr - mu) / sd
    A = A - A.mean(0)
    yc = ytr - ytr.mean()
    err = {}
    for a in ALPHAS:
        H = A @ np.linalg.solve(A.T @ A + a * np.eye(A.shape[1]), A.T) + 1.0 / n
        resid = yc - (H - 1.0 / n) @ yc
        err[a] = np.mean(np.abs(resid / (1 - np.diag(H))))
    best = min(err.values())
    return max(a for a, v in err.items() if v <= best + 1e-12)


def predict_fold(method, X, y, train_idx, test_idx):
    if method == "mean":
        return np.full(len(test_idx), y[train_idx].mean()), None
    cols = FEATURE_GROUPS[method[6:-1]]  # "ridge[group]"
    Xm = X[cols].to_numpy()
    a = choose_alpha(Xm[train_idx], y[train_idx])
    return ridge_predict(Xm[train_idx], y[train_idx], Xm[test_idx], a), a


def run(method, X, y, folds):
    pred = np.full(len(y), np.nan)
    alphas = []
    for tr, te in folds:
        p, a = predict_fold(method, X, y, tr, te)
        pred[te] = p
        alphas.append(a)
    return pred, alphas


def scores(y, pred):
    err = np.abs(pred - y)
    return {"spearman": spearmanr(pred, y)[0], "mae": err.mean(), "median_ae": np.median(err)}


def main():
    rng = np.random.default_rng(SEED)
    X, Y = load()
    designs = list(X.index)
    n = len(designs)
    loo = [(np.array([j for j in range(n) if j != i]), np.array([i])) for i in range(n)]
    te2 = np.array([designs.index(d) for d in SET2_TEST])
    tr2 = np.array([i for i in range(n) if i not in te2])
    methods = ["mean"] + [f"ridge[{g}]" for g in FEATURE_GROUPS]

    out = ROOT / "results/predict"
    out.mkdir(parents=True, exist_ok=True)
    summary, per = [], []
    for target in TARGETS:
        y = Y[target].to_numpy()
        preds = {}
        for m in methods:
            p, alphas = run(m, X, y, loo)
            preds[m] = p
            s = scores(y, p)
            if m == "mean":
                s["spearman"] = np.nan  # LOO artefact (exactly -1), see module docstring
            # set2: one fit on 18 training circuits, scored on the 9 test circuits
            p2, a2 = predict_fold(m, X, y, tr2, te2)
            s2 = scores(y[te2], p2) if m != "mean" else {**scores(y[te2], p2), "spearman": np.nan}
            # permutation test on the primary metric (skip the constant mean predictor)
            perm_p = np.nan
            if m != "mean" and target == TARGETS[0]:
                null = []
                for _ in range(N_PERM):
                    yp = rng.permutation(y)
                    null.append(spearmanr(run(m, X, yp, loo)[0], yp)[0])
                null = np.nan_to_num(np.array(null), nan=0.0)
                perm_p = (np.sum(null >= s["spearman"]) + 1) / (N_PERM + 1)
            summary.append({"target": target, "method": m,
                            "loo_spearman": s["spearman"], "loo_perm_p": perm_p,
                            "loo_mae": s["mae"], "loo_median_ae": s["median_ae"],
                            "set2_spearman": s2["spearman"], "set2_mae": s2["mae"],
                            "alphas_chosen": ";".join(str(a) for a in alphas) if alphas[0] is not None else ""})
            for d, yt, yp in zip(designs, y, p):
                per.append({"target": target, "method": m, "design": d, "true": yt, "pred": yp,
                            "abs_err": abs(yp - yt)})
        print(f"done {target}")

    summ = pd.DataFrame(summary)
    per = pd.DataFrame(per)
    # paired comparisons of absolute errors (LOO, primary target)
    tests = []
    p0 = per[per.target == TARGETS[0]].pivot(index="design", columns="method", values="abs_err")
    for m in methods[1:]:
        for ref in ["mean", "ridge[size]"]:
            if m == ref:
                continue
            d = p0[m] - p0[ref]
            tests.append({"method": m, "vs": ref, "wins": int((d < 0).sum()), "losses": int((d > 0).sum()),
                          "mean_abs_err_diff": d.mean(), "wilcoxon_p": wilcoxon(p0[m], p0[ref]).pvalue})
    tests = pd.DataFrame(tests)

    summ.to_csv(out / "summary.csv", index=False, float_format="%.4g")
    per.to_csv(out / "per_circuit_loo.csv", index=False, float_format="%.4g")
    tests.to_csv(out / "abs_error_tests.csv", index=False, float_format="%.4g")
    with open(out / "run_config.json", "w") as f:
        json.dump({"seed": SEED, "alphas": ALPHAS, "targets": TARGETS, "n_perm": N_PERM,
                   "feature_groups": FEATURE_GROUPS, "log_cols": LOG_COLS, "set2_test": SET2_TEST}, f, indent=2)

    show = summ.drop(columns="alphas_chosen")
    print(show.round(3).to_string(index=False))
    print("\nabsolute-error comparisons (LOO, best_and_reduction_pct):")
    print(tests.round(3).to_string(index=False))
    plot(per, summ)


def plot(per, summ):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = TARGETS[0]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True, sharey=True)
    for ax, m in zip(axes, ["ridge[size]", "ridge[path]", "ridge[all]"]):
        d = per[(per.target == t) & (per.method == m)]
        r = summ[(summ.target == t) & (summ.method == m)].iloc[0]
        ax.scatter(d.true, d.pred, color="#2a9d8f")
        for _, row in d.iterrows():
            ax.annotate(row.design, (row.true, row.pred), fontsize=6, alpha=0.7)
        lim = [0, max(per[per.target == t].true.max(), per[per.target == t].pred.max()) + 2]
        ax.plot(lim, lim, color="#999999", lw=0.8, ls="--")
        ax.set_title(f"{m}\nSpearman={r.loo_spearman:.2f} (perm p={r.loo_perm_p:.3f}), MAE={r.loo_mae:.1f}")
        ax.set_xlabel("true best AND reduction (%)")
    axes[0].set_ylabel("predicted (leave-one-out)")
    fig.suptitle("Predicting an unseen circuit's optimisation potential from its AIG")
    fig.tight_layout()
    fig.savefig(ROOT / "figures/predict_scatter.png", dpi=130)

    s = summ[summ.target == t]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(s))
    ax.bar(x, s.loo_spearman.fillna(0), color=["#bbbbbb", "#e9c46a"] + ["#2a9d8f"] * (len(s) - 2))
    for i, (_, r) in enumerate(s.iterrows()):
        lab = "n/a" if np.isnan(r.loo_perm_p) else f"p={r.loo_perm_p:.3f}"
        ax.text(i, max(r.loo_spearman if not np.isnan(r.loo_spearman) else 0, 0) + 0.02, lab,
                ha="center", fontsize=8)
    ax.set_xticks(x, s.method, rotation=20)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_ylabel("LOO Spearman (pred vs. true)")
    ax.set_title("Which graph features predict optimisation potential? (27 circuits, leave-one-out)")
    fig.tight_layout()
    fig.savefig(ROOT / "figures/predict_groups.png", dpi=130)
    print("\nsaved results/predict/ and figures/predict_*.png")


if __name__ == "__main__":
    main()
