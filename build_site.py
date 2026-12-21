"""Build the project web page (site/index.html) from the experiment outputs.

Every number on the page comes from results/ (and the AIG drawing from the dataset),
so rerunning the experiments and then this script keeps the page in step.

Usage:  python build_site.py      (after graph_features.py, predict_potential.py, recommend.py)
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from visualize_aig import assign_levels, load_design_graphs, to_networkx  # noqa: E402

import networkx as nx  # noqa: E402


def cone(design="ss_pcm", po_index=87, depth=8):
    """Fan-in cone of one output, laid out by logic level, for the hero drawing."""
    G = to_networkx(load_design_graphs()[design])
    pos_nodes = sorted(n for n, d in G.nodes(data=True) if d["kind"] == 1)
    root = pos_nodes[po_index]
    keep = nx.single_source_shortest_path_length(G.reverse(copy=False), root, cutoff=depth)
    sub = G.subgraph(keep).copy()
    lev = assign_levels(sub)
    by = {}
    for n in sorted(sub):
        by.setdefault(lev[n], []).append(n)
    nodes = []
    for l, ns in by.items():
        for i, n in enumerate(ns):
            nodes.append({"id": n, "t": sub.nodes[n]["kind"], "l": l, "x": (i + 0.5) / len(ns)})
    edges = [{"s": u, "d": v, "inv": d["inv"]} for u, v, d in sub.edges(data=True)]
    return {"design": design, "root": root, "nodes": nodes, "edges": edges,
            "depth": max(lev.values())}


def main():
    r = ROOT / "results"
    feats = pd.read_csv(r / "graph_features.csv", index_col="design")
    rec = pd.read_csv(r / "recommend/per_circuit_loo.csv")
    rec_sum = pd.read_csv(r / "recommend/summary_loo.csv", index_col="method")
    rec_set2 = pd.read_csv(r / "recommend/summary_set2.csv", index_col="method")
    vs = pd.read_csv(r / "recommend/vs_global_tests.csv")
    mantel = pd.read_csv(r / "recommend/h1_mantel.csv")
    pred_sum = pd.read_csv(r / "predict/summary.csv")
    pred = pd.read_csv(r / "predict/per_circuit_loo.csv")
    ptests = pd.read_csv(r / "predict/abs_error_tests.csv")

    t0 = "best_and_reduction_pct"
    pp = pred[(pred.target == t0) & (pred.method == "ridge[path]")].set_index("design")

    circuits = []
    for d in feats.index:
        row = rec[rec.test == d].set_index("method")
        circuits.append({
            "name": d,
            "and": int(feats.at[d, "n_and"]), "depth": int(feats.at[d, "depth"]),
            "stdpo": round(float(feats.at[d, "std_po_level"]), 2),
            "fanout": int(feats.at[d, "max_fanout"]),
            "best": round(float(feats.at[d, "best_and_reduction_pct"]), 1),
            "predpath": round(float(pp.at[d, "pred"]), 1),
            "global": round(float(row.at["global", "pct@1"]), 3),
            "knn": round(float(row.at["knn[all]", "pct@1"]), 3),
            "gate": round(float(row.at["gate[path]", "pct@1"]), 3),
            "kernel": round(float(row.at["kernel[all]", "pct@1"]), 3),
            "oracle": round(float(row.at["oracle-knn", "pct@1"]), 3),
            "nn": row.at["knn[all]", "neighbours"].split(";"),
            "kc": row.at["kernel[all]", "neighbours"].split(";")[0],
        })

    s = pred_sum[pred_sum.target == t0].set_index("method")
    v1 = vs[(vs.protocol == "loo") & (vs.K == 1)].set_index("method")

    def pt(a, b):
        x = ptests[(ptests.method == a) & (ptests.vs == b)].iloc[0]
        return {"w": int(x.wins), "l": int(x.losses), "p": round(float(x.wilcoxon_p), 3)}

    data = {
        "cone": cone(),
        "circuits": circuits,
        "rq1": [{"m": m, "rho": None if pd.isna(s.at[m, "loo_spearman"]) else round(float(s.at[m, "loo_spearman"]), 2),
                 "p": None if pd.isna(s.at[m, "loo_perm_p"]) else round(float(s.at[m, "loo_perm_p"]), 3),
                 "mae": round(float(s.at[m, "loo_mae"]), 2),
                 "s2": None if pd.isna(s.at[m, "set2_spearman"]) else round(float(s.at[m, "set2_spearman"]), 2)}
                for m in s.index],
        "rq1tests": {"path_mean": pt("ridge[path]", "mean"), "path_size": pt("ridge[path]", "ridge[size]")},
        "rq2": [{"m": m, "p1": round(float(rec_sum.at[m, "pct@1"]), 3), "p5": round(float(rec_sum.at[m, "pct@5"]), 3),
                 "p10": round(float(rec_sum.at[m, "pct@10"]), 3),
                 "s2": round(float(rec_set2.at[m, "pct@1"]), 3),
                 "w": None if m not in v1.index else f"{int(v1.at[m, 'wins'])}／{int(v1.at[m, 'ties'])}／{int(v1.at[m, 'losses'])}",
                 "pv": None if m not in v1.index else round(float(v1.at[m, "wilcoxon_p"]), 3)}
                for m in rec_sum.index],
        "mantel": [{"g": x.feature_group, "rho": round(float(x.mantel_rho), 3), "p": round(float(x.perm_p_one_sided), 3)}
                   for x in mantel.itertuples()],
    }
    tpl = (ROOT / "site/template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = tpl.replace("/*DATA*/null", payload)
    (ROOT / "site" / "index.html").write_text(html, encoding="utf-8")
    print(f"wrote site/index.html ({len(html) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
