# -*- coding: utf-8 -*-
"""K-Means 超参数（k）验证实验：多种子重复 + 轮廓系数 / 惯量 / 稳定性(ARI)。

用法: python scripts/exp_cluster.py
输出: reports/tuning/kmeans_grid.csv
      reports/tuning/kmeans_summary.csv
      reports/tuning/kmeans_selected.json
      reports/tuning/fig_kmeans.png
"""
import csv
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "ml"))
import cluster as CL  # noqa: E402
import data as D  # noqa: E402

OUT = os.path.join(ROOT, "reports", "tuning")
KS = list(range(2, 11))
SEEDS = [0, 1, 2, 3, 42, 2026]


def comb2(x):
    return x * (x - 1) / 2.0


def adjusted_rand(a, b):
    """调整兰德指数 ARI，衡量两次聚类的标签一致性（与标签置换无关）。"""
    a = np.asarray(a); b = np.asarray(b)
    ua, ub = np.unique(a), np.unique(b)
    tab = np.zeros((len(ua), len(ub)), dtype=np.int64)
    for i, x in enumerate(ua):
        for j, y in enumerate(ub):
            tab[i, j] = int(((a == x) & (b == y)).sum())
    sum_comb = sum(comb2(v) for v in tab.ravel())
    sum_a = sum(comb2(v) for v in tab.sum(axis=1))
    sum_b = sum(comb2(v) for v in tab.sum(axis=0))
    n = len(a)
    expected = sum_a * sum_b / comb2(n) if comb2(n) > 0 else 0
    max_index = 0.5 * (sum_a + sum_b)
    return float((sum_comb - expected) / (max_index - expected)) if max_index != expected else 1.0


def main():
    os.makedirs(OUT, exist_ok=True)
    d = D.load_all(os.path.join(ROOT, "data"))
    R = D.build_matrix(d["inter"], len(d["users"]), len(d["items"]))
    X = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    grid = []
    for k in KS:
        for seed in SEEDS:
            t0 = time.time()
            labels, C, inertia = CL.kmeans(X, k, seed=seed)
            sil = CL.silhouette(X, labels)
            grid.append({"k": k, "seed": seed, "silhouette": round(sil, 4),
                         "inertia": round(float(inertia), 2), "sec": round(time.time() - t0, 3),
                         "labels": labels.tolist()})
    with open(os.path.join(OUT, "kmeans_grid.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["k", "seed", "silhouette", "inertia", "sec"])
        w.writeheader()
        for r in grid:
            w.writerow({kk: r[kk] for kk in ["k", "seed", "silhouette", "inertia", "sec"]})

    summary = []
    for k in KS:
        rows = [r for r in grid if r["k"] == k]
        sils = np.array([r["silhouette"] for r in rows])
        iners = np.array([r["inertia"] for r in rows])
        ref = rows[0]["labels"]
        aris = [adjusted_rand(ref, r["labels"]) for r in rows[1:]]
        summary.append({"k": k, "sil_mean": round(float(sils.mean()), 4),
                        "sil_std": round(float(sils.std()), 4),
                        "inertia_mean": round(float(iners.mean()), 2),
                        "inertia_std": round(float(iners.std()), 2),
                        "ari_mean": round(float(np.mean(aris)), 4),
                        "ari_min": round(float(np.min(aris)), 4),
                        "sec_mean": round(float(np.mean([r["sec"] for r in rows])), 3)})
    with open(os.path.join(OUT, "kmeans_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    best = max(summary, key=lambda r: r["sil_mean"])
    se = (best["sil_std"] or 0.0) / math.sqrt(len(SEEDS))
    thresh = best["sil_mean"] - se
    cands = [r for r in summary if r["sil_mean"] >= thresh]
    chosen = sorted(cands, key=lambda r: r["k"])[0]
    selected = {
        "ks": KS, "seeds": SEEDS, "best_by_mean_silhouette": best,
        "one_se": round(se, 4), "threshold": round(thresh, 4),
        "candidates_within_1se": [r["k"] for r in cands], "chosen_k": chosen["k"],
        "chosen": chosen,
        "note": ("若多个 k 的轮廓系数处于最优值 1 个标准误内，按简约原则选取更小的 k；"
                 "k 越大惯量单调下降但轮廓系数不增，且 k 增大带来更高的解释与维护成本。"),
    }
    with open(os.path.join(OUT, "kmeans_selected.json"), "w", encoding="utf-8") as f:
        json.dump(selected, f, ensure_ascii=False, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=130)
    ks = [r["k"] for r in summary]
    axes[0].errorbar(ks, [r["sil_mean"] for r in summary], yerr=[r["sil_std"] for r in summary],
                     marker="o", capsize=3, color="#1f77b4")
    axes[0].axvline(chosen["k"], color="gray", linestyle=":", label=f"chosen k={chosen['k']}")
    axes[0].set_xlabel("k"); axes[0].set_ylabel("silhouette (mean ± std)")
    axes[0].set_title("K-Means silhouette vs k (6 seeds)")
    axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)
    axes[1].errorbar(ks, [r["inertia_mean"] for r in summary], yerr=[r["inertia_std"] for r in summary],
                     marker="s", capsize=3, color="#d62728")
    axes[1].set_xlabel("k"); axes[1].set_ylabel("inertia (mean ± std)")
    axes[1].set_title("K-Means inertia vs k")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_kmeans.png"))
    plt.close(fig)
    print(json.dumps(selected, ensure_ascii=False, indent=2))
    for r in summary:
        print(r)


if __name__ == "__main__":
    main()
