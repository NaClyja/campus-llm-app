# -*- coding: utf-8 -*-
"""推荐算法对比与 SocialMF 冷启动复现/改进实验。

用法: python scripts/exp_recommend.py
输出: reports/recommend/
  recommend_compare.csv     主对比表(多种子均值±std)
  socialmf_alpha_grid.csv   alpha 网格(seed=42)
  socialmf_seeds.csv        MF/SocialMF 多种子结果
  cold_start_analysis.json  冷启动用户统计与社交正则方向验证
  recommend_best.json       最终方案与关键数字
  fig_recommend.png         推荐指标对比图
"""
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "ml"))
import data as D  # noqa: E402
import recommend as RC  # noqa: E402
import train as T  # noqa: E402

OUT = os.path.join(ROOT, "reports", "recommend")
SEEDS = [42, 0, 1, 2, 2026]
K = 10
EPOCHS = 40


def evaluate(Rtr, Rte, S):
    return {
        "p@10": round(RC.precision_at_k(Rtr, Rte, S, K), 4),
        "r@10": round(RC.recall_at_k(Rtr, Rte, S, K), 4),
        "ndcg@10": round(RC.ndcg_at_k(Rtr, Rte, S, K), 4),
        **RC.cold_start_metrics(Rtr, Rte, S, K),
    }


def cold_fallback(S_base, Rtr, S_ik, min_inter=3, gamma=0.5):
    """冷启动回退: 训练交互 < min_inter 的用户, 将 SocialMF 分与 ItemKNN 分归一化后混合。"""
    cnt = (Rtr > 0).sum(axis=1)
    cold = cnt < min_inter
    S = S_base.copy()
    if cold.any() and np.abs(S_base[cold]).max() > 0:
        S[cold] = gamma * S_ik[cold] / (np.abs(S_ik[cold]).max() + 1e-9) + \
                  (1 - gamma) * S_base[cold] / (np.abs(S_base[cold]).max() + 1e-9)
    return S


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    d = D.load_all(os.path.join(ROOT, "data"))
    users, items = d["users"], d["items"]
    R = D.build_matrix(d["inter"], len(users), len(items))
    Rtr, Rte = T._leave_out(R, ratio=0.2, seed=42)
    W = np.zeros((len(users), len(users)), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], len(users)):
        W[a, b] = W[b, a] = w
    cnt = (Rtr > 0).sum(axis=1)
    cold_idx = np.where(cnt < 3)[0]

    # ---------- 确定性模型 ----------
    pop = RC.Popularity().fit(Rtr)
    ik = RC.ItemKNN(topk=30).fit(Rtr)
    S_pop = pop.score(Rtr)
    S_ik = ik.score(Rtr)

    # ---------- alpha 网格（seed=42）----------
    alpha_rows = []
    for alpha in [0.0, 0.1, 0.3, 0.6, 1.0, 1.5, 2.0]:
        t0 = time.time()
        m = RC.SocialMF(k=16, epochs=EPOCHS, alpha=alpha, seed=42, social_rule="grad").fit(Rtr, W)
        S = m.score(Rtr)
        ev = evaluate(Rtr, Rte, S)
        alpha_rows.append({"alpha": alpha, "p@10": ev["p@10"], "r@10": ev["r@10"],
                           "ndcg@10": ev["ndcg@10"], "cold_p@10": ev["cold_p@10"],
                           "cold_ndcg@10": ev["cold_ndcg@10"],
                           "sec": round(time.time() - t0, 2)})
    write_csv(os.path.join(OUT, "socialmf_alpha_grid.csv"), alpha_rows)

    # ---------- 多种子：MF / SocialMF legacy / fixed / hybrid ----------
    seed_rows = []
    for name, rule in [("mf", None), ("socialmf_legacy", "legacy"),
                       ("socialmf_fixed", "grad")]:
        for seed in SEEDS:
            t0 = time.time()
            if name == "mf":
                m = RC.MF(k=16, epochs=EPOCHS, seed=seed).fit(Rtr)
            else:
                alpha = 1.0 if rule == "grad" else 0.6
                m = RC.SocialMF(k=16, epochs=EPOCHS, alpha=alpha, seed=seed, social_rule=rule).fit(Rtr, W)
            S = m.score(Rtr)
            ev = evaluate(Rtr, Rte, S)
            seed_rows.append({"model": name, "seed": seed, **ev,
                              "sec": round(time.time() - t0, 2)})
            if name == "socialmf_fixed":
                S_h = cold_fallback(S, Rtr, S_ik, gamma=0.5)
                ev_h = evaluate(Rtr, Rte, S_h)
                seed_rows.append({"model": "socialmf_fixed_cold_fallback", "seed": seed, **ev_h,
                                  "sec": round(time.time() - t0, 2)})
    write_csv(os.path.join(OUT, "socialmf_seeds.csv"), seed_rows)

    # ---------- 汇总表 ----------
    groups = {
        "Popularity": [{"p@10": ev["p@10"], "r@10": ev["r@10"], "ndcg@10": ev["ndcg@10"],
                        "cold_p@10": ev["cold_p@10"], "cold_ndcg@10": ev["cold_ndcg@10"]}
                       for ev in [evaluate(Rtr, Rte, S_pop)]],
        "ItemKNN(topk=30)": [{"p@10": ev["p@10"], "r@10": ev["r@10"], "ndcg@10": ev["ndcg@10"],
                              "cold_p@10": ev["cold_p@10"], "cold_ndcg@10": ev["cold_ndcg@10"]}
                             for ev in [evaluate(Rtr, Rte, S_ik)]],
    }
    for name in ["mf", "socialmf_legacy", "socialmf_fixed", "socialmf_fixed_cold_fallback"]:
        rows = [r for r in seed_rows if r["model"] == name]
        groups[name] = [{k: r[k] for k in ["p@10", "r@10", "ndcg@10", "cold_p@10", "cold_ndcg@10"]}
                        for r in rows]
    summary = []
    for name, rows in groups.items():
        rec = {"model": name, "n_runs": len(rows)}
        for k in ["p@10", "r@10", "ndcg@10", "cold_p@10", "cold_ndcg@10"]:
            vals = np.array([r[k] for r in rows], dtype=float)
            rec[f"{k}_mean"] = round(float(vals.mean()), 4)
            rec[f"{k}_std"] = round(float(vals.std()), 4)
        summary.append(rec)
    write_csv(os.path.join(OUT, "recommend_compare.csv"), summary)

    # ---------- 冷启动原因分析 ----------
    m_legacy = RC.SocialMF(k=16, epochs=EPOCHS, alpha=0.6, seed=42, social_rule="legacy").fit(Rtr, W)
    m_fixed = RC.SocialMF(k=16, epochs=EPOCHS, alpha=1.0, seed=42, social_rule="grad").fit(Rtr, W)

    def mean_friend_dist(P):
        ds = []
        for i in cold_idx:
            if W[i].sum() > 0:
                num = (W[i] * np.linalg.norm(P[i] - P, axis=1)).sum()
                ds.append(num / W[i].sum())
        return float(np.mean(ds)) if ds else 0.0

    def cold_scores(Rmat, n_items=60):
        # 冷启动用户得分分布的标准差均值: 越小说明排序越接近随机/并列
        return float(np.mean([np.std(S[i]) for i in range(0)])) if False else None

    S_legacy = m_legacy.score(Rtr)
    S_fixed = m_fixed.score(Rtr)
    analysis = {
        "split": {"ratio": 0.2, "seed": 42, "train_interactions": int(Rtr.sum()),
                  "test_interactions": int(Rte.sum())},
        "cold_users": int(len(cold_idx)),
        "cold_train_inter_count_dist": {str(k): int(v) for k, v in
                                        zip(*np.unique(cnt[cold_idx], return_counts=True))},
        "cold_avg_test_items": round(float(Rte[cold_idx].sum(axis=1).mean()), 2),
        "cold_friend_degree_mean": round(float(W[cold_idx].sum(axis=1).mean()), 2),
        "embedding_distance_to_friends": {
            "legacy_sign_alpha0.6": round(mean_friend_dist(m_legacy.P_), 4),
            "fixed_sign_alpha1.0": round(mean_friend_dist(m_fixed.P_), 4)},
        "cold_p@10": {
            "socialmf_legacy": evaluate(Rtr, Rte, S_legacy)["cold_p@10"],
            "socialmf_fixed_alpha1.0": evaluate(Rtr, Rte, S_fixed)["cold_p@10"],
            "socialmf_fixed_cold_fallback": evaluate(Rtr, Rte, cold_fallback(S_fixed, Rtr, S_ik, gamma=0.5))["cold_p@10"],
            "itemknn": evaluate(Rtr, Rte, S_ik)["cold_p@10"]},
        "legacy_reproduce_check": {
            "seed": 42, "alpha": 0.6, "epochs": EPOCHS,
            "p@10": evaluate(Rtr, Rte, S_legacy)["p@10"],
            "cold_p@10": evaluate(Rtr, Rte, S_legacy)["cold_p@10"]},
    }
    with open(os.path.join(OUT, "cold_start_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(analysis, f, ensure_ascii=False, indent=2)

    # ---------- 最佳方案汇总 ----------
    best = {r["model"]: r for r in summary}
    with open(os.path.join(OUT, "recommend_best.json"), "w", encoding="utf-8") as f:
        json.dump({"K": K, "epochs": EPOCHS, "seeds": SEEDS, "summary": summary,
                   "cold_analysis": analysis, "alpha_grid": alpha_rows}, f,
                  ensure_ascii=False, indent=2)

    # ---------- 图 ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = ["Popularity", "ItemKNN(topk=30)", "mf", "socialmf_legacy",
             "socialmf_fixed", "socialmf_fixed_cold_fallback"]
    labels = ["Popularity", "ItemKNN", "MF", "SocialMF\n(legacy)", "SocialMF\n(fixed)",
              "SocialMF+fallback"]
    by = {r["model"]: r for r in summary}
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=130)
    axes[0].bar(x, [by[n]["p@10_mean"] for n in names],
                yerr=[by[n]["p@10_std"] for n in names], capsize=3, color="#4c72b0")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=8)
    axes[0].set_ylabel("P@10"); axes[0].set_title("Overall P@10 (mean ± std, 5 seeds)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[1].bar(x, [by[n]["cold_p@10_mean"] for n in names],
                yerr=[by[n]["cold_p@10_std"] for n in names], capsize=3,
                color="#dd8452")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("Cold-start P@10"); axes[1].set_title("Cold-start P@10 (20 users)")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_recommend.png"))
    plt.close(fig)

    for r in summary:
        print(r)
    print("cold analysis:", json.dumps(analysis, ensure_ascii=False))


if __name__ == "__main__":
    main()
