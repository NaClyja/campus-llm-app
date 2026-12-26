# -*- coding: utf-8 -*-
"""选做实验：新用户引导（冷启动） + 推荐多样性与新颖性指标。

用法: python scripts/exp_optional.py
输出: reports/optional/
  onboarding_results.csv   引导前后冷启动指标对比
  diversity_metrics.csv    ItemKNN 与 MMR 重排的多样性/新颖性/准确性对比
  optional_summary.json / optional_summary.md / fig_optional.png
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(ROOT, "ml"))
import data as D  # noqa: E402
import recommend as RC  # noqa: E402
import train as T  # noqa: E402

OUT = os.path.join(ROOT, "reports", "optional")
K = 10
# 数据生成时 group_id -> 偏好类别(用于模拟新用户引导时选择的兴趣标签)
GROUP_PREF = {0: ["课程资料", "讲座信息"], 1: ["社团活动", "讲座信息"],
              2: ["二手交易", "失物招领"], 3: ["失物招领", "二手交易"]}


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def cold_eval(Rtr, Rte, S, k=K, min_inter=3, cold=None):
    if cold is None:
        cold = np.where((Rtr > 0).sum(axis=1) < min_inter)[0]
    p = r = nd = 0.0
    for i in cold:
        cand = [j for j in np.argsort(S[i])[::-1] if Rtr[i, j] == 0][:k]
        hits = [Rte[i, j] for j in cand]
        p += sum(hits) / k
        tot = Rte[i].sum()
        r += sum(hits) / tot if tot > 0 else 0.0
        dcg = sum(v / np.log2(rk + 2) for rk, v in enumerate(hits))
        ideal = sorted(Rte[i][Rtr[i] == 0], reverse=True)[:k]
        idcg = sum(v / np.log2(rk + 2) for rk, v in enumerate(ideal))
        nd += dcg / idcg if idcg > 0 else 0.0
    n = len(cold)
    return {"cold_users": int(n), "cold_p@10": round(float(p / n), 4),
            "cold_r@10": round(float(r / n), 4), "cold_ndcg@10": round(float(nd / n), 4)}


def add_onboarding(Rtr, Rte, users, items, group_pref=GROUP_PREF, per_cat=2):
    """给冷启动用户注入引导伪交互: 按所选兴趣标签取该类别训练集热门物品。"""
    Rtr2 = Rtr.copy()
    Rte2 = Rte.copy()
    cold = np.where((Rtr > 0).sum(axis=1) < 3)[0]
    item_cat = [it["category"] for it in items]
    pop = Rtr.sum(axis=0)
    for i in cold:
        gid = int(users[i]["group_id"])
        cats = group_pref.get(gid, ["课程资料", "讲座信息"])
        added = []
        for cat in cats:
            idx = [j for j, c in enumerate(item_cat) if c == cat and Rtr[i, j] == 0]
            idx.sort(key=lambda j: -pop[j])
            added += idx[:per_cat]
        for j in added:
            Rtr2[i, j] = 1.0
            Rte2[i, j] = 0.0        # 伪交互不参与测试评分, 防止泄漏
    return Rtr2, Rte2, cold


def diversity_metrics(Rtr, Rte, S, S_sim, pop, k=K):
    """ILD / novelty / coverage / P@10(全量用户, 已剔除已读物品)。"""
    n = S.shape[0]
    ild_all, nov_all, hit_all = [], [], []
    rec_items = set()
    total_pop = float(pop.sum()) + 1e-9
    for i in range(n):
        cand = [int(j) for j in np.argsort(S[i])[::-1] if Rtr[i, j] == 0][:k]
        if len(cand) < 2:
            continue
        M = S_sim[np.ix_(cand, cand)]
        iu = np.triu_indices(len(cand), 1)
        ild_all.append(float(1.0 - M[iu].mean()))
        nov_all.append(float(np.mean([-np.log2((pop[j] + 1e-9) / total_pop) for j in cand])))
        hit_all.append(sum(Rte[i, j] for j in cand) / k)
        rec_items.update(cand)
    return {"ild": round(float(np.mean(ild_all)), 4), "novelty": round(float(np.mean(nov_all)), 4),
            "coverage": round(len(rec_items) / S.shape[1], 4),
            "p@10": round(float(np.mean(hit_all)), 4)}


def mmr_rerank(S, S_sim, Rtr, lam=0.7, k=K):
    """最大边际相关(MMR)重排: score = lam*rel - (1-lam)*max_{j in chosen} sim(i,j)。"""
    out = np.full_like(S, -1e9)
    for i in range(S.shape[0]):
        cand = [int(j) for j in np.argsort(S[i])[::-1] if Rtr[i, j] == 0][:max(k * 4, 40)]
        chosen = []
        re = S[i].copy()
        while len(chosen) < k and cand:
            if not chosen:
                best = max(cand, key=lambda j: re[j])
            else:
                best = max(cand, key=lambda j: lam * re[j] - (1 - lam) * max(S_sim[j, c] for c in chosen))
            chosen.append(best)
            cand.remove(best)
        for rank_j, j in enumerate(chosen):
            out[i, j] = len(chosen) - rank_j
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    d = D.load_all(os.path.join(ROOT, "data"))
    users, items = d["users"], d["items"]
    R = D.build_matrix(d["inter"], len(users), len(items))
    Rtr, Rte = T._leave_out(R, ratio=0.2, seed=42)
    pop = Rtr.sum(axis=0)

    # ========== 1) 冷启动：新用户引导 ==========
    rows = []
    cold = np.where((Rtr > 0).sum(axis=1) < 3)[0]
    ik0 = RC.ItemKNN(topk=30).fit(Rtr)
    S0 = ik0.score(Rtr)
    rows.append({"strategy": "ItemKNN (无引导)", **cold_eval(Rtr, Rte, S0, cold=cold)})

    Rtr2, Rte2, _ = add_onboarding(Rtr, Rte, users, items)
    ik1 = RC.ItemKNN(topk=30).fit(Rtr2)
    S1 = ik1.score(Rtr2)
    rows.append({"strategy": "ItemKNN + 兴趣标签引导(每类2条伪交互)", **cold_eval(Rtr2, Rte2, S1, cold=cold)})

    # 对照: 随机热门伪交互(不选兴趣标签) —— 验证提升不是单纯多加数据的功劳
    Rtr3, Rte3 = Rtr.copy(), Rte.copy()
    hot = [int(j) for j in np.argsort(-pop)[:10]]
    for i in cold:
        for j in hot[:4]:
            if Rtr3[i, j] == 0:
                Rtr3[i, j] = 1.0
                Rte3[i, j] = 0.0
    S3 = RC.ItemKNN(topk=30).fit(Rtr3).score(Rtr3)
    rows.append({"strategy": "ItemKNN + 随机热门伪交互(对照)", **cold_eval(Rtr3, Rte3, S3, cold=cold)})

    # SocialMF(修正符号) + 冷启动回退 的引导前后对比(用简化的 SocialMF)
    from exp_recommend import cold_fallback
    W = np.zeros((len(users), len(users)), dtype=np.float32)
    for a, b, w in D.social_edges(d["social"], len(users)):
        W[a, b] = W[b, a] = w
    for label, Rtrx, Rtex, S_ik in [("SocialMF+回退 (无引导)", Rtr, Rte, S0),
                                    ("SocialMF+回退 + 兴趣标签引导", Rtr2, Rte2, S1)]:
        m = RC.SocialMF(k=16, epochs=40, alpha=1.0, seed=42).fit(Rtrx, W)
        Sx = cold_fallback(m.score(Rtrx), Rtrx, S_ik, gamma=0.5)
        rows.append({"strategy": label, **cold_eval(Rtrx, Rtex, Sx, cold=cold)})
    write_csv(os.path.join(OUT, "onboarding_results.csv"), rows)

    # ========== 2) 多样性与新颖性 ==========
    S_sim = ik0.S_
    div_rows = []
    for name, S_use in [("ItemKNN 原始排序", S0),
                        ("MMR lambda=0.9", mmr_rerank(S0, S_sim, Rtr, lam=0.9)),
                        ("MMR lambda=0.7", mmr_rerank(S0, S_sim, Rtr, lam=0.7)),
                        ("MMR lambda=0.5", mmr_rerank(S0, S_sim, Rtr, lam=0.5))]:
        div_rows.append({"method": name, **diversity_metrics(Rtr, Rte, S_use, S_sim, pop)})
    write_csv(os.path.join(OUT, "diversity_metrics.csv"), div_rows)

    summary = {"onboarding": rows, "diversity": div_rows,
               "params": {"K": K, "split": "ratio=0.2,seed=42", "cold_users": int(len(cold)),
                          "onboarding_policy": "group_id 偏好类别每类取训练集热门2条作伪交互"}}
    with open(os.path.join(OUT, "optional_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    md = ["# 选做实验：新用户引导 + 多样性与新颖性", "",
          "## 1. 冷启动新用户引导（20 名冷启动用户）", "",
          "| 策略 | 冷启动 P@10 | R@10 | NDCG@10 |", "|---|---|---|---|"] + \
         [f"| {r['strategy']} | {r['cold_p@10']} | {r['cold_r@10']} | {r['cold_ndcg@10']} |" for r in rows] + \
         ["", "说明：引导策略为注册时选择 2 个兴趣类别，系统按每类训练集热门物品注入 2 条伪交互（共 4 条），",
          "伪交互从测试集剔除避免泄漏；随机热门伪交互作为对照，用于区分“兴趣匹配”与“仅仅增加数据”的贡献。", "",
          "## 2. 推荐多样性与新颖性（全量 320 用户 Top-10）", "",
          "| 方法 | ILD（越大越多样） | Novelty（越大越新颖） | Coverage | P@10 |", "|---|---|---|---|---|"] + \
         [f"| {r['method']} | {r['ild']} | {r['novelty']} | {r['coverage']} | {r['p@10']} |" for r in div_rows] + \
         ["", "指标定义：ILD = 1 − 列表内物品两两余弦相似度均值；Novelty = 平均 −log2(pop/T)；",
          "Coverage = 被推荐到的不同物品数 / 60；MMR 用 λ 控制相关性与多样性的权衡（λ 越小越多样）。"]
    with open(os.path.join(OUT, "optional_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    import plot_style
    plt = plot_style.setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=130)
    labels = [r["strategy"].replace(" ", "\n") for r in rows]
    axes[0].bar(range(len(rows)), [r["cold_p@10"] for r in rows], color="#4c72b0")
    axes[0].set_xticks(range(len(rows))); axes[0].set_xticklabels(labels, fontsize=7)
    axes[0].set_ylabel("Cold-start P@10"); axes[0].set_title("Onboarding vs cold-start P@10")
    axes[0].grid(axis="y", alpha=0.3)
    x = np.arange(len(div_rows))
    axes[1].plot(x, [r["p@10"] for r in div_rows], marker="o", label="P@10")
    axes[1].plot(x, [r["ild"] for r in div_rows], marker="s", label="ILD")
    axes[1].plot(x, [r["novelty"] for r in div_rows], marker="^", label="Novelty")
    axes[1].set_xticks(x); axes[1].set_xticklabels([r["method"] for r in div_rows], fontsize=7, rotation=15)
    axes[1].set_title("Diversity / novelty vs accuracy"); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_optional.png"))
    plt.close(fig)
    print("\n".join(md))


if __name__ == "__main__":
    main()
