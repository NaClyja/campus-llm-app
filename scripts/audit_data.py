# -*- coding: utf-8 -*-
"""数据审计脚本：生成数据说明书所需的统计量。

用法: python scripts/audit_data.py [--data data] [--out reports/data]
输出: reports/data/data_card.json / label_stats.csv / context_stats.csv / audit.md
"""
import argparse
import csv
import json
import os
import re
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "ml"))
import data as D  # noqa: E402

CUES = {
    "ad": re.compile(r"微信|代写|刷单|返利|私聊|包过|出售|免费领|代理"),
    "abuse": re.compile(r"脑子|笑死|滚|丢人|没上过学"),
    "privacy": re.compile(r"身份证|手机号|住址|钥匙"),
}
LABELS = ["abuse", "ad", "normal", "privacy"]


def cue_predict(text):
    """仅用于审计：按类别提示词给出一个可解释的弱标签。"""
    hits = [k for k, pat in CUES.items() if pat.search(text)]
    return hits[0] if len(hits) == 1 else ("normal" if not hits else "conflict")


def pct(x, n):
    return round(100.0 * x / n, 2) if n else 0.0


def leave_out_counts(inter, n_users, n_items, ratio=0.2, seed=42):
    """按 ml/train.py 的留出方式统计训练/测试规模与冷启动用户数。"""
    R = D.build_matrix(inter, n_users, n_items)
    rng = np.random.default_rng(seed)
    Rtr, Rte = np.zeros_like(R), np.zeros_like(R)
    for i in range(R.shape[0]):
        idx = np.where(R[i] > 0)[0]
        if len(idx) < 2:
            Rtr[i, idx] = R[i, idx]
            continue
        rng.shuffle(idx)
        cut = max(1, int(len(idx) * ratio))
        Rte[i, idx[:cut]] = 1.0
        Rtr[i, idx[cut:]] = 1.0
    cold = int(((Rtr > 0).sum(axis=1) < 3).sum())
    return {"train_interactions": int(Rtr.sum()), "test_interactions": int(Rte.sum()),
            "cold_users": cold, "ratio": ratio, "seed": seed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="reports/data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = D.load_all(a.data)
    users, items, inter, texts, ctx, social = (
        d["users"], d["items"], d["inter"], d["texts"], d["context"], d["social"])

    # ---------- D1 交互 ----------
    n_u, n_i = len(users), len(items)
    per_user = Counter(r["user_id"] for r in inter)
    per_item = Counter(r["item_id"] for r in inter)
    noise = sum(int(r["is_noise"]) for r in inter)
    d1 = {
        "n_users": n_u, "n_items": n_i, "n_interactions": len(inter),
        "users_per_inter_min": min(per_user.values()) if per_user else 0,
        "users_zero_inter": n_u - len(per_user),
        "density": round(len(inter) / (n_u * n_i), 4),
        "noise_count": noise, "noise_rate_pct": pct(noise, len(inter)),
        "action_dist": dict(Counter(r["action"] for r in inter)),
        "device_dist": dict(Counter(r["device"] for r in inter)),
        "user_inter_min": int(min(per_user.values())),
        "user_inter_max": int(max(per_user.values())),
        "user_inter_median": float(np.median(list(per_user.values()))),
        "item_inter_min": int(min(per_item.values())),
        "item_inter_max": int(max(per_item.values())),
    }

    # ---------- D3 社交 ----------
    deg = Counter()
    for e in social:
        deg[e["src"]] += 1
        deg[e["dst"]] += 1
    d3 = {"n_edges": len(social), "n_isolated_users": n_u - len(deg),
          "avg_degree": round(2 * len(social) / n_u, 2),
          "max_degree": max(deg.values()) if deg else 0,
          "weight_min": min(float(e["weight"]) for e in social),
          "weight_max": max(float(e["weight"]) for e in social)}

    # ---------- D2 文本 ----------
    label_dist = Counter(t["label"] for t in texts)
    source_dist = Counter(t["label_source"] for t in texts)
    rows = []
    for lab in LABELS:
        sub = [t for t in texts if t["label"] == lab]
        hit = sum(1 for t in sub if cue_predict(t["text"]) == lab)
        rows.append({"label": lab, "count": len(sub), "pct": pct(len(sub), len(texts)),
                     "cue_consistent": hit, "cue_consistent_rate_pct": pct(hit, len(sub))})
    by_src = {}
    for src in ["groupA", "groupB"]:
        sub = [t for t in texts if t["label_source"] == src]
        consist = sum(1 for t in sub if cue_predict(t["text"]) == t["label"])
        by_src[src] = {"count": len(sub), "pct": pct(len(sub), len(texts)),
                       "cue_consistent_rate_pct": pct(consist, len(sub))}
    # 近似标注一致性：弱标签(关键词规则)与人工标签的一致率与 Cohen's kappa
    pred = [cue_predict(t["text"]) for t in texts]
    gold = [t["label"] for t in texts]
    agree = sum(1 for p, g in zip(pred, gold) if p == g) / len(texts)
    po = agree
    pe = sum(Counter(gold)[c] / len(texts) * Counter(pred)[c] / len(texts) for c in set(gold))
    kappa = (po - pe) / (1 - pe) if pe < 1 else 0.0
    d2 = {"n_texts": len(texts), "label_dist": dict(label_dist),
          "source_dist": dict(source_dist), "by_source": by_src,
          "cue_rule_agreement_pct": round(po * 100, 2),
          "cohen_kappa_rule_vs_label": round(kappa, 4),
          "label_stats": rows,
          "noise_group_share_pct": by_src["groupB"]["pct"]}

    # ---------- D4 情境 ----------
    hour = Counter(int(r["hour"]) for r in ctx)
    evening_col = "is_evening" if "is_evening" in ctx[0] else "is_weekend"
    ctx_stats = {
        "n_rows": len(ctx),
        "hour_bins": {
            "00-05": sum(v for k, v in hour.items() if k < 6),
            "06-11": sum(v for k, v in hour.items() if 6 <= k < 12),
            "12-17": sum(v for k, v in hour.items() if 12 <= k < 18),
            "18-23": sum(v for k, v in hour.items() if k >= 18),
        },
        "evening_or_col": evening_col,
        "evening_rate_pct": pct(sum(int(r[evening_col]) for r in ctx), len(ctx)),
        "device_dist": dict(Counter(r["device"] for r in ctx)),
    }

    split = leave_out_counts(inter, n_u, n_i)
    card = {"dataset_counts": {"users": n_u, "items": n_i, "social": len(social),
                               "interactions": len(inter), "texts": len(texts),
                               "context": len(ctx)},
            "D1_interactions": d1, "D2_texts": d2, "D3_social": d3,
            "D4_context": ctx_stats, "recommend_split_seed42": split,
            "dept_dist": dict(Counter(u["dept"] for u in users)),
            "group_dist": dict(Counter(str(u["group_id"]) for u in users)),
            "category_dist_items": dict(Counter(it["category"] for it in items))}
    with open(os.path.join(a.out, "data_card.json"), "w", encoding="utf-8") as f:
        json.dump(card, f, ensure_ascii=False, indent=2)
    with open(os.path.join(a.out, "label_stats.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = ["# 数据审计报告（由 scripts/audit_data.py 输出）", "",
             f"- D1 交互：{len(inter)} 条（{n_u} 用户 × {n_i} 内容，密度 {d1['density']}），"
             f"误点噪声 is_noise=1 共 {noise} 条（{d1['noise_rate_pct']}%）",
             f"- D2 文本：{len(texts)} 条，标签分布 {dict(label_dist)}；第二标注组 groupB "
             f"{by_src['groupB']['count']} 条（{by_src['groupB']['pct']}%）",
             f"- D3 社交：{len(social)} 条边，平均度 {d3['avg_degree']}，孤立用户 {d3['n_isolated_users']}",
             f"- D4 情境：{len(ctx)} 行，晚间比例 {ctx_stats['evening_rate_pct']}%"
             f"（字段 {evening_col}，原字段名 is_weekend 与语义不符已修正）",
             f"- 推荐评测留出（ratio=0.2, seed=42）：训练 {split['train_interactions']} 条、"
             f"测试 {split['test_interactions']} 条，冷启动用户 {split['cold_users']} 名（训练交互<3）",
             "", "## D2 标注一致性（弱标签规则 vs 人工标签）", "",
             f"- 一致率 {d2['cue_rule_agreement_pct']}%，Cohen's kappa = {d2['cohen_kappa_rule_vs_label']}",
             f"- groupA 一致率 {by_src['groupA']['cue_consistent_rate_pct']}%，"
             f"groupB 一致率 {by_src['groupB']['cue_consistent_rate_pct']}%",
             "", "| 标签 | 条数 | 占比% | 关键词规则一致数 | 一致率% |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['label']} | {r['count']} | {r['pct']} | {r['cue_consistent']} | {r['cue_consistent_rate_pct']} |")
    with open(os.path.join(a.out, "audit.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(json.dumps(card, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
