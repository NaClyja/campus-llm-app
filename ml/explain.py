# -*- coding: utf-8 -*-
"""可核验推荐理由与分数分解。

规则: 每条理由必须引用用户**真实交互过**的物品(来自 R 矩阵), 不允许编造"你关注了X"式泛化话术。
若用户没有历史交互(冷启动), 明确标注 cold_start_popular。
"""
import numpy as np


def item_id(items, j):
    return items[j]["item_id"]


def build_explanation(user_idx, item_j, R, items, S_sim=None, S_score=None, pop=None, topk=2):
    """为 (用户, 物品) 生成可核验理由。

    参数:
      R        : (n_users, n_items) 0/1 交互矩阵(训练集)
      items    : 物品字典列表(与 R 列下标对齐)
      S_sim    : 物品相似度矩阵(ItemKNN 的 S_), 用于给出贡献度与证据物品
      S_score  : 预测分矩阵(可选, 用于 breakdown.total)
      pop      : 训练集物品热度向量(可选)
    返回 dict: reason, reason_type, evidence_items(list[item_id]), breakdown
    """
    interacted = np.where(R[user_idx] > 0)[0]
    item = items[item_j]
    cat = item["category"]
    pop_val = int(pop[item_j]) if pop is not None else None
    if len(interacted) == 0:
        breakdown = {"cf": 0.0, "popularity": pop_val}
        return {
            "reason": f"新用户冷启动：暂无互动记录，先推荐「{cat}」类热门内容",
            "reason_type": "cold_start_popular",
            "evidence_items": [],
            "breakdown": breakdown,
        }
    if S_sim is not None:
        contribs = sorted(((float(S_sim[k, item_j]), int(k)) for k in interacted), reverse=True)
        cf_score = float(sum(c for c, _ in contribs))
    else:
        contribs = [(0.0, int(k)) for k in interacted]
        cf_score = float(S_score[user_idx, item_j]) if S_score is not None else 0.0
    same_cat = [k for _, k in contribs if items[k]["category"] == cat]
    chosen = same_cat[:topk] if same_cat else [k for _, k in contribs[:topk]]
    if same_cat:
        refs = "、".join(f"《{items[k]['title']}》（{cat}）" for k in chosen)
        reason = f"你曾互动过{refs}，本内容同属「{cat}」类别"
        rtype = "history_same_category"
    else:
        refs = "、".join(f"《{items[k]['title']}》" for k in chosen)
        reason = f"你曾互动过{refs}，本内容与你的历史兴趣相近"
        rtype = "history_similar"
    breakdown = {"cf": round(cf_score, 4), "popularity": pop_val,
                 "top_contrib": [{"item_id": item_id(items, k), "sim": round(float(s), 4)}
                                 for s, k in contribs[:topk]]}
    return {"reason": reason, "reason_type": rtype,
            "evidence_items": [item_id(items, k) for k in chosen],
            "breakdown": breakdown}


def verify_reason(expl, R, items, user_idx):
    """校验理由中的 evidence_items 是否确实存在于该用户训练交互中。"""
    interacted_ids = {item_id(items, j) for j in np.where(R[user_idx] > 0)[0]}
    return all(i in interacted_ids for i in expl.get("evidence_items", []))
