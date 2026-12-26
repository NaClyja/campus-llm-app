# -*- coding: utf-8 -*-
"""推荐服务引擎：预计算、TTL 缓存、批量推荐、发布入池与可核验理由。

设计:
  - ItemKNN 相似度矩阵 S_sim 与全量预测分 S_base = R @ S_sim 在启动时预计算一次;
  - 每个用户的候选排序 static_order (已剔除已交互物品) 在启动时预计算;
  - 推荐接口只做切片 + 组装, 结果按 (user,k,version) 做 TTL/LRU 缓存;
  - 发布审核通过的新内容进入 new_items 池, 版本号 +1 使缓存失效;
  - 理由由 ml/explain.py 生成, 引用用户真实交互物品, 可核验。
"""
import csv
import json
import os
import time
from collections import OrderedDict

import numpy as np

import data as D
import explain as EX
import recommend as RC


class TTLCache:
    def __init__(self, ttl=300.0, maxsize=512):
        self.ttl = ttl
        self.maxsize = maxsize
        self.data = OrderedDict()

    def get(self, key):
        item = self.data.get(key)
        if item is None:
            return None
        ts, val = item
        if time.time() - ts > self.ttl:
            self.data.pop(key, None)
            return None
        self.data.move_to_end(key)
        return val

    def set(self, key, val):
        self.data[key] = (time.time(), val)
        self.data.move_to_end(key)
        while len(self.data) > self.maxsize:
            self.data.popitem(last=False)

    def clear(self):
        self.data.clear()

    def __len__(self):
        return len(self.data)


CATEGORY_KEYWORDS = [
    ("失物招领", ["失物", "招领", "丢失", "捡到", "钥匙", "钱包"]),
    ("二手交易", ["二手", "出售", "转让", "闲置", "低价", "回收"]),
    ("讲座信息", ["讲座", "报告", "分享会", "宣讲"]),
    ("社团活动", ["社团", "招新", "活动", "比赛", "晚会"]),
    ("课程资料", ["课程", "资料", "答案", "复习", "作业", "考题"]),
]


def infer_category(text):
    for cat, kws in CATEGORY_KEYWORDS:
        if any(k in text for k in kws):
            return cat
    return "课程资料"


class ServingEngine:
    def __init__(self, data_dir="data", topk=30, cache_ttl=300.0, cache_size=512):
        self.data_dir = data_dir
        d = D.load_all(data_dir)
        self.users = d["users"]
        self.items = list(d["items"])
        self.n_u, self.n_i = len(self.users), len(self.items)
        self.R = D.build_matrix(d["inter"], self.n_u, self.n_i)
        self.W = np.zeros((self.n_u, self.n_u), dtype=np.float32)
        for a, b, w in D.social_edges(d["social"], self.n_u):
            self.W[a, b] = self.W[b, a] = w
        self.user_index = {u["user_id"]: i for i, u in enumerate(self.users)}
        self.model = RC.ItemKNN(topk=topk).fit(self.R)
        self.S_sim = self.model.S_.copy()
        self.S_base = self.model.score(self.R)          # 320x60, 预计算一次
        self.pop = self.R.sum(axis=0)
        # 预计算每个用户已剔除已交互物品的候选顺序(高分在前)
        order = np.argsort(-self.S_base, axis=1)
        self.static_order = [
            [int(j) for j in order[i] if self.R[i, j] == 0] for i in range(self.n_u)
        ]
        self.cat_to_idx = {}
        for j, it in enumerate(self.items):
            self.cat_to_idx.setdefault(it["category"], []).append(j)
        self.reason_cache = {}
        # 预热每个用户 Top-20 候选的可核验理由(启动时一次性完成, 请求期免算)
        for i in range(self.n_u):
            for j in self.static_order[i][:20]:
                self._explain(i, j, self.items)
        self.cache = TTLCache(ttl=cache_ttl, maxsize=cache_size)
        self.version = 1
        self.new_items = []                            # 审核通过的新内容
        self.warm_sec = None
        self.last_profile = {}

    # ---------- 动态物品(发布入池) ----------
    def _new_item_score(self, i, ni):
        cat_idx = self.cat_to_idx.get(ni["category"], [])
        if cat_idx:
            vals = self.S_base[i, cat_idx]
            if np.any(vals > 0):
                return float(vals.mean()) * 1.02   # 与用户历史兴趣的类别相近度
        # 冷启动/无同类交互: 用该类别热度做极小的回退分
        return float(self.pop[cat_idx].mean() * 1e-4) if cat_idx else 0.0

    def publish(self, text, owner_id="u0001"):
        """审核通过的内容进入推荐池(动态物品)。"""
        nid = f"i{self.n_i + len(self.new_items) + 1:04d}"
        title = (text[:14] + "…") if len(text) > 14 else text
        ni = {"item_id": nid, "title": title, "category": infer_category(text),
              "owner_id": owner_id, "created_ts": int(time.time()),
              "is_new": True, "text": text}
        self.new_items.append(ni)
        self.version += 1
        self.cache.clear()
        return ni

    # ---------- 推荐 ----------
    def _explain(self, i, j, items_view, is_new=False, ni=None):
        key = (i, j, is_new)
        hit = self.reason_cache.get(key)
        if hit is not None:
            return hit
        if is_new:
            interacted = np.where(self.R[i] > 0)[0]
            same = [k for k in interacted if items_view[k]["category"] == ni["category"]]
            refs = same[:2] if same else list(interacted[:2])
            if refs:
                r = "你曾互动过" + "、".join(f"《{items_view[k]['title']}》" for k in refs) + \
                    f"，社区新发布的「{ni['category']}」内容与你的兴趣相符"
                rtype = "new_item_category"
            else:
                r = f"新用户冷启动：社区新发布的「{ni['category']}」内容"
                rtype = "cold_start_new_item"
            expl = {"reason": r, "reason_type": rtype,
                    "evidence_items": [EX.item_id(items_view, k) for k in refs],
                    "breakdown": {"cf": 0.0, "popularity": None, "source": "published_pool"}}
        else:
            expl = EX.build_explanation(i, j, self.R, items_view, S_sim=self.S_sim,
                                        S_score=self.S_base, pop=self.pop)
        self.reason_cache[key] = expl
        return expl

    def recommend(self, user_id, k=10, use_cache=True):
        t0 = time.perf_counter()
        if user_id not in self.user_index:
            raise KeyError(user_id)
        i = self.user_index[user_id]
        k = max(1, min(50, int(k)))
        key = (user_id, k, self.version)
        if use_cache:
            hit = self.cache.get(key)
            if hit is not None:
                t1 = time.perf_counter()
                self.last_profile = {"cache_hit": True,
                                     "cache_ms": round((t1 - t0) * 1000, 4),
                                     "candidate_ms": 0.0, "assemble_ms": 0.0,
                                     "total_ms": round((t1 - t0) * 1000, 4)}
                return hit
        t1 = time.perf_counter()
        cand = [(float(self.S_base[i, j]), j, False, None)
                for j in self.static_order[i][:k + len(self.new_items)]]
        for ni in self.new_items:
            cand.append((self._new_item_score(i, ni), None, True, ni))
        cand.sort(key=lambda x: (-x[0], -1 if x[1] is None else x[1]))
        t2 = time.perf_counter()
        out = []
        for score, j, is_new, ni in cand[:k]:
            if is_new:
                expl = self._explain(i, None, self.items, True, ni)
                out.append({"item_id": ni["item_id"], "title": ni["title"],
                            "category": ni["category"], "score": round(score, 4),
                            "is_new": True, **expl})
            else:
                it = self.items[j]
                expl = self._explain(i, j, self.items)
                out.append({"item_id": it["item_id"], "title": it["title"],
                            "category": it["category"], "score": round(score, 4),
                            "is_new": False, **expl})
        if use_cache:
            self.cache.set(key, out)
        t3 = time.perf_counter()
        self.last_profile = {"cache_hit": False,
                             "cache_ms": round((t1 - t0) * 1000, 4),
                             "candidate_ms": round((t2 - t1) * 1000, 4),
                             "assemble_ms": round((t3 - t2) * 1000, 4),
                             "total_ms": round((t3 - t0) * 1000, 4)}
        return out

    def recommend_batch(self, user_ids, k=10):
        """批量推荐: 共享预计算矩阵, 逐用户切片并写入缓存。"""
        return {uid: self.recommend(uid, k) for uid in user_ids}

    # ---------- 基线(修复前)路径, 仅用于耗时/正确性对比 ----------
    def legacy_recommend(self, user_id, k=10, llm=None):
        i = self.user_index[user_id]
        t0 = time.perf_counter()
        S = self.model.score(self.R)               # 每次请求重算全量分
        t_score = time.perf_counter()
        # 基线反过滤缺陷: 只保留已交互物品(见 docs/bug_audit.md B06)
        cand = [int(j) for j in np.argsort(S[i])[::-1] if self.R[i, j] > 0][:k]
        out = []
        for j in cand:
            it = self.items[j]
            generic = f"与你关注方向相近的《{it['category']}》内容"
            if llm is not None:
                reason = llm.explain(user_id, it["title"], generic)
            else:
                reason = f"因为你关注{generic}，所以为你推荐。"
            out.append({"item_id": it["item_id"], "title": it["title"],
                        "category": it["category"], "score": round(float(S[i, j]), 4),
                        "reason": reason})
        t_end = time.perf_counter()
        return out, {"score_ms": round((t_score - t0) * 1000, 3),
                     "rank_explain_ms": round((t_end - t_score) * 1000, 3),
                     "total_ms": round((t_end - t0) * 1000, 3)}
