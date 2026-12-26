# -*- coding: utf-8 -*-
"""推荐接口性能基准：优化前(legacy，每次请求重算+逐条 LLM 解释) vs 优化后(预计算+TTL缓存+批量)。

用法: python scripts/benchmark_api.py
输出: reports/perf/benchmark_raw.csv, benchmark_summary.json, benchmark_summary.md, p95_breakdown.csv, fig_perf.png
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
sys.path.insert(0, os.path.join(ROOT, "app"))
import llm_client  # noqa: E402
from serving import ServingEngine  # noqa: E402

OUT = os.path.join(ROOT, "reports", "perf")
K = 10
N_USERS = 150
SEED = 42


def pct(a, q):
    return float(np.percentile(np.asarray(a, dtype=float), q))


def summarize(vals):
    return {"n": len(vals), "mean_ms": round(float(np.mean(vals)), 4),
            "p50_ms": round(pct(vals, 50), 4), "p95_ms": round(pct(vals, 95), 4),
            "p99_ms": round(pct(vals, 99), 4), "max_ms": round(float(np.max(vals)), 4)}


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    eng0 = ServingEngine(os.path.join(ROOT, "data"))
    seen = (eng0.R > 0).sum(axis=1)
    eligible = np.where(60 - seen >= K + 10)[0]
    chosen = rng.choice(eligible, size=min(N_USERS, len(eligible)), replace=False)
    uids = [f"u{i + 1:04d}" for i in chosen]
    llm = llm_client.LLMClient()

    raw_rows = []

    # ---------- 1) 基线(legacy)路径：每次请求重算 score(R) + 逐条 LLM.explain ----------
    legacy_vals, legacy_break = [], []
    for uid in uids:
        out, prof = eng0.legacy_recommend(uid, K, llm=llm)
        t = time.perf_counter()
        import json as _json
        _json.dumps(out, ensure_ascii=False)
        ser = (time.perf_counter() - t) * 1000
        legacy_vals.append(prof["total_ms"] + ser)
        legacy_break.append({"score_ms": prof["score_ms"], "rank_explain_ms": prof["rank_explain_ms"],
                             "serialize_ms": round(ser, 4), "total_ms": round(prof["total_ms"] + ser, 4)})
        raw_rows.append({"mode": "legacy_miss", "user_id": uid, **legacy_break[-1]})
    # 基线无缓存: 再请求一次，耗时基本不变
    legacy_repeat = []
    for uid in uids:
        out, prof = eng0.legacy_recommend(uid, K, llm=llm)
        legacy_repeat.append(prof["total_ms"])
    raw_rows.append({"mode": "legacy_repeat", "user_id": "", "score_ms": "",
                     "rank_explain_ms": "", "serialize_ms": "", "total_ms": round(float(np.mean(legacy_repeat)), 4)})

    # ---------- 2) 优化路径：首次(缓存未命中) ----------
    t_init = time.perf_counter()
    eng1 = ServingEngine(os.path.join(ROOT, "data"))
    startup_ms = round((time.perf_counter() - t_init) * 1000, 3)
    opt_miss, opt_miss_prof = [], []
    for _round in range(2):
      if _round:
        eng1.cache.clear()
      for uid in uids:
        t = time.perf_counter()
        out = eng1.recommend(uid, K)
        ser_t0 = time.perf_counter()
        json.dumps(out, ensure_ascii=False)
        total = (time.perf_counter() - t) * 1000
        ser = (time.perf_counter() - ser_t0) * 1000
        prof = dict(eng1.last_profile)
        opt_miss.append(total)
        prof["serialize_ms"] = round(ser, 4)
        prof["total_ms"] = round(total, 4)
        opt_miss_prof.append(prof)
        raw_rows.append({"mode": "optimized_miss", "user_id": uid,
                         "score_ms": 0.0, "rank_explain_ms": prof["candidate_ms"],
                         "serialize_ms": prof["serialize_ms"], "total_ms": prof["total_ms"],
                         "cache_ms": prof["cache_ms"], "assemble_ms": prof["assemble_ms"]})
    # ---------- 3) 优化路径：缓存命中 ----------
    opt_hit, opt_hit_prof = [], []
    for _round in range(3):
      for uid in uids:
        t = time.perf_counter()
        out = eng1.recommend(uid, K)
        json.dumps(out, ensure_ascii=False)
        total = (time.perf_counter() - t) * 1000
        prof = dict(eng1.last_profile)
        opt_hit.append(total)
        prof["serialize_ms"] = round(total - prof.get("total_ms", 0), 4)
        opt_hit_prof.append(prof)
        raw_rows.append({"mode": "optimized_hit", "user_id": uid,
                         "score_ms": 0.0, "rank_explain_ms": 0.0,
                         "serialize_ms": prof["serialize_ms"], "total_ms": round(total, 4),
                         "cache_ms": prof["cache_ms"], "assemble_ms": 0.0})
    # ---------- 4) 批量推荐：N 用户一次批处理 ----------
    eng2 = ServingEngine(os.path.join(ROOT, "data"))
    t0 = time.perf_counter()
    batch_res = eng2.recommend_batch(uids, K)
    batch_total = (time.perf_counter() - t0) * 1000
    batch_per_user = batch_total / len(uids)
    # 二次批处理(全部缓存命中)
    t0 = time.perf_counter()
    eng2.recommend_batch(uids, K)
    batch_hit_total = (time.perf_counter() - t0) * 1000
    batch_hit_per_user = batch_hit_total / len(uids)
    raw_rows.append({"mode": "batch_miss_per_user", "user_id": "", "score_ms": "",
                     "rank_explain_ms": "", "serialize_ms": "",
                     "total_ms": round(batch_per_user, 4)})
    raw_rows.append({"mode": "batch_hit_per_user", "user_id": "", "score_ms": "",
                     "rank_explain_ms": "", "serialize_ms": "",
                     "total_ms": round(batch_hit_per_user, 4)})

    # ---------- 5) HTTP 层(TestClient): 单条接口 & 批量接口 ----------
    from fastapi.testclient import TestClient
    import main as M  # noqa: E402
    M.ENGINE["engine"] = None
    http_rows = []
    with TestClient(M.app) as client:
        # 确认引擎已初始化
        http_miss, http_hit = [], []
        http_uids = uids[:60]
        for uid in http_uids:
            t = time.perf_counter()
            r = client.get("/api/recommend", params={"user_id": uid, "k": K})
            dt = (time.perf_counter() - t) * 1000
            assert r.status_code == 200 and len(r.json()) == K
            http_miss.append(dt)
        for uid in http_uids:
            t = time.perf_counter()
            r = client.get("/api/recommend", params={"user_id": uid, "k": K})
            dt = (time.perf_counter() - t) * 1000
            assert r.status_code == 200
            http_hit.append(dt)
        t = time.perf_counter()
        r = client.post("/api/recommend/batch", json={"user_ids": http_uids, "k": K})
        batch_http = (time.perf_counter() - t) * 1000
        assert r.status_code == 200 and r.json()["count"] == len(http_uids)
    http_summary = {"http_single_miss": summarize(http_miss),
                    "http_single_hit": summarize(http_hit),
                    "http_batch_60_users_total_ms": round(batch_http, 3),
                    "http_batch_per_user_ms": round(batch_http / len(uids), 4)}

    summary = {
        "params": {"k": K, "n_users": len(uids), "seed": SEED,
                   "user_pool": int(len(eligible)), "startup_precompute_ms": startup_ms},
        "legacy_miss": summarize(legacy_vals),
        "legacy_repeat": summarize(legacy_repeat),
        "optimized_miss": summarize(opt_miss),
        "optimized_hit": summarize(opt_hit),
        "batch_miss_per_user_ms": round(batch_per_user, 4),
        "batch_hit_per_user_ms": round(batch_hit_per_user, 4),
        "optimized_breakdown_miss_p95": {
            "cache_ms": round(pct([p["cache_ms"] for p in opt_miss_prof], 95), 4),
            "candidate_ms": round(pct([p["candidate_ms"] for p in opt_miss_prof], 95), 4),
            "assemble_ms": round(pct([p["assemble_ms"] for p in opt_miss_prof], 95), 4),
            "serialize_ms": round(pct([p["serialize_ms"] for p in opt_miss_prof], 95), 4),
            "total_ms": round(pct([p["total_ms"] for p in opt_miss_prof], 95), 4)},
        "legacy_breakdown_p95": {
            "score_ms": round(pct([b["score_ms"] for b in legacy_break], 95), 4),
            "rank_explain_ms": round(pct([b["rank_explain_ms"] for b in legacy_break], 95), 4),
            "serialize_ms": round(pct([b["serialize_ms"] for b in legacy_break], 95), 4),
            "total_ms": round(pct([b["total_ms"] for b in legacy_break], 95), 4)},
        "http": http_summary,
    }
    with open(os.path.join(OUT, "benchmark_raw.csv"), "w", newline="", encoding="utf-8") as f:
        keys = ["mode", "user_id", "score_ms", "rank_explain_ms", "serialize_ms", "total_ms",
                "cache_ms", "assemble_ms"]
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(raw_rows)
    with open(os.path.join(OUT, "benchmark_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # p95 分解表
    lb, ob = summary["legacy_breakdown_p95"], summary["optimized_breakdown_miss_p95"]
    lines = ["# 推荐接口 P95 耗时分解（秒/毫秒）", "",
             "| 阶段 | 优化前 legacy P95 (ms) | 优化后 optimized(miss) P95 (ms) | 优化后占比 |",
             "|---|---|---|---|",
             f"| 打分/取候选 | score {lb['score_ms']} + rank/explain {lb['rank_explain_ms']} = "
             f"{round(lb['score_ms'] + lb['rank_explain_ms'], 4)} | "
             f"cache {ob['cache_ms']} + candidate {ob['candidate_ms']} = "
             f"{round(ob['cache_ms'] + ob['candidate_ms'], 4)} | "
             f"{round(100 * (ob['cache_ms'] + ob['candidate_ms']) / max(ob['total_ms'], 1e-9), 2)}% |",
             f"| 组装理由/分解 | 含在 rank_explain 内 | assemble {ob['assemble_ms']} | "
             f"{round(100 * ob['assemble_ms'] / max(ob['total_ms'], 1e-9), 2)}% |",
             f"| JSON 序列化 | serialize {lb['serialize_ms']} | serialize {ob['serialize_ms']} | "
             f"{round(100 * ob['serialize_ms'] / max(ob['total_ms'], 1e-9), 2)}% |",
             f"| **合计** | **{lb['total_ms']}** | **{ob['total_ms']}** | 100% |", "",
             f"- 优化前(legacy): P50 {summary['legacy_miss']['p50_ms']}ms, P95 {summary['legacy_miss']['p95_ms']}ms；"
             f"重复请求无缓存，P95 {summary['legacy_repeat']['p95_ms']}ms；返回的是已读物品(缺陷 B06)。",
             f"- 优化后首次(miss): P50 {summary['optimized_miss']['p50_ms']}ms, P95 {summary['optimized_miss']['p95_ms']}ms；"
             f"缓存命中(hit): P50 {summary['optimized_hit']['p50_ms']}ms, P95 {summary['optimized_hit']['p95_ms']}ms。",
             f"- 批处理 {len(uids)} 用户：miss 均摊 {summary['batch_miss_per_user_ms']}ms/人，"
             f"hit 均摊 {summary['batch_hit_per_user_ms']}ms/人。",
             f"- HTTP 层(TestClient)：单条 miss P95 {http_summary['http_single_miss']['p95_ms']}ms，"
             f"hit P95 {http_summary['http_single_hit']['p95_ms']}ms，批量 {len(http_uids)} 用户 {http_summary['http_batch_60_users_total_ms']}ms。"]
    with open(os.path.join(OUT, "benchmark_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # 图: P95 对比
    import plot_style
    plt = plot_style.setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=130)
    modes = ["legacy_miss", "optimized_miss", "optimized_hit"]
    labels = ["legacy(每次重算)", "optimized\n(cache miss)", "optimized\n(cache hit)"]
    vals = [summary[m]["p95_ms"] for m in modes]
    axes[0].bar(labels, vals, color=["#c44e52", "#4c72b0", "#55a868"])
    for x, v in enumerate(vals):
        axes[0].text(x, v * 1.02 + 0.001, f"{v:.3f}ms", ha="center", va="bottom", fontsize=9)
    axes[0].set_ylabel("P95 latency (ms)"); axes[0].set_title("P95 latency: legacy vs optimized (k=10, 60 users)")
    axes[0].grid(axis="y", alpha=0.3)
    # breakdown stacked for optimized miss p95
    parts = [("cache_ms", "cache"), ("candidate_ms", "candidate"), ("assemble_ms", "assemble"),
             ("serialize_ms", "serialize")]
    bottom = 0
    for key, lab in parts:
        v = ob[key]
        axes[1].bar(["optimized_miss"], [v], bottom=bottom, label=lab)
        bottom += v
    axes[1].bar(["legacy"], [lb["total_ms"]], color="#c44e52")
    axes[1].set_ylabel("P95 latency (ms)"); axes[1].set_title("P95 breakdown (ms)")
    axes[1].legend(fontsize=8); axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_perf.png"))
    plt.close(fig)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
