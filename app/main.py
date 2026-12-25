# -*- coding: utf-8 -*-
"""校园社群大模型推荐与审核平台后端。

启动: python app/main.py  ->  http://127.0.0.1:8000
页面: 登录 / 发布 / 推荐流 / 审核记录（四区块闭环）
接口契约见 docs/architecture.md
"""
import os
import sys
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "ml"))
sys.path.insert(0, os.path.dirname(__file__))

import data as D  # noqa: E402
import llm_client  # noqa: E402
from serving import ServingEngine  # noqa: E402

BASE = os.path.join(os.path.dirname(__file__), "..")
DATA_DIR = os.path.join(BASE, "data")

app = FastAPI(title="Campus Rec & Moderation", version="2.0")
app.mount("/static", StaticFiles(directory=os.path.join(BASE, "app", "static")), name="static")

ENGINE: Dict[str, Any] = {"engine": None, "llm": None, "audit": [], "seq": 0,
                          "legacy": False}


def _get_engine() -> ServingEngine:
    if ENGINE["engine"] is None:
        t0 = time.time()
        cache_ttl = float(os.getenv("REC_CACHE_TTL", "300"))
        cache_size = int(os.getenv("REC_CACHE_SIZE", "512"))
        eng = ServingEngine(DATA_DIR, cache_ttl=cache_ttl, cache_size=cache_size)
        eng.warm_sec = round(time.time() - t0, 3)
        ENGINE["engine"] = eng
        ENGINE["llm"] = llm_client.LLMClient()
    return ENGINE["engine"]


@app.on_event("startup")
def _warm():
    _get_engine()


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE, "app", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@app.post("/api/login")
def login(body: dict):
    uid = str(body.get("user_id", "")).strip()
    eng = _get_engine()
    if uid not in eng.user_index:
        raise HTTPException(404, "user not found")
    u = eng.users[eng.user_index[uid]]
    return {"user_id": uid, "name": f"用户{uid[1:]}", "dept": u["dept"],
            "device": u["device"], "group_id": u["group_id"]}


@app.post("/api/publish")
def publish(body: dict):
    """发布内容: 先过审核, normal 才进入推荐池(修复 B09)。"""
    text = (body.get("text") or "").strip()
    uid = str(body.get("user_id") or "u0001")
    if len(text) < 4:
        raise HTTPException(400, "text too short (min 4 chars)")
    if len(text) > 500:
        raise HTTPException(400, "text too long (max 500 chars)")
    eng = _get_engine()
    if uid not in eng.user_index:
        raise HTTPException(404, "user not found")
    t0 = time.perf_counter()
    res = ENGINE["llm"].moderate(text)
    published = res["label"] == "normal"
    item = eng.publish(text, owner_id=uid) if published else None
    ENGINE["seq"] += 1
    rec = {"audit_id": f"a{ENGINE['seq']:05d}", "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
           "user_id": uid, "text": text, **res,
           "published": published, "item_id": item["item_id"] if item else None,
           "publish_latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
    ENGINE["audit"].append(rec)
    return {"audit": res, "published": published,
            "item_id": item["item_id"] if item else None,
            "audit_id": rec["audit_id"]}


@app.get("/api/recommend")
def recommend(user_id: str, k: int = Query(10, ge=1, le=50)):
    """给指定用户返回 Top-K 推荐(剔除已读) + 可核验理由 + 分数分解。"""
    eng = _get_engine()
    if user_id not in eng.user_index:
        raise HTTPException(404, "user not found")
    t0 = time.perf_counter()
    try:
        items = eng.recommend(user_id, k)
    except KeyError as e:
        raise HTTPException(404, "user not found") from e
    ms = round((time.perf_counter() - t0) * 1000, 3)
    # 返回仍是列表(兼容前端), 通过响应头附带耗时便于压测
    from fastapi.responses import JSONResponse
    return JSONResponse(items, headers={"X-Rec-Latency-Ms": str(ms)})


@app.post("/api/recommend/batch")
def recommend_batch(body: dict):
    """批量推荐: 一次请求返回多个用户的 Top-K(批处理接口)。"""
    eng = _get_engine()
    user_ids: List[str] = body.get("user_ids") or []
    k = int(body.get("k", 10))
    if not user_ids:
        raise HTTPException(400, "user_ids required")
    if len(user_ids) > 200:
        raise HTTPException(400, "too many users (max 200)")
    bad = [u for u in user_ids if u not in eng.user_index]
    if bad:
        raise HTTPException(404, f"users not found: {bad[:3]}")
    t0 = time.perf_counter()
    res = eng.recommend_batch(user_ids, k)
    return {"results": res, "count": len(res),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 3)}


@app.get("/api/audit")
def audit(limit: int = Query(20, ge=1, le=200)):
    return ENGINE["audit"][-limit:]


@app.get("/api/audit/{audit_id}")
def audit_detail(audit_id: str):
    for r in ENGINE["audit"]:
        if r["audit_id"] == audit_id:
            return r
    raise HTTPException(404, "audit record not found")


@app.get("/api/stats")
def stats():
    eng = _get_engine()
    return {"users": eng.n_u, "items": eng.n_i + len(eng.new_items),
            "static_items": eng.n_i, "published_items": len(eng.new_items),
            "interactions": int(eng.R.sum()), "llm_backend": ENGINE["llm"].backend,
            "llm_model": ENGINE["llm"].model, "warm_sec": eng.warm_sec,
            "cache_size": len(eng.cache), "cache_ttl": eng.cache.ttl,
            "version": eng.version, "audit_count": len(ENGINE["audit"]),
            "llm_stats": ENGINE["llm"].stats}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
