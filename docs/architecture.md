# 系统架构与接口约定

## 1. 模块划分

```
scripts/gen_data.py      合成 D1–D4 → data/*.csv（seed=20260101）
scripts/audit_data.py    数据审计 → reports/data/*
ml/data.py               数据加载 / 特征矩阵 / 留出切分 / 社交边
ml/supervised.py         逻辑回归 / KNN / 高斯NB / CART（仅 numpy）
ml/cluster.py            K-Means(k-means++) + 轮廓系数
ml/recommend.py          Popularity / ItemKNN / MF / SocialMF / 评估指标
ml/llm_client.py         大模型统一调用层（mock 离线 / 6 种 OpenAI 兼容后端）
ml/explain.py            可核验推荐理由与分数分解（D4 新增）
ml/serving.py            推荐服务引擎：预计算、缓存、批处理、发布入池（D5 新增）
app/main.py              FastAPI：登录 / 发布 / 推荐流 / 审核记录
app/static/index.html    单页四区块前端：身份、发布审核、推荐流、审核记录
scripts/exp_*.py         超参 / 推荐 / 审核 / 性能 / 选做实验脚本
reports/                 全部实验输出（JSON+CSV+PNG+MD），可由脚本复现
tests/                   单元测试（unittest/pytest）
```

模块依赖方向：`scripts / app → ml → data`（`ml` 内部只依赖 numpy 与标准库，便于离线运行）。

## 2. 数据流

```
gen_data.py ──► data/*.csv ──► ml/data.py ──► (X,y) 分类 / R 矩阵推荐 / 文本审核
                                                   │
                      app/main.py ◄── serving.py ◄─┤
                      (FastAPI)      (缓存/批处理)  │
                                                   ▼
                         llm_client.py（审核结构化 JSON + 证据 span + 重试/降级/解释）
```

## 3. 接口约定（FastAPI，默认 127.0.0.1:8000）

| 方法 | 路径 | 入参 | 返回 | 说明 |
|---|---|---|---|---|
| GET | `/` | — | HTML | 前端四区块页面 |
| GET | `/api/stats` | — | `{users, items, interactions, llm_backend, llm_model, warm_sec, cache_size}` | 状态与模型信息 |
| POST | `/api/login` | `{"user_id":"u0001"}` | `{"user_id","name"}`；不存在 404 | 身份进入 |
| POST | `/api/publish` | `{"text":"..."}` | `{"audit": {...}, "published": bool, "item_id": str?}` | 先审核，normal 才进入推荐池（D5 修复） |
| GET | `/api/recommend` | `user_id`, `k`（默认 10，范围 1–50） | `[{item_id,title,category,score,reason,reason_type,breakdown,evidence_items,is_new}]` | Top-K 推荐 + 可核验理由；不再返回已读内容；响应头 `X-Rec-Latency-Ms` |
| POST | `/api/recommend/batch` | `{"user_ids":[...],"k":10}`（最多 200 人） | `{results:{uid:[...]}, count, latency_ms}` | 批量推荐（批处理接口） |
| GET | `/api/audit` | `limit`（默认 20） | 最近审核记录数组 | 含 label/confidence/evidence/evidence_spans/backend/degraded/retries/latency_ms |
| GET | `/api/audit/{audit_id}` | — | 单条审核记录，不存在 404 | 证据回溯查看（D4 新增） |

错误约定：参数缺失/非法 400/422；用户不存在 404；`k` 超界截断到 [1, 50]；审核模块内部失败自动降级并在返回中标记 `degraded=true`。

## 4. 数据表（文件）

见 `docs/data_card.md`：users / items / interactions / social / texts / context 六张 CSV。

## 5. 配置项（环境变量）

- `LLM_BACKEND`：mock | local | ollama | dashscope | deepseek | zhipu（默认 mock，完全离线）
- `LLM_BASE_URL`、`LLM_MODEL`、`LLM_API_KEY`：OpenAI 兼容端点配置
- `REC_CACHE_TTL`：推荐缓存有效期秒数（默认 300）
- `REC_CACHE_SIZE`：缓存最大条目数（默认 512）

## 6. 团队分工（初版，最终以报告为准）

| 成员 | 负责模块 | 贡献占比 |
|---|---|---|
| 余晋安（NaClyja） | 数据审计、超参实验、SocialMF 推荐、服务性能与压测、仓库与复现 | 50% |
| 石仕华 | 大模型审核改造、可解释性与前端、选做实验、报告与答辩材料 | 50% |
