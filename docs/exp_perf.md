# 工程性能优化：缓存 + 批处理与 P95 耗时分解

> 运行：`python scripts/benchmark_api.py`
> 输出：`reports/perf/benchmark_raw.csv`、`benchmark_summary.json|md`、`fig_perf.png`
> 代码：`ml/serving.py`（`ServingEngine`：预计算、TTL/LRU 缓存、`recommend_batch`、发布入池）、`app/main.py`（`/api/recommend`、`/api/recommend/batch`）

## 1. 优化点（对应任务书 3.1-4）

| 优化 | 基线 | 优化后 |
|---|---|---|
| 打分矩阵 | 每次请求 `model.score(R)` 重算 `R @ S`，并对 S 逐列做 top-k 掩码 | 启动时预计算 `S_base = R @ S_sim` 一次（启动预计算 88.5 ms），请求期只读 |
| 候选取出 | 每次对整行 argsort 再过滤（且过滤条件写反，见 B06） | 启动时预计算每个用户的未读候选顺序 `static_order`，请求期切片 |
| 推荐理由 | 每条调用一次 `LLMClient.explain`（真实后端下每条一次 LLM 调用） | `ml/explain.py` 确定性规则理由 + 启动时预热 Top-20 理由缓存 |
| 结果缓存 | `ENGINE["cache"]` 仅按 `user:k` 存、无上限无过期、发布不失效 | `TTLCache`（TTL 默认 300s、LRU 上限 512，环境变量 `REC_CACHE_TTL/REC_CACHE_SIZE` 可调）；键含 `version`，发布新内容即版本 +1 并使旧缓存自然失效 |
| 批处理 | 无 | `ServingEngine.recommend_batch(user_ids,k)` + `POST /api/recommend/batch`（≤200 用户/次），共享预计算与缓存 |
| 发布入池 | 审核通过后仅记录日志，不入池（B09） | `ServingEngine.publish()` 加入 `new_items` 动态池，按类别兴趣分合并排序，前端标“新发布” |

## 2. 基准方法

- 用户：从 320 用户中筛选有至少 20 个未读物品的 297 人里，按 seed=42 随机抽 150 人；`k=10`。
- 对比模式：
  - `legacy_miss`：基线路径（每次请求 `score(R)` + 逐条 `llm.explain` + JSON 序列化，60 个请求）；
  - `optimized_miss`：优化路径首次请求（清空结果缓存，2 轮 × 150 人 = 300 样本）；
  - `optimized_hit`：同一批用户缓存命中（3 轮 × 150 人 = 450 样本）；
  - `batch`：150 用户一次批处理，折算每人耗时；
  - HTTP 层：FastAPI TestClient 实测 `/api/recommend`（60 用户 miss/hit）与 `/api/recommend/batch`（60 用户）。
- 计时使用 `time.perf_counter()`；P95 为样本 95 分位（`numpy.percentile`）。
- 说明：本机数据规模很小（320×60 矩阵），绝对耗时为亚毫秒级；基线逐条 `llm.explain` 在 mock 后端下也是微秒级，因此这里反映的是**算法/系统开销**，真实 LLM 后端下"逐条调用"的节省会远大于此。

## 3. 结果

### 3.1 端到端 P95（Python 流水线，含 JSON 序列化）

| 模式 | 样本数 | P50 (ms) | P95 (ms) | P99 (ms) |
|---|---|---|---|---|
| legacy（每次重算 + 逐条解释） | 150 | 0.2578 | **0.4135** | 0.5843 |
| legacy 重复请求（无缓存） | 150 | 0.2420 | 0.3078 | 0.3676 |
| optimized（首次 / cache miss） | 300 | 0.0440 | **0.0537** | 0.0867 |
| optimized（缓存命中 / cache hit） | 450 | 0.0288 | **0.0426** | 0.0648 |

- P95：legacy 0.4135 ms → optimized miss **0.0537 ms**（约 **7.7 倍** 提速）→ hit **0.0426 ms**（约 **9.7 倍**）。
- 批处理（150 用户）：miss 均摊 **0.0141 ms/人**（相比单条 miss 0.0537 ms 再降约 74%，主要省去重复的请求/对象构造与解释查找）；hit 均摊 0.0013 ms/人。
- HTTP 层（含 FastAPI 路由/校验/序列化/测试客户端开销）：单条 miss P95 2.32 ms，hit P95 2.28 ms，批量 60 用户总耗时 17.04 ms（0.114 ms/人）；此时框架固定开销占主导，P95 差异被压缩属正常现象。
- 启动代价：预计算（相似度、全量分数、候选顺序、Top-20 理由）约 88.5 ms（`benchmark_summary.json: startup_precompute_ms`），远小于一次课堂演示会话，可接受。

### 3.2 P95 耗时分解（优化前 vs 优化后 miss）

| 阶段 | 优化前 legacy P95 (ms) | 优化后 optimized(miss) P95 (ms) | 优化后占比 |
|---|---|---|---|
| 打分/取候选 | score 0.3657 + rank/explain 0.0495 = 0.4152 | cache 0.0011 + candidate 0.0040 = 0.0051 | 9.5% |
| 组装理由/分数分解 | 含在 rank/explain 内 | assemble 0.0142 | 26.4% |
| JSON 序列化 | serialize 0.0184 | serialize 0.0343 | 63.9% |
| **合计** | **0.4135** | **0.0537** | 100% |

解读：
1. 优化前主要成本是**每次请求重算物品打分 `R @ S_sim` 与逐列 top-k 掩码**（score 0.366 ms，占总 88%）；
2. 优化后打分与取候选降到 0.005 ms（占比 9.5%），瓶颈变成 **JSON 序列化（63.9%）**（返回 10 条带理由/分解的字典，无法省）与**理由组装（26.4%）**；
3. 缓存命中时省去候选与组装，只剩序列化与框架开销。

## 4. 正确性与回归

- 优化后返回的推荐物品均满足 `R[user, item] == 0`（未读），修复了基线返回已读物品的缺陷；
- `tests/test_serving_api.py` 覆盖：剔除已读、可核验理由（`verify_reason`）、缓存命中（缓存大小不增）、发布入池（新物品出现在推荐中）、版本失效、批量推荐、接口 400/404/422 异常；
- `python -m pytest -q`：27 passed。

## 5. 局限

- 单机内存缓存，多进程/多实例部署需换 Redis 等共享缓存；
- 发布入池后没有增量更新 ItemKNN 相似度矩阵，新物品只按类别兴趣分参与排序（对本演示规模够用，生产需离线重算或增量更新）；
- 压测为进程内 TestClient，不含真实网络与并发锁竞争；如需更严格可用 locust/uvicorn+wrk 压测，作为后续改进。
