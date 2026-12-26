# 推荐接口 P95 耗时分解（秒/毫秒）

| 阶段 | 优化前 legacy P95 (ms) | 优化后 optimized(miss) P95 (ms) | 优化后占比 |
|---|---|---|---|
| 打分/取候选 | score 0.3657 + rank/explain 0.0495 = 0.4152 | cache 0.0011 + candidate 0.004 = 0.0051 | 9.5% |
| 组装理由/分解 | 含在 rank_explain 内 | assemble 0.0142 | 26.44% |
| JSON 序列化 | serialize 0.0184 | serialize 0.0343 | 63.87% |
| **合计** | **0.4135** | **0.0537** | 100% |

- 优化前(legacy): P50 0.2578ms, P95 0.4135ms；重复请求无缓存，P95 0.3078ms；返回的是已读物品(缺陷 B06)。
- 优化后首次(miss): P50 0.044ms, P95 0.0537ms；缓存命中(hit): P50 0.0288ms, P95 0.0426ms。
- 批处理 150 用户：miss 均摊 0.0141ms/人，hit 均摊 0.0013ms/人。
- HTTP 层(TestClient)：单条 miss P95 2.3234ms，hit P95 2.28ms，批量 60 用户 17.037ms。
