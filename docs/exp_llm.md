# 大模型审核模块改造与可解释性

> 运行：`python scripts/eval_audit.py`；输出：`reports/llm/eval_summary.json|md`、`fixed_200.json`、`legacy_200.json`、`fixed_900.json`、`retry_demo.json`、`degrade_demo.json`
> 相关代码：`ml/llm_client.py`（审核/重试/降级/证据）、`ml/explain.py`（推荐理由）、`ml/serving.py`、`app/main.py`、`app/static/index.html`

## 1. 模块改造（对应任务书 3.1-3、3.1-5）

| 改造点 | 基线实现 | 修复后 |
|---|---|---|
| mock 后端 | `PROFILES` 无 mock 键，回落 local，mock 显示模型为 Qwen2.5-7B-Instruct | 新增 `mock: ("mock://offline", "rule-mock-v1")`，与离线替身语义一致 |
| 输出结构 | `moderate()` 只保证 label/confidence/evidence 三个字段，无结构化证据定位 | 返回严格 JSON 语义对象：`label, confidence, rationale, evidence, evidence_spans[{quote,start,end}], evidence_valid, backend, model, degraded, retries, attempts, latency_ms` |
| 证据抽取 | `extract_evidence()` 固定 `return text[:12]`（normal 返回空） | 按类别命中词正则定位，向两侧扩展 4 字形成可读片段；`text[start:end] == quote` 逐条校验；最多 2 段、去重叠；normal 返回空列表 |
| 解析失败 | 解析异常直接回落 `normal/0.0`，无重试、无日志 | 最多重试 2 次（纠错提示附带错误原因），仍失败则走规则降级并 `degraded=true`、写日志、计入 `stats` |
| 网络/后端异常 | 静默降级到 mock，无记录 | 请求内重试（指数退避 0.2s/0.4s），失败后降级为规则并留痕；`stats={calls,parse_fail,retries,degraded,network_fail}` |
| 规则替身 | 词表过窄/过宽（`配` 命中隐私文本的"钥匙我配了一把"，缺"答案/私聊"等广告词） | 与数据说明书一致的类别词表（ad/abuse/privacy），作为离线降级兜底；不冒充真实大模型，报告中如实说明 |

**证据抽取算法**（`extract_evidence_spans`）：
1. `label == "normal"` → 返回 `[]`；
2. 取该类别正则 `CUE_PATTERNS[label]` 在原文中 `finditer` 的所有命中；
3. 每个命中扩展为 `[start-4, end+4]` 的连续子串，跳过与上一片段重叠的区间，最多 2 段；
4. `quote = text[start:end]`，因此 `quote in text` 恒成立（由 `validate_evidence` 复核）；
5. 返回的 `evidence` 字段为首段 `quote`（兼容旧接口/基线 `evidence in text` 校验），完整列表在 `evidence_spans`。

## 2. 评测结果（`scripts/eval_audit.py`）

### 2.1 同一 200 条文本（`texts[:200]`）：基线 vs 修复后

| 指标 | 基线（缺陷保留） | 修复后 |
|---|---|---|
| Accuracy | 0.8250 | **0.9200** |
| Macro-F1 | 0.8091 | **0.9147** |
| 证据可在原文回溯（条） | 96/200 | **200/200（1.000）** |
| 证据片段总数 / 有效数 | — | 171 / 171 |
| 非 normal 预测带证据比例 | 未统计 | **114/114（1.000）** |
| 降级次数 / 重试总次数 | 无记录（静默） | 0 / 0（mock 正常路径） |
| 平均耗时 | — | 0.0105 ms/条 |

- 基线 96/200 的来源：`text[:12]` 恒为原文子串，但 normal 返回空串被 `if r["evidence"]` 过滤，只剩非 normal 的 104 条中的 96 条被计入；其证据 12 字多为话题词，常不含触发词（如"低价出售图书馆三楼自习答案，需要的私聊"的触发词在 10 字之后）。
- 修复后 100% 证据片段通过 `text[start:end]==quote` 校验，非 normal 预测 100% 给出至少 1 段原文证据；Accuracy/Macro-F1 提升来自离线规则词表修正（与 `docs/data_card.md` 的弱标签口径一致），真实大模型后端下同样走结构化校验，不受 mock 规则影响。

### 2.2 全量 900 条（修复后）

Accuracy **0.9156**、Macro-F1 **0.9085**、证据有效 900/900、证据片段 759/759 有效。（上限约 0.9156 与 `data_card` 的 8.44% groupB 标注噪声一致。）

### 2.3 解析失败重试与离线降级演示

- **重试**（`retry_demo.json`）：模拟前两次输出非 JSON 文本、第三次输出合法 JSON → `calls=3, retries=2, label=ad, evidence="低价出售答案，加", degraded=false, parse_fail=2`；
- **离线降级**（`degrade_demo.json`）：`LLM_BACKEND=local` 指向不可达端口 `127.0.0.1:1`，请求重试 1 次后失败 → `degraded=true, label=ad, evidence="专业代写，包过，", retries=1, network_fail=2, degraded=1`，耗时 2.45s，服务不中断且结果仍带可回溯证据。

## 3. 可解释性（对应任务书 3.1-5）

1. **推荐理由可核验**：`ml/explain.py::build_explanation` 只引用用户训练集真实交互过的物品（`R[user_idx, k] > 0`）：
   - 有同类交互：`你曾互动过《内容x》（课程资料），本内容同属「课程资料」类别`，`reason_type=history_same_category`，`evidence_items=[i000x,...]`；
   - 有交互但不同类：`你曾互动过《内容x》，本内容与你的历史兴趣相近`，`reason_type=history_similar`；
   - 无交互：`新用户冷启动：暂无互动记录，先推荐「类别」类热门内容`，`reason_type=cold_start_popular`，`evidence_items=[]`。
   - `verify_reason()` 可在测试中验证 `evidence_items` 全部属于该用户交互集合（见 `tests/test_serving_api.py`）。
2. **分数分解**：每张推荐卡片返回 `breakdown={cf: 协同分值, popularity: 训练集热度, top_contrib:[{item_id,sim}...]}`，说明"为什么是它"。
3. **审核证据片段**：返回 `evidence_spans` 与 `evidence`；前端用 `<mark>` 高亮原文证据，并展示 `rationale`、后端/模型、重试/降级标记与耗时；`/api/audit/{id}` 可查看单条完整记录。
4. **推荐流程不再逐条调用 LLM 生成套话理由**：改为确定性、可核验的规则理由并缓存；`LLMClient.explain()` 仅保留作单条解释/演示用途（网络失败自动降级）。

## 4. 局限

- mock 后端是规则替身，0.92 的 Accuracy 不代表真实大模型效果；接入 Qwen/DeepSeek/GLM 后端时流程一致（请求→JSON 解析→校验→证据定位→重试/降级），但需要 API Key 才能实测；
- 证据定位只覆盖定义好的风险词表，若真实模型给出词表外的合理证据，当前实现会退回词表抽取（可能无证据）；后续可扩展为"优先采用模型给出的 quote 并校验其在原文中，再退回词表定位"；
- 解析失败重试采用固定 2 次，未按错误类型细分（JSON 语法错 vs schema 字段错），可作为改进点。
