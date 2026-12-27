# 大模型审核模块评测（由 scripts/eval_audit.py 输出）

## 1. 同一 200 条测试样本：基线(缺陷保留) vs 修复后

| 指标 | 基线(legacy) | 修复后(fixed) |
|---|---|---|
| Accuracy | 0.825 | 0.92 |
| Macro-F1 | 0.8091 | 0.9147 |
| 证据可在原文回溯(条) | 96/200 | 200/200（1.0） |
| 证据片段数/有效数 | — | 171/171 |
| 非 normal 预测中带证据的比例 | — | 114/114（1.0） |
| 降级次数 / 重试总次数 | 无（静默） | 0 / 0 |
| 平均耗时(ms/条) | — | 0.0105 |

说明：基线 `extract_evidence=text[:12]` 恒为原文子串，但大多不含触发词；其 96/200 仅因 normal 返回空串被排除计数。
修复后证据片段由命中词正则定位(前后各扩 4 字)，`text[start:end]==quote` 逐条校验通过；normal 不产证据。

## 2. 全部 900 条（修复后）

- Accuracy 0.9156，Macro-F1 0.9085，证据有效 900/900，证据片段 759/759 有效

## 3. 解析失败重试演示

- 模拟前两次输出非法、第三次合法：calls=3，retries=2，最终 label=ad，evidence=“低价出售答案，加”，degraded=False

## 4. 离线降级演示（本地模型地址不可达）

- backend=local 指向不可达端口，degraded=True，label=ad，evidence=“专业代写，包过，”，retries=1，耗时 2.45s；网络失败统计 {'calls': 2, 'parse_fail': 2, 'retries': 1, 'degraded': 1, 'network_fail': 2}
