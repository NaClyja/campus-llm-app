# 数据说明书（Data Card）

> 生成脚本：`scripts/gen_data.py --seed 20260101`（合成数据，禁止替换为公开数据集）
> 审计脚本：`scripts/audit_data.py` → `reports/data/data_card.json`、`label_stats.csv`、`audit.md`

## 1. 数据来源与可复现性

全部数据由 `scripts/gen_data.py` 用 `random.Random(20260101)` 合成；数据目录 `data/` 下的 6 个 CSV 重新生成后逐文件一致（除 `context.csv` 字段名按 B02 修正为 `is_evening` 外，其余文件字节级不变，见提交 B02 的 `git diff --stat`）。

## 2. 数据表（D1–D4）

| 数据集 | 文件 | 规模 | 字段 | 说明 |
|---|---|---|---|---|
| D1 交互 | `data/interactions.csv` | 5290 条；320 用户 × 60 内容；密度 0.2755 | user_id, item_id, ts, hour, device, action, dwell_sec, is_noise | 隐式反馈（click/collect），5% 误点噪声 `is_noise=1` 共 264 条（4.99%）；用户活跃度长尾，最小 1 条 / 最大 36 条 / 中位数 13 条 |
| D2 文本 | `data/texts.csv` | 900 条 | text_id, text, label, label_source | 四类标签 normal/ad/abuse/privacy：400/190/170/140；`label_source=groupB` 76 条（8.44%）为第二标注组，含标注噪声 |
| D3 社交 | `data/social.csv` | 971 条边 | src, dst, weight | 带权无向；平均度 6.07，最大度 15，权重 0.3–0.999，无孤立用户 |
| D4 情境 | `data/context.csv` | 5290 行（与 D1 对齐） | user_id, item_id, hour, device, is_evening | 时段四段分布均衡（00-05:1317 / 06-11:1290 / 12-17:1350 / 18-23:1333）；`is_evening=1` 占 25.2%；device 与 D1 一致 |
| 用户属性 | `data/users.csv` | 320 | user_id, age, dept, device, group_id, signup_day | 4 个学院（计算机 96 / 外语 67 / 经管 74 / 艺术 83），4 个 group 各 80 人 |
| 内容属性 | `data/items.csv` | 60 | item_id, title, category, owner_id, created_ts | 5 个类别各 12 条（课程资料/社团活动/二手交易/失物招领/讲座信息） |

## 3. 质量检查

### 3.1 缺失与取值
- 6 张表无空值、无重复主键；D4 与 D1 逐行对齐（5290=5290）；D3 无自环、无重边。
- D1 中 320 名用户均有交互（无 0 交互用户）；`action` 分布 click/collect 约 3:1，`dwell_sec` 5–300。

### 3.2 标注一致性（D2）
用类别提示词构造弱标签（ad: 微信/代写/刷单/返利/私聊/包过/出售/免费领/代理；abuse: 脑子/笑死/滚/丢人/没上过学；privacy: 身份证/手机号/住址/钥匙；其余 normal），与人工标签比对：

- 总体一致率 **91.56%**，Cohen's kappa = **0.8798**（`reports/data/label_stats.csv`）。
- **groupA 一致率 100.0%，groupB 一致率 0.0%**：groupB 的 76 条文本来自其他类别的模板但保留原标签，即 8.44% 的系统性标注噪声。这解释了 mock 规则审核的准确率上限（约 0.825–0.91），也说明"仅靠关键词规则无法达到 100%"。

| 标签 | 条数 | 占比% | 弱标签一致数 | 一致率% |
|---|---|---|---|---|
| abuse | 170 | 18.89 | 153 | 90.00 |
| ad | 190 | 21.11 | 173 | 91.05 |
| normal | 400 | 44.44 | 369 | 92.25 |
| privacy | 140 | 15.56 | 129 | 92.14 |

### 3.3 特征工程约定
- 文本：字符 unigram + 字符 bigram（`ml/data.py::build_text_matrix(use_bigram=True)`，修正 B01）；不使用任何标签/来源字段。
- 情境：`hour` 可按四段 one-hot、`device` one-hot、`is_evening` 二值；`is_noise` 只用于数据审计/清洗对照，**不得作为模型特征**。
- 标签泄漏检查：`label_source`、`text_id` 不进入特征。

## 4. 评测切分约定（推荐模块）

与 `ml/train.py::_leave_out(ratio=0.2, seed=42)` 完全一致：按用户留出 20% 交互作测试集。
- 训练交互 4320 条，测试交互 970 条；
- 训练集中交互 < 3 条的用户共 **20 名**，定义为冷启动用户（与任务书一致）。
- 评估指标：P@10、R@10、NDCG@10、冷启动 P@10；所有随机种子在 `scripts/exp_recommend.py` 固定并写入结果 JSON。
