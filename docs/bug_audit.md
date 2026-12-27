# 基线工程"注释与实现不一致"审查台账

> 逐条列出 `campus_llm_app` 基线中注释/文档与实现不一致的位置、复现证据、修正方式与对应提交。
> 状态：D1 已修正数据/模型层；推荐、大模型、接口层在后续分支继续修正并回填本表。

| 编号 | 文件:位置 | 注释/文档怎么说 | 实际实现 | 复现证据 | 修正 | 提交 |
|---|---|---|---|---|---|---|
| B01 | `ml/data.py::build_text_matrix` | "词袋 + 二元特征" | 只构造字符 unigram，无 bigram | `vocab` 仅含单字符；与注释矛盾 | 增加字符 bigram 特征（`use_bigram=True` 默认，`False` 可复现基线） | `fix(data): 补齐文本特征的字符二元组(bigram)实现` |
| B02 | `scripts/gen_data.py` 情境字段 | D4 为"时段、设备、**是否晚间**" | 字段名 `is_weekend`，值却是 `hour >= 18` | `data/context.csv` 表头为 `is_weekend`，18 点后为 1 | 字段更名为 `is_evening`，重新生成 `context.csv`（其余数据行逐字节一致） | `fix(data): 修正情境字段命名 is_weekend→is_evening …` |
| B03 | `ml/supervised.py::LogisticRegression.fit` | "全批量梯度下降"，损失=交叉熵+0.5·l2·‖w‖² | 权重梯度对样本求和，偏置梯度用 `err.mean()`，尺度相差 n 倍 | n=675：偏置学习率仅为权重的 1/675 | 偏置改为 `err.sum(axis=0)`，并记录逐轮 loss/acc 供收敛曲线使用 | `fix(supervised): 统一逻辑回归权重与偏置梯度尺度…` |
| B04 | `ml/cluster.py::kmeans/choose_k` | "标准 K-Means：随机选点初始化+…" | 单次随机初始化、空簇不重置；`choose_k` 对每个 k 重复跑两遍 kmeans | 存在空簇时质心停留初始点；`choose_k` 耗时翻倍 | 改为 k-means++ 初始化、空簇重置最远点、`choose_k` 只跑一次 | `fix(cluster): K-Means 改用 k-means++ 初始化…` |
| B05 | `ml/recommend.py::SocialMF.fit` | 社交正则"让关系紧密的用户向量彼此靠近" | 梯度符号为 `+=`（上升），实际把好友向量推远 | 冷启动 P@10 = 0.01，低于无社交项的 MF(0.02)；冷启动用户到好友向量平均距离 2.3015（修正后 0.2081） | 改为 `-=`；保留 `social_rule=legacy` 复现基线；冷启动再加 ItemKNN 回退 | `fix(recommend): 修正 SocialMF 社交正则梯度符号并补充 NDCG/冷启动指标` |
| B06 | `app/main.py::recommend` | "过滤掉该用户已经交互过的内容, 只保留未读候选" | `if R[i, j] > 0` 只保留已交互内容 | 推荐结果全是已读内容 | 预计算未读候选顺序 `static_order`；推荐不再返回已读物品；pytest `test_recommend_excludes_seen_and_has_evidence` 覆盖 | `feat(serving): 新增推荐服务引擎——预计算、TTL缓存、批量推荐与发布入池` / `feat(api): 修复推荐已读过滤缺陷，新增批量推荐/审核详情接口与证据高亮界面` |
| B07 | `ml/llm_client.py::extract_evidence` | "证据片段要真的出现在原文里, 且尽量覆盖命中词" | `return text[:12]`；normal 返回空串 | 原文触发词常位于第 10 字之后，前 12 字并不含命中词；基线 96/200 仅因 normal 空串被排除 | `extract_evidence_spans` 正则定位 + 前后扩 4 字 + `text[start:end]==quote` 校验；200/200 合法、非 normal 覆盖 100% | `feat(llm): 审核模块结构化输出、证据 span 回溯校验、解析重试与离线降级` / `exp(llm): 审核模块基线对比评测、证据回溯统计与重试/降级演示` |
| B08 | `ml/llm_client.py::PROFILES/moderate/chat` | mock 为离线规则替身；解析失败重试、离线降级 | `PROFILES` 无 `mock` 键，回退到 `local`，mock 显示模型为 Qwen2.5-7B-Instruct；解析失败直接回落 normal/0.0 且无重试；网络错误静默降级无日志 | `reports/baseline_original/llm.json` backend=mock 而 model=Qwen2.5-7B-Instruct | 新增 mock profile；结构化 schema 校验 + 最多 2 次纠错重试 + 规则离线降级并留痕；重试/降级演示见 `reports/llm/retry_demo.json`、`degrade_demo.json` | `feat(llm): 审核模块结构化输出、证据 span 回溯校验、解析重试与离线降级` / `exp(llm): 审核模块基线对比评测、证据回溯统计与重试/降级演示` |
| B09 | `app/main.py::publish` | "先过审核, 通过后才进入推荐池" | 通过后只追加审核日志，未加入推荐池 | 发布内容不会出现在任何用户推荐中 | `ServingEngine.publish` 把审核通过内容加入动态 new_items 池并版本失效缓存；推荐按类别兴趣合并排序 | `feat(serving): 新增推荐服务引擎——预计算、TTL缓存、批量推荐与发布入池` / `feat(api): 修复推荐已读过滤缺陷，新增批量推荐/审核详情接口与证据高亮界面` |
| B10 | `app/main.py::recommend` & `ml/recommend.py::ItemKNN.score` | 接口应高效返回 Top-K | 每次请求重算 `score(R)`（拷贝 S、逐列 top-k 掩码）且仅按 user:k 缓存、无失效 | 压测 P95 见 `reports/perf/benchmark_summary.md`：legacy P95 0.4135ms vs optimized miss 0.0537ms / hit 0.0426ms | 启动预计算 S_base 与候选顺序、理由预热、TTL/LRU 缓存（键含 version）、`recommend_batch` 与 `/api/recommend/batch`；发布入池失效缓存 | `perf(serving): 记录推荐耗时分解并预热 Top-20 可核验理由缓存` / `exp(perf): 推荐接口基准测试与优化前后 P95 耗时分解结果` |

## 附：基线数字复现与任务书差异

| 指标 | 任务书 | 随包 `reports/` | 本仓库复跑（修复前，单次 split） |
|---|---|---|---|
| 有监督最优 Macro-F1 | KNN k=3，0.9055 | LogReg 0.8999 / NB 0.8999；KNN k=3 0.8711 | NB 0.8999；KNN k=3 0.8767 |
| K-Means 最优 | k=2，silhouette 0.2712 | k=2，0.1432 | k=2，0.1432 |
| 推荐 P@10（ItemKNN/MF/SocialMF） | 0.2153/0.1709/0.1528 | 0.2153/0.1659/0.1569 | 0.2153/0.1781/0.1422 |
| 冷启动 P@10（ItemKNN/SocialMF） | 0.045/0.01 | 0.045/0.01 | 0.045/0.01 |
| 审核 Accuracy / Macro-F1 / 证据可回溯 | 0.825/0.8091/96-200 | 同 | 同 |

> 说明：修复后重跑 `ml/train.py --all` 会覆盖 `reports/` 根目录下的报告，原始随包报告已另存到 `reports/baseline_original/` 供对照。

结论：数据规模与冷启动人数、LLM 指标完全一致；监督/聚类/矩阵分解类指标因随机初始化与环境（numpy 版本）存在小幅差异，K-Means silhouette 与任务书给出的 0.2712 差异较大（随包 reports 亦为 0.1432）。报告以本仓库脚本 + 固定种子输出为准，并如实标注差异。
