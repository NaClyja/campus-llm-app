# 校园社群大模型推荐与内容审核平台（人工智能课程综合项目）

本项目由两人小组合作完成：在给定的基线工程上，修复了“注释与实现不一致”的缺陷，完成了超参数验证、推荐算法对比与 SocialMF 冷启动改进、大模型审核模块的结构化改造与可解释性提升、推荐接口性能优化，并完成了选做实验。

- 组员与分工：余晋安（NaClyja，负责数据/超参/SocialMF/性能/仓库，50%）；石仕华（负责大模型审核/可解释性/选做/报告，50%）
- 报告：docs/实验报告.pdf（源文件 docs/实验报告.md）
- 答辩 PPT：docs/答辩PPT.pptx
- 缺陷台账：docs/bug_audit.md｜数据说明书：docs/data_card.md｜复现索引：docs/repro_index.md

## 1. 环境

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # numpy / fastapi / uvicorn / httpx / matplotlib / pytest
```

大模型后端默认为 mock，如需接入国内开源大模型，只需修改环境变量，代码无需改动：

```bash
# 本地 vLLM 部署 Qwen2.5-7B-Instruct
export LLM_BACKEND=local LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=Qwen2.5-7B-Instruct
# 本地 Ollama
export LLM_BACKEND=ollama LLM_MODEL=qwen2.5:7b
# 阿里云百炼 / DeepSeek / 智谱（OpenAI 兼容）
export LLM_BACKEND=dashscope LLM_API_KEY=sk-xxx
export LLM_BACKEND=deepseek  LLM_API_KEY=sk-xxx
export LLM_BACKEND=zhipu     LLM_API_KEY=sk-xxx
```

## 2. 一键复现

```bash
python scripts/gen_data.py            # 生成 D1–D4 数据集（seed=20260101）
python scripts/reproduce_all.py       # 可选：按顺序重跑全部实验、测试与基准（约 3–5 分钟）
python ml/train.py --all              # 跑全部基线模块（修复后版本）
python app/main.py                    # 启动服务：http://127.0.0.1:8000
```

> 注意：ml/train.py --all 会覆盖 reports/ 根目录下的原始报告，因此原始报告已另存到 reports/baseline_original/。各实验的完整输出见 reports/tuning/、reports/recommend/、reports/llm/、reports/perf/、reports/optional/、reports/data/。

### 各实验单独复现

```bash
python scripts/audit_data.py          # 数据审计 → reports/data/
python scripts/exp_supervised.py      # LR 网格/随机搜索 + 收敛曲线 → reports/tuning/lr_*
python scripts/exp_cluster.py         # K-Means 多种子 k=2..10 → reports/tuning/kmeans_*
python scripts/exp_recommend.py       # 推荐对比 + SocialMF 冷启动复现/改进 → reports/recommend/
python scripts/eval_audit.py          # 审核模块基线 vs 修复评测、重试/降级演示 → reports/llm/
python scripts/benchmark_api.py       # 推荐接口 P95 与分解、批处理 → reports/perf/
python scripts/exp_optional.py        # 选做：新用户引导 + 多样性/新颖性 → reports/optional/
python -m pytest -q                   # 27 个单元/接口测试
```

## 3. 目录

```
ml/data.py          数据加载、unigram+bigram 文本特征、矩阵构建、留出切分
ml/supervised.py    逻辑回归(均值梯度+收敛历史) / KNN / 高斯NB / CART
ml/cluster.py       K-Means(k-means++/空簇重置) 与轮廓系数
ml/recommend.py     Popularity / ItemKNN / MF / SocialMF / P@K、R@K、NDCG@K、冷启动指标
ml/llm_client.py    大模型统一调用层（结构化 JSON、证据 span、重试、离线降级、6 种后端）
ml/explain.py       可核验推荐理由与分数分解
ml/serving.py       推荐服务引擎（预计算、TTL/LRU 缓存、批处理、发布入池、耗时分解）
ml/plot_style.py    matplotlib 中文字体配置
app/main.py         FastAPI：登录 / 发布 / 推荐流 / 审核记录 / 批量推荐 / 审核详情
app/static/index.html  前端四区块页面（证据高亮、降级/重试标记、理由与分数分解）
scripts/            数据生成、审计、各实验与基准脚本
tests/              pytest 单元与接口测试（27 个）
docs/               报告、PPT、数据说明书、缺陷台账、复现索引、A/B 设计
reports/            全部实验输出（CSV/JSON/MD/PNG），含 baseline_original 原始基线
data/               D1–D4 合成数据（seed=20260101）
```

## 4. 关键结果（详见 docs/实验报告.pdf）

- 修复了 10 处“注释与实现不一致”的问题（docs/bug_audit.md），包括 SocialMF 社交正则梯度符号、推荐已读过滤反转、证据抽取只取前 12 字、LR 偏置梯度尺度、bigram 未实现、字段命名等；
- LR：5 折 CV Macro-F1 为 **0.9085**（unigram 同配置 0.8819；基线单次划分 0.8999），随机搜索最优同为 0.9085；按 1-SE 规则选择了正则更强的配置（lr=0.25、l2=0.3），并说明了为何不盲目选择指标最高的一组；
- K-Means：k=2 轮廓系数 **0.1434**（6 种子标准差 0.0001，ARI 0.995），与任务书 0.2712 的差异在报告与台账中如实说明；
- 推荐：ItemKNN 的 P@10 0.2153 仍为最优；SocialMF 修正符号后，5 种子均值 P@10 由 0.1343 提升到 0.1882，冷启动 P@10 由 0.014 提升到 0.047（修正符号 + ItemKNN 冷启动回退），并分析了社交正则项未能改善冷启动的原因；
- 大模型审核：Accuracy 由 0.825 提升到 **0.920**、Macro-F1 由 0.8091 提升到 **0.9147**，证据片段 200/200 通过 text[start:end]==quote 校验，非 normal 预测的证据覆盖率为 100%，并给出了解析失败重试与离线降级的演示；
- 性能：推荐接口 P95 由 0.4135 ms 降至首次 0.0537 ms / 缓存命中 0.0426 ms（约 7.7×/9.7×），150 用户批处理均摊 0.0141 ms/人，并给出了 P95 的分阶段分解；
- 选做：兴趣标签引导使 ItemKNN 冷启动 P@10 由 0.045 提升到 0.060（随机热门对照为 0.030），MMR 在几乎不损失准确率的前提下略微提升了多样性；另附 A/B 测试设计文档。
