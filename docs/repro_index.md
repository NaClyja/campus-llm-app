# 复现索引（报告每个数字 → 命令 / 种子 / 输出文件）

> 答辩抽检时可按本表任选一行执行。所有脚本均在仓库根目录运行（`python -X utf8 scripts/xxx.py`），默认 `LLM_BACKEND=mock` 全离线。
> 一键全跑：`python scripts/reproduce_all.py`。

| 数字 / 结论 | 值 | 脚本（随机种子） | 输出文件 |
|---|---|---|---|
| 数据规模（用户/内容/社交边/交互/文本/情境） | 320 / 60 / 971 / 5290 / 900 / 5290 | `scripts/gen_data.py`（seed=20260101） | `data/*.csv`、`reports/data/data_card.json` |
| 误点噪声比例 | 264/5290 = 4.99% | `scripts/audit_data.py` | `reports/data/data_card.json:D1_interactions` |
| 第二标注组 groupB 占比 / 弱标签一致率 / kappa | 8.44% / 91.56% / 0.8798 | `scripts/audit_data.py` | `reports/data/data_card.json:D2_texts`、`label_stats.csv` |
| 推荐留出：训练/测试交互、冷启动用户数 | 4320 / 970 / 20 | `ml/train.py::_leave_out`（ratio=0.2, seed=42） | `reports/data/data_card.json:recommend_split_seed42`、`reports/recommend/cold_start_analysis.json` |
| LR 5 折 CV 最高 / 1-SE 选择 Macro-F1 | 0.9085±0.0177 / lr=0.25,l2=0.3 同分 0.9085 | `scripts/exp_supervised.py`（CV seed=42，随机搜索 seed=2026） | `reports/tuning/lr_selected.json`、`lr_grid_summary.csv`、`lr_random.csv`、`lr_convergence.csv`、`fig_lr_convergence.png` |
| LR unigram 同配置对照 Macro-F1 | 0.8819±0.0248 | 同上（`use_bigram=False`） | `reports/tuning/lr_selected.json:unigram_baseline_same_config` |
| K-Means 最优 k=2 轮廓系数 / 6 种子 ARI | 0.1434±0.0001 / 0.995 | `scripts/exp_cluster.py`（seeds=[0,1,2,3,42,2026]） | `reports/tuning/kmeans_summary.csv`、`kmeans_selected.json`、`fig_kmeans.png` |
| 推荐对比 5 种子均值（ItemKNN/SocialMF legacy/fixed/+fallback 的 P@10 与冷启动 P@10） | 0.2153 / 0.1343→0.1882→0.1895；冷启动 0.045 / 0.014→0.026→0.047 | `scripts/exp_recommend.py`（seeds=[42,0,1,2,2026]，K=10，epochs=40） | `reports/recommend/recommend_compare.csv`、`socialmf_seeds.csv`、`fig_recommend.png` |
| SocialMF 冷启动 0.01 复现 | seed=42, alpha=0.6, legacy 符号：P@10 0.1422，cold P@10 0.01 | 同上（`social_rule="legacy"`） | `reports/recommend/cold_start_analysis.json:legacy_reproduce_check` |
| 社交正则方向（好友向量距离 legacy vs fixed） | 2.3015 vs 0.2081 | 同上 | `reports/recommend/cold_start_analysis.json:embedding_distance_to_friends` |
| SocialMF alpha 网格 P@10 / cold P@10 | alpha=1.0 时 0.1969 / 0.04 | 同上（seed=42） | `reports/recommend/socialmf_alpha_grid.csv` |
| 审核 200 条：Accuracy / Macro-F1 / 证据有效 / 非 normal 覆盖率 | 基线 0.825 / 0.8091 / 96-200 → 修复 0.920 / 0.9147 / 200-200 / 100% | `scripts/eval_audit.py`（mock，固定取 `texts[:200]`） | `reports/llm/eval_summary.json|md`、`fixed_200.json`、`legacy_200.json` |
| 审核 900 条：Accuracy / Macro-F1 / 证据有效 | 0.9156 / 0.9085 / 900-900 | 同上 | `reports/llm/fixed_900.json` |
| 解析失败重试 / 离线降级演示 | retries=2, calls=3 / degraded=true, retries=1 | 同上 | `reports/llm/retry_demo.json`、`degrade_demo.json` |
| 性能：legacy P95 / optimized miss P95 / hit P95 | 0.4135ms / 0.0537ms / 0.0426ms | `scripts/benchmark_api.py`（用户抽样 seed=42，n=150，k=10） | `reports/perf/benchmark_summary.json|md`、`benchmark_raw.csv`、`fig_perf.png` |
| 性能：P95 分阶段分解（assemble/serialize 占比） | assemble 0.0142ms(26.4%)、serialize 0.0343ms(63.9%) | 同上 | `reports/perf/benchmark_summary.md`、`benchmark_summary.json:optimized_breakdown_miss_p95` |
| 性能：150 用户批处理均摊 miss/hit | 0.0141 / 0.0013 ms/人 | 同上 | `reports/perf/benchmark_summary.json:batch_*` |
| 选做：ItemKNN 冷启动 P@10 无引导/引导/随机对照 | 0.045 / 0.060 / 0.030 | `scripts/exp_optional.py`（固定 20 名冷启动用户，seed=42 切分） | `reports/optional/onboarding_results.csv`、`optional_summary.json` |
| 选做：多样性与新颖性（ItemKNN vs MMR λ=0.5/0.7/0.9） | ILD 0.5059→0.5120，P@10 0.2153→0.2156~0.2159 | 同上 | `reports/optional/diversity_metrics.csv` |
| 单元测试 | 27 passed | `python -m pytest -q` | 控制台输出（`tests/` 3 个文件） |
| 缺陷复现/修复提交 | B01–B10 | `git show <hash>`（见 `docs/bug_audit.md` 每行提交列） | `docs/bug_audit.md` |

## 现场抽检常用命令

```bash
# 1) 复现 SocialMF 冷启动 0.01（无需重跑全部）
python -X utf8 -c "import sys; sys.path.insert(0,'ml'); import numpy as np, data as D, recommend as RC, train as T; d=D.load_all('data'); R=D.build_matrix(d['inter'],320,60); Rtr,Rte=T._leave_out(R); W=np.zeros((320,320),dtype=np.float32); [ (W.__setitem__((a,b),w), W.__setitem__((b,a),w)) for a,b,w in D.social_edges(d['social'],320) ]; m=RC.SocialMF(k=16,epochs=40,alpha=0.6,seed=42,social_rule='legacy').fit(Rtr,W); print(RC.cold_start_metrics(Rtr,Rte,m.score(Rtr),10))"

# 2) 复现证据回溯率（200 条）
python -X utf8 scripts/eval_audit.py

# 3) 复现 P95 性能
python -X utf8 scripts/benchmark_api.py

# 4) 单元测试
python -X utf8 -m pytest -q
```
