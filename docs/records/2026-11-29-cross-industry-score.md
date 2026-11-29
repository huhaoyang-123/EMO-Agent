# 跨行业评分与决策记录

2026-11-29（Asia/Shanghai）。任务 [#28](https://github.com/huhaoyang-123/EMO-Agent/issues/28)，分支 `research/28-cross-industry-score`。数据验收来自 [PR #27](https://github.com/huhaoyang-123/EMO-Agent/pull/27)，评审入口见任务 #28。评分配置与实现先提交为 `f43a982c572d93c2aac22106ab6262bae98afd76`，再在干净工作树上运行。

## 实际运行与核验

使用已验收公司日面板、逐折归属和旧光通信预测，验证快照哈希。逐折逐期限比对训练与评价的公司、日期、行业和标签终点。实跑 36 个模型，保存 279,834 行成对概率及 504 行汇总。模型系数和逐折概率留在本地。

重新从保存的预测逐行核对 279,834 个实现标签，独立汇总 490 行跨行业评分，核对输入及输出 11 个哈希。另以独立运行目录复跑全部 36 个模型，预测、系数、分数和决定共四份文件的 SHA-256 完全一致。锁定依赖同步、94 项测试及既有快照 17 项数据审计通过。测试输出含 6 条既有依赖弃用提示。

在仓库根目录运行：

```powershell
python -m uv run --locked --with duckdb==2.0.1 python scripts/score_cross_industry.py --run-id cross_industry_score_v1
```

使用未占用的运行 ID 重跑。`outputs/cross_industry_score_v1/` 中含 `run.json`、`predictions.csv`、`coefficients.csv`、`scores.csv`、`decision.json` 和 `independent_verification.json`。可用 `run.json` 中的 `artifacts` 比较两次运行。完整输入路径和 SHA-256 见运行清单。

## 决策

按[事前门槛](../cross_industry_pilot.md)选定只保留低、中关注度的 5 日线索，等待独立时期复验。全样本扩样门槛未通过，暂停整批历史补采和进一步搜索。完整结果见[评分报告](../results/cross_industry_score_v1.md)。现有报告限于历史评价，历史真实可得时间、跨样本稳定性与交易收益待进一步证据。
