# 股吧关注行为增量检验

三行业公司日面板来自已验收的历史扩样研究。全历史窗口、1 日与 5 日期限、六个时间前推评估折、公司截距与 L2 逻辑回归均保持冻结。升温状态使用截至预测日的 5 日发帖率与此前 60 个交易日中位数，每折阈值仅使用训练样本。源时段首次实际可得时间仍未核实，本研究属于回顾性评价。

| 主要比较 | 相对 Brier 改善 | 95% 配对区间 |
|---|---:|---:|
| 5 日，连续关注度对行情及覆盖控制 | +0.12428% | +0.04630% 至 +0.20406% |
| 1 日辅助比较 | +0.02761% | +0.00561% 至 +0.04917% |

5 日评价覆盖 134,926 个公司日、329 个交易日及 424 个证券。三个行业与六个季度中的四个方向为正。绝对活跃度单独对照的 5 日改善为 +0.13212%，相对热度与升温事件区间均跨零。主要比较区间上界低于预设 2%。完整数据和逐行预测保留在本地。

## 复现

需已有本地 `outputs/historical_expansion_20261203_v1` 的已验收面板和清单、相关交易日历及 PyArrow。评分会检查已归档产物的哈希。使用新运行编号，避免覆盖以前的实验。

```powershell
$env:PYTHONPATH = "$PWD\src"
$env:OPENBLAS_NUM_THREADS = "2"
$env:OMP_NUM_THREADS = "2"
.\.venv\Scripts\python.exe -B -m emo_agent.closure --run-id replay_01
.\.venv\Scripts\python.exe -B .\scripts\verify_closing_decomposition.py --run-id replay_01
```

正式本地结果为 `outputs/attention_decomposition_v2/`。独立核验包括 10 日与 20 日两种日期块区间。
