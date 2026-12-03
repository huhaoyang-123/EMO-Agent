# 四行业历史数据覆盖与统一截止

2026-12-03（Asia/Shanghai）。本轮描述性复盘统一截止于 2026-06-30。四行业等权行情及股吧复盘从最晚有可核验成分的日期对齐。历史研究快照继续供原实验复现。[PR #46](https://github.com/huhaoyang-123/EMO-Agent/pull/46)

## 当前分析范围

| 数据层 | 覆盖范围 | 已验收边界 |
|---|---|---|
| 四行业共同复盘 | 2023-10-31 至 2026-06-30，645 个交易日 | 每行业每个交易日都有历史成分、达到覆盖要求的等权行情及至少一个股吧观察 |
| 汽车、家电、银行既有历史 | 2019-01-02 至 2026-06-30 | 2023 年断档已补。2019-01-02 有行情但缺上一交易日复权锚点，等权日收益为空。2020–2025 及 2026 年上半年每个交易日均具备可用的等权收益 |
| 光通信发布前 | 2019-01-02 至 2023-10-30 | 有 931723 回算指数；发布前缺可核验的历史成分，等权收益、广度及按成分归属的股吧统计留空 |
| 000985 和 931723 | 2019-01-02 至 2026-06-30，各 1,815 个交易日并保留 2018-12-28 指数前收 | 000985 补 913 个原文件缺少的日期。903 个重叠日最大收盘差 0.005，原 CSMAR 精度在重叠日期保留。931723 的 1,816 个重叠日（含前收锚点）收盘和成交额一致 |

交易日历核对两套冻结历史日历的交集，并用上交所休市安排核验 2026 年上半年。光通信官方指数与历史公司等权分开展示，跨行业计算仍使用共同有效交易日。同日有股吧观察并不代表所有公司都发帖或所有时段均有数据，报告保留指标各自的共同样本量及缺失。[光通信指数资料](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/931723factsheet.pdf) · [2026 年上交所休市安排](https://www.sse.com.cn/disclosure/dealinstruc/closed/c/c_20251222_10802510.shtml)

## 2023 年补入方法和检查

使用原 CSMAR 全市场个股行情包、CNRDS 2023 股吧包、2022 年尾部的股吧窗口及既有申万成员区间。补入 68,927 行公司日，面板合计 636,901 行。原市场文件 2023 年 9 月末与 10 月初的拼接通过 386 家证券的同源日收益校验，超容差差异为零。重建 189,700 条 2023 股吧分时来源记录，核对 7,832 个稳定重叠公司日的帖量和观测小时。三只新纳入的早期成员仅缺行情，交易所通过原 BaoStock 名录验证，均保留在覆盖分母。

新版本目录为 `data/derived/research_coverage_20260630_v1/`。统一配置在交易日历、指数及公司成员窗口执行同一截止日，即使使用早期备用快照也不会露出下半年行情。快照的 SHA-256、来源和阶段性验收位于版本目录。公司、股吧原始表及派生数据留在本机。复跑时保留原版，使用新目录并验收后再登记哈希。

```powershell
python -m uv run --locked python scripts/extend_research_coverage.py --version research_coverage_replay --through 2026-06-30
python -m uv run --locked python scripts/backfill_research_company_days.py --version research_coverage_replay --through 2026-06-30
python -m uv run --locked python scripts/verify_unified_research.py --run-id fresh_coverage_review
```

逐年交易日覆盖、四行业共同窗口 JSON、2023 三行业样例和常规四行业复盘见 `outputs/unified_research_coverage_h1/`。历史情绪首次可得时间仍未验证；后续模型研究继续使用原实验版本或另行冻结方案。
