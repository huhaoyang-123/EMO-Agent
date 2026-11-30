# EMO-Agent 研究工作台首版

[任务 #40](https://github.com/huhaoyang-123/EMO-Agent/issues/40) · `product/40-research-workbench` · [PR #41](https://github.com/huhaoyang-123/EMO-Agent/pull/41) 待审，以[同步实验 PR #39](https://github.com/huhaoyang-123/EMO-Agent/pull/39)分支为基底。

## 研究员可以完成的任务

双击 `Start EMO-Agent.cmd`，首页进入「历史复盘」。选择板块、日期和事件类型，查看覆盖、广泛升温日、同步日和事件首日，逐个打开贡献、剔除头部后的结果、交易日前后路径和匹配对照。选择「下载复盘笔记」保存本次筛查、完整路径及来源。展示分别处理有效覆盖零命中、无有效覆盖、对照缺失及校验失败。原光通信工具可在「工具直查」及「DeepSeek 对话」进入。

开放给 DeepSeek 的第六个工具仅接收板块、起止日和事件类型，返回目录覆盖及事件当日证据。价格路径、贡献公司的明细和导出留在离线工作台。规则、事件册、匹配和统计口径沿用 [PR #39 的实验](2026-11-29-sentiment-synchrony-results.md)。用途是筛查值得研究的案例和核对证据，未来收益只在历史复盘中显示。

## 输入、交接与输出

- 快照 `outputs/sentiment_synchrony_v1_cutoff_fixed/`。按 `configs/review_snapshot_v1.json` 校验实际读取的 CSV，任何更改应走新快照验收。两段有效研究区间分开展示。光通信只用后段。
- 授权交接包 `outputs/research_workbench_v1/EMO-Agent-research-snapshot-v1.zip`。六份冻结派生文件可独立启动离线历史复盘，无需原始行情或情绪文件。压缩包 SHA-256 为 `15655340dc2558b0faba33a513b6380f9363b62652e1949edda3124260897d1f`。数据包在本机，按团队渠道交接。
- 浏览器样例下载 `outputs/research_workbench_v1/EMO-review-480000-2021-07-29.md`。样例银行复盘包括 38/40 公司覆盖，后五日相对收益 −5.98 个百分点及无合格对照说明。

## 已执行的验收

| 校验 | 观测结果 |
|---|---|
| `python -m uv sync --locked`、`python -m uv run --locked pytest`、`git diff --check` | 依赖锁定，111 项测试通过，旧特征测试仍有 6 项 NumPy 弃用提示，Git diff 检查通过。 |
| `python -m uv run --locked emo-agent audit-data` | 原有 17 份输入审计通过。 |
| `python -m uv run --locked python scripts/verify_agent_mvp.py --research` | 原五项工具样例、行情越界、无密钥路径、银行两事件、光通信零命中、历史区间缺口、导出字段均通过。 |
| 本地浏览器 | 核对银行的当日证据与价格曲线、对照漏斗、光通信 359 个合格行业日与零命中。点击下载并核对实际 Markdown。 |
| 独立复盘包 | 六个压缩成员及校验和一致。只放冻结包和校验配置即可打开；在隔离副本里更改价格 CSV 后，离线页面拒绝展示该价格路径和导出。 |
| DeepSeek 协议 | 模拟 HTTP 下验证第六工具名字、参数白名单、调用 ID 和响应。真实模型从中文问题自主选工具的成功率未测。 |

## 下一次产品验收

用相同的数据和任务，让研究员分别用旧工具及工作台完成无命中查询、缺口判断和带对照说明的案例复盘。先冻结正确的事件、区间和来源，记录一次完成率、完成时间、错误解读和证据可追溯性。当前为本地可使用版本，研究员试用和真实服务路由质量尚待测量。[评估方案](../agent_evaluation_plan.md)
