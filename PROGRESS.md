# 项目进度

更新日期：2026-11-29（Asia/Shanghai）

## 当前阶段

光通信周报试点真实 DeepSeek 对照为旧版 2/9、报告版 9/9，一次响应耗时中位数 5.71 秒和 1.54 秒。股吧在 17 个有观测普通周中新增 8 个可复核日期，核验比例 8/12，恰好到预定门槛。命令行试点可用，网页报告入口与研究员用时、采纳率尚待验证。[实验和复跑](docs/records/2026-11-29-weekly-report-results.md) · [任务 #42](https://github.com/huhaoyang-123/EMO-Agent/issues/42)

研究工作台首版已实现。首页可离线筛查并复盘历史同向升温，核对贡献公司、实际价格路径和对照，导出带来源的笔记。DeepSeek 对话增加受限的历史目录工具。以多轮研究结论限定使用范围，后续用研究员任务完成率、用时和可查证性评价工作台。[开发验收](docs/records/2026-11-29-research-workbench.md) · [任务 #40](https://github.com/huhaoyang-123/EMO-Agent/issues/40)

跨公司股吧同步三项实验完成。3,251 个合格行业日只有 4 天同向同步、2 次进入，均为银行偏空。去掉头部三家公司后均跌出门槛，合格价格对照为 0。发现并修正早期股吧聚合日期错误，重跑后原“升温五日弱势未重现”的结论不变。[结果、纠正与复跑](docs/records/2026-11-29-sentiment-synchrony-results.md) · [任务 #38](https://github.com/huhaoyang-123/EMO-Agent/issues/38)

用新收到的 2019–2022 股吧和个股行情完成早期历史复验。采用修正底表后，原匹配口径五日差为 −0.085 个百分点，完整控制后为 +0.014，区间均跨零。早期样本未重现稳定的五日弱势，升温未改善预测误差。[早期复验与复跑](docs/records/2026-11-29-early-heat-results.md) · [任务 #36](https://github.com/huhaoyang-123/EMO-Agent/issues/36)

股吧升温五日增量诊断已完成。旧差 −0.321 个百分点复现，严格可配对样本在加控制前已为 +0.145，加完为 +0.188，区间跨零。加入升温未改善预测误差。短窗方向相近，但与旧 5 日实验部分重叠，独立时期仍待取得。保留历史线索，暂缓隔夜分解。[结果与复跑](docs/records/2026-11-29-heat-increment-results.md) · [任务 #34](https://github.com/huhaoyang-123/EMO-Agent/issues/34)

股吧状态路径检验已完成。个股升温后前五日相对收益低约 0.32 个百分点，前期走势匹配加严后点估计接近、调整区间跨零。偏多偏空及行业层面未出现稳定路径规律。已生成原始、相对和 K-means 路径图。[结果与复跑](docs/records/2026-11-29-sentiment-path-results.md) · [任务 #32](https://github.com/huhaoyang-123/EMO-Agent/issues/32)

20 日股吧状态实验已完成。覆盖 130,901 个个股评价行和 1,376 个行业评价行。升温条件下偏多与偏空的收益差在两层面均未通过检验，固定六格和 K-means 均未达到预测门槛。保留历史状态画像。[实验记录及复跑](docs/records/2026-11-29-sentiment-state-20d.md) · [任务 #30](https://github.com/huhaoyang-123/EMO-Agent/issues/30)

跨行业个股评分完成。5 日三行业加入净情绪后的 Brier 改善约 0.00000712，95% 区间跨零。按原门槛暂缓整体扩样，保留低、中关注度线索待独立时期复验。[评分报告](docs/results/cross_industry_score_v1.md) · [运行记录](docs/records/2026-11-29-cross-industry-score.md) · [评分任务 #28](https://github.com/huhaoyang-123/EMO-Agent/issues/28)

家用电器、汽车、银行数据准备、对齐和光通信原实验复现已验收。428 个代码、254,269 个预期公司日，最低联合覆盖率 98.34%。[数据验收](docs/records/2026-11-29-cross-industry-alignment.md) · [数据任务 #25](https://github.com/huhaoyang-123/EMO-Agent/issues/25)

现有 Windows 双击入口和本机 `.env` 已实现。Agent 工具质量评估方案留作产品后续工作。[评估与优化方案](docs/agent_evaluation_plan.md) · [实施记录](docs/records/2026-11-29-agent-launch-and-evaluation.md)

历史市场与情绪分析 Agent 的 MVP 已实现五项只读工具、DeepSeek 原生 Tool Calls、Streamlit 对话及离线工具直查。[开发规范 v1.0](docs/agent_development.md) · [MVP Issue #20](https://github.com/huhaoyang-123/EMO-Agent/issues/20) · [开发及验收记录](docs/records/2026-11-26-analysis-agent-mvp.md)

task3/task6 交接数据已迁入本地。开发规范 [PR #19](https://github.com/huhaoyang-123/EMO-Agent/pull/19) 和 MVP [PR #21](https://github.com/huhaoyang-123/EMO-Agent/pull/21) 均已进入主线。[迁入与校验记录](docs/records/2026-11-26-agent-spec-handoff.md)

主线代码已包含个股试点（PR #12）、交接复现（PR #13）、大盘背景与广度（PR #15）及影子预测（PR #17）。历史研究经过复现和评估，作为产品的研究证据保留。以下历史条目中的发布状态对应各阶段记录当时。

## 已完成

- 19 个必要数据/来源说明/复现文件已直接迁入，逐个 SHA-256 核验，原路径不保留副本。
- 明确 931723、行情＋情绪、1 日/5 日上涨概率；事件与 ETF 暂不加入。
- README、AGENTS、研究计划、数据字典、数据清单、Issue/PR 模板与基础实现已建立。

## 阶段1—4历史验证与发布记录

- Python 3.13.7 + uv 0.13.7，`python -m uv sync --locked` 通过，uv.lock 锁定依赖与哈希。
- `python -m uv run --locked pytest`：38 passed。
- 本地真实数据审计通过：15 文件哈希一致，2,376 行行情、83,653 行情绪、3,044,795 篇帖子；日度合计一致。
- 阶段1—3关联PR #4/#5/#6已合并。本轮已完成本地检查与复现，PR #8已创建；远程CI结果在PR检查页及Issue #7记录，按对应提交区分。


## 阶段2结果

625个可用日期；83,653情绪观测唯一映射，零未来统计时段，3,044,795篇帖子对账一致；6,702缺失时段保留。输出 data/derived/cutoff_v1/，开发记录 docs/records/2026-11-12-dataset.md。

## 阶段3结果

2026测试116天：1日行情53.45%、行情＋情绪54.31%、参照52.59%；5日两模型66.38%、参照65.52%。5日模型几乎总猜涨，平衡准确率51.25%；尚无稳定情绪增益证据。输出 outputs/baseline_v1/，开发记录 docs/records/2026-11-12-baseline.md。

## 下一步

如果取得同口径的独立时间样本，只复验事前界定的低、中关注度组的 5 日增益。当前暂停整体扩样和同一历史上的模型搜索，保留论文与 Agent 的历史证据入口。

## 已知限制

历史统计实际可得时间/修订未核实；成员按源Date匹配；缺失保留且覆盖随时间变化。样本有限，5日目标重叠；预测评估不等于可交易策略收益。

数学定义、实际系数、问题与下一轮路线已写入 docs/model_math.md（2026-11-13）。未追加第二轮调参或使用测试结果改模型。

## 阶段4结果

- 主分析2025向前验证：1日239天，行情/完整组准确率50.63%/42.26%，Brier 0.255244/0.255394；5日223天，准确率60.54%/59.64%，Brier 0.236807/0.243337。Brier改善季度数分别2/4与1/4。
- 固定C对照仍无稳定改善。2026旧改善的来源分解中，1日主要为覆盖和方向，5日主要为方向和热度；贡献不能跨期稳定延续，不能称为情绪预测优势。
- 正式输出outputs/stability_v1/，144个模型、10,404行预测；完整复跑156个产物哈希一致，独立重算60项比较/贡献通过；原基线概率复现。临时复跑目录校验后删除。
- 记录docs/records/2026-11-17-stability.md；报告docs/results/stability_v1.md。本次没有修改数据、标签、模型族或阈值，也没有用结果追加调参。

## 阶段5启动记录（2026-11-17，已完成）

情绪表达/时滞/变量选择与受限非线性对照；冻结方案docs/records/2026-11-17-features-plan.md，配置configs/features_v1.json。GitHub连接失败暂以独立本地分支推进，评分前提交方案。

## 阶段5本地完成（2026-11-17）

Issue #9，feat/stage5-feature-selection。25组情绪表达、只用过去的筛选与最小改善规则、相同变量浅层树对照均完成。3/8折选中情绪，随后季度均恶化；无稳定滞后/平滑增益。树总体概率误差更大，暂不升级复杂模型。报告docs/results/features_v1.md；输出outputs/features_v1/。

42 tests passed（6条合成日期算术依赖弃用警告）；15文件审计通过；60产物复跑哈希一致，旧固定C臂预测复现及独立评分16项通过。初次UTF-8读取失败及修复已记录。下一步优先稳定公司/时段口径重构，覆盖与行情控制后的情绪表达；尚未执行。发布状态见Issue #9和本阶段PR。

## 阶段6实现与验证（评分前）

已实现公司面板、固定三组共享逻辑回归、指数对应三组、日期等权与配对区块区间。61项测试通过；17文件真实审计与依赖锁定通过。首次合成测试发现pandas groupby的observed同名属性冲突，改为显式列索引；已修复，未更改方案。即将构建真实面板并评分。

## 阶段6本地完成（2026-11-20）

输入新增两文件直接迁移、17文件审计通过；31,001特征合格公司日、625日期、64历史代码。72个模型，137,532行评估预测。2025方向Brier增益：1日−0.000030、5日−0.000011；2026上半年：1日−0.000014、5日+0.000008，区间均含零。两个期限均未通过继续门槛。

61 tests passed（6条既有依赖弃用警告）；64,456标签/32,228换手率/83,653源ID/32组指标/42组增益独立核对，完整复跑83产物哈希一致。原始/正式结果不变；删除已核验复跑目录遭自动审批拦截（blocked by policy），outputs/company_pilot_v1_repro暂时保留。报告docs/results/company_pilot_v1.md，记录docs/records/2026-11-20-company-pilot.md。

## 阶段6发布（2026-11-21）

本地实现、正式运行、独立验证、结果报告均完成并已提交推送。PR #12关联Closes #11，保持待审，不自动合并。Git工作树已核查干净，真实数据和模型受.gitignore保护。远程Windows/Ubuntu测试按最终提交在Issue #11记录，不以旧提交通过代替新提交检查。

## 任务一 接手复现（2026-11-25，成员 A）

PR #13：三轮实验复现一致（最大差 ≤1e-10），修复 Windows 路径清单在 macOS/Linux 上不可读的问题。记录 docs/records/2026-11-25_交接复现.md。

## 任务三 大盘背景与广度（2026-11-25，成员 A，Issue #14）

评分前方案 docs/records/2026-11-25-context-plan.md。中证全指背景（G）、成分股上涨比例与离散度（B）、情绪（S）的 M/MG/MS/MGS/MGB/MGBS 滚动对照。按预设规则未发现 G 或 S 的稳定增量；B 在 5 日按规则通过但区间含 0、2026H1 相反。2025 所有模型 Brier 均不如训练期上涨比例参照。报告 docs/results/context_v1.md。补充（context_v1b）：训练内剩余情绪仍无增量、5 日显著变差；校准显示所有模型系统性低估上涨概率（1 日约 7、5 日约 11–12 个百分点）。变量写入 docs/data_dictionary.md。

## 任务六 冻结与影子预测（2026-11-25，成员 A，Issue #16）

冻结 prior/M/MG/MGB（≤2026-06-30），在从未用于建模的 2026-07-01—10-09 共 67 日首轮检验：所有模型 Brier 均差于训练期上涨比例参照；模型平均预测上涨概率明显高于实际（指数回落期）。广度 5 日有弱正向迹象。新增 shadow-predict / shadow-evaluate 每日流程。报告 docs/results/shadow_v1.md。
