# EMO Agent

EMO-Agent 是一个本地股吧情绪研究工作台。研究员可以筛查银行、汽车、家电和光通信的历史同步升温事件，复盘贡献公司、后续价格路径和可比对照，再导出有来源的研究笔记。光通信指数（931723）的行情、市场广度和历史成分股工具也可单独查询。

## 当前阶段

跨行业个股评分已完成。情绪方向的 5 日总体增益未达到扩样标准，低、中关注度组保留为待独立验证的线索。光通信保留为主题对照。[跨行业评分报告](docs/results/cross_industry_score_v1.md) · [事前方案与验收标准](docs/cross_industry_pilot.md)

现有历史分析 Agent 的产品开发以 [金融市场分析智能体开发文档 v1.0](docs/agent_development.md) 为规范。MVP 已实现市场概览、成分股比较、情绪与行情关系、异常候选和研究证据查询。确定性 Python 工具计算数值，DeepSeek 负责调用和解释。进度见 [PROGRESS.md](PROGRESS.md)。

既有短期预测研究作为证据保留。多轮实验未发现稳定的情绪增量，冻结模型在影子检验中未优于训练期上涨比例参照。[个股有限试点](docs/results/company_pilot_v1.md) · [大盘背景和广度](docs/results/context_v1.md) · [影子预测](docs/results/shadow_v1.md)

## 启动工作台

**Windows 日常使用：双击仓库根目录的 `Start EMO-Agent.cmd`。** 它用 Python 3.13 和 uv 按锁文件准备依赖，然后启动本机页面。若缺少 uv，入口会先安装固定版本。使用期间保留启动窗口；若浏览器没有自动打开，可打开 [本机界面](http://127.0.0.1:8501)，或使用窗口显示的网址。

使用 DeepSeek 对话时，在仓库根目录的 `.env` 中填入 `DEEPSEEK_API_KEY=` 后面的值，保存并刷新页面。首次启动会为缺少 `.env` 的新克隆创建空模板，保留已存在的配置。`.env` 由 Git 忽略，`.env.example` 是可提交的空模板。请在本机编辑密钥。

默认模型为 `deepseek-flash`，可在 `.env` 中设置 `DEEPSEEK_MODEL`。已有进程环境变量优先于 `.env`，界面的密码框可在当前会话临时覆盖密钥。「历史复盘」和「工具直查」均可离线使用。

### 复盘一条历史情绪事件

1. 打开首页「历史复盘」，选择板块、日期和事件类型。可用「银行历史案例」和「光通信近期样本」快速比较有事件与零命中两种情况。
2. 查看有效观测、广泛升温日和同向同步日。展开「实际覆盖与研究来源」确认查询命中了哪一段数据。三行业有 2020–2022 年和 2025 年至 2026 年上半年两个样本段，光通信只有后段。
3. 点击事件首日，检查当日公司广度、剔除头部后的变化、已发生的价格路径以及对照在哪个条件被排除，然后下载 Markdown 复盘笔记。

历史复盘使用已冻结的统计快照。团队其他成员可按[本地研究数据](data/README.md#研究工作台交接)安装六份派生文件。工作台可通过单独的快照运行。旧工具及对话按原说明准备光通信数据。

原来的命令保留给手工安装、排查和其他平台使用。日常双击启动时无需分别执行：

| 命令 | 用途 |
|---|---|
| `python -m uv sync --locked` | 安装或同步锁定依赖。依赖齐备时，`uv run --locked` 可直接使用现有环境。 |
| `python -m uv run --locked emo-agent agent-check` | 在终端单独核对数据哈希、字段与覆盖日期。页面启动时也会核对数据。 |
| `python -m uv run --locked streamlit run src/emo_agent/app.py` | 在终端手动启动本地界面。 |

变更数据根目录时设置 `EMO_AGENT_DATA_ROOT`，指向包含 `configs/`、`docs/` 和 `data/` 的项目根。终端也可直接提问：

```sh
python -m uv run --locked emo-agent agent "分析 2025 年一季度光通信板块的行情与股吧情绪"
```

对话使用 [DeepSeek 原生 Tool Calls](https://api-docs.deepseek.com/guides/tool_calls/) 和官方 API 地址。问题、最近会话和精简后的工具结果会发给 DeepSeek。原始文件、完整时序和详细结果表保存在本地。界面直接从 Python 输出渲染数值、图表、实际样本范围和来源。MVP 中的密钥和对话只用于当前本地会话，请避免把密钥放进问题文本。

示例问题包括“分析 2025 年第一季度光通信板块的行情、市场广度和股吧情绪”“2025 年上半年有哪些日期情绪偏正面但指数下跌”“历史研究是否支持用股吧情绪预测涨跌”。情绪统计截至 2026-06-30，各行情与广度数据源的实际范围显示在侧边栏。

下一轮改进按 [Agent 评估与优化方案](docs/agent_evaluation_plan.md) 建立外部验收基准，再比较不同工作流和数据增量。

### 光通信周报试点

配置本机 DeepSeek 后，可用命令行试用自然语言周报。每题限一个不超过七个自然日的历史区间。附加 `--sentiment` 可以加入核验通过的股吧观察。默认网页入口仍为历史复盘工作台。

```powershell
python -m uv run --locked emo-agent weekly-report "请复盘 2025-07-14 至 2025-07-18 的光通信 931723" --sentiment
```

[周报对照与试点结果](docs/records/2026-11-29-weekly-report-results.md)

## 安装与验证

需要 Python 3.13、Git 和 uv 0.13.7。Windows/macOS/Linux 均从仓库根目录执行；示例不依赖本机绝对路径。

```sh
python -m pip install uv==0.13.7
python -m uv sync --locked
python -m uv run --locked pytest
python -m uv run --locked emo-agent --help
```

克隆仓库后，授权成员按 [data/README.md](data/README.md) 准备本地真实数据和交接包，再检查基础输入：

```sh
python -m uv run --locked emo-agent audit-data
```

报告默认写入 `outputs/audits/data_audit.json`。任务三、任务六的交接资产按各自元数据另行核验。基础测试可以在没有真实数据时独立运行。

具备本地数据时，运行 `python -m uv run --locked python scripts/verify_agent_mvp.py` 核验原工具、越界查询和 Streamlit 离线流程。备齐复盘快照后，加 `--research` 核验同步候选、无覆盖、无命中和选中事件的导出内容。自动化工具调用测试使用模拟接口。

## 历史研究复现

可选重建历史情绪快照（扫描约千万条记录，需要足够内存和时间）：

```sh
python -m uv run --locked python scripts/rebuild_sentiment.py
```

重建结果写入 `data/derived/sentiment_rebuilt/`，原始包和迁入快照不被覆盖。该脚本复现的是既有统计日口径，**不是** 16:00 可用的最终预测特征。构建共同样本：`python -m uv run --locked emo-agent build-dataset`。训练并评估：`python -m uv run --locked emo-agent train-baseline --run-id your_run_id`。实验要求工作区干净；run-id 必须是新名称，避免覆盖已有结果。

已完成的正式实验在 `outputs/baseline_v1/`，四个模型位于 `models/`，逐日概率位于 `test_predictions.csv`。输入数据和模型未上传 GitHub，授权成员取得相同数据后可按以上两条命令复现。

## 项目目录

- `src/emo_agent/`：基础数据检查、标签规则和命令行。
- `tests/`：不依赖真实研究数据的合成样例测试。
- `scripts/`：历史情绪重建工具。
- `docs/`：研究计划、字段字典、协作规范和开发记录。
- `data/`：本地原始数据、迁入快照及后续派生数据，Git 忽略。
- `outputs/`：运行报告、预测、模型及日志，Git 忽略。
- `.github/`：Issue/PR 模板和持续集成。

## 协作

每项任务先建 Issue，使用 `类型/编号-简述` 分支，通过 PR 合并到 `main`。PR 需写验收证据，并使用 `Closes #编号` 关联任务。开发结束更新 `PROGRESS.md` 和 `docs/records/`。AI 工作规则见 [AGENTS.md](AGENTS.md)。

历史研究路线见 [docs/research_plan.md](docs/research_plan.md)，数据说明见 [docs/data_dictionary.md](docs/data_dictionary.md)。情绪统计的历史实际可得时间仍未核实。

模型公式、四模型实际系数与下一步路线见 [docs/model_math.md](docs/model_math.md)。

稳定性实验：`python -m uv run --locked emo-agent analyze-stability --run-id your_new_stability_run`。需要相同的 cutoff_v1 与 baseline_v1，本地输出包含逐季指标、八组模型和贡献分解；详见增益诊断报告。

阶段5已完成情绪表达、时滞、自变量选择及浅层树对照，见[变量选择报告](docs/results/features_v1.md)。命令：`python -m uv run --locked emo-agent analyze-features --run-id your_new_features_run`。当前尚未找到稳定情绪变量或复杂度升级依据。

个股试点：先 `python -m uv run --locked emo-agent build-company-panel`，然后 `python -m uv run --locked emo-agent analyze-company --run-id your_new_company_run`。需要已有cutoff_v1和迁入的stock_daily.csv，数据缺失时先按data/README.md准备并运行build-dataset。已有公司面板目录不覆盖。独立核验：`python -m uv run --locked python scripts/verify_company_pilot.py --run-id your_new_company_run`。
