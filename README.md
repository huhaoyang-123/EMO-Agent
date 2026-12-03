# EMO Agent

EMO-Agent 是面向光通信、汽车、家用电器、银行的本地行业金融研究与分析 Agent。输入历史区间和研究问题即可生成复盘，继续追问关键交易日、公司表现、股吧讨论或行业差异。Python 负责计算和引用。本地无需密钥运行，DeepSeek 可选，用于排列报告重点。

## 当前入口

**Windows 可双击仓库根目录的 `Start EMO-Agent.cmd`。** 首次启动按锁定环境配置依赖，缺少本地 `.env` 时创建空模板。保留启动窗口，浏览器入口为 [本机界面](http://127.0.0.1:8501)。也可在仓库根目录启动。

```powershell
python -m uv sync --locked
python -m uv run --locked streamlit run src/emo_agent/app.py
```

页面默认使用同一套四行业复盘。自然语言和按行业、日期复盘共用报告执行逻辑。报告依据可展开逐项查看，支持 Markdown 和带结构化证据的 JSON 下载。可选 DeepSeek 设置读取项目 `.env`（`DEEPSEEK_API_KEY`、`DEEPSEEK_MODEL`），进程环境优先。联网规划只发送本次问题和可选栏目，行情、研究证据和会话历史保留在本机。

```powershell
python -m uv run --locked emo-agent research "复盘汽车 2025-07-14 至 2025-07-18" --follow-up "那天哪些公司的等权贡献最高？列前3家"
python -m uv run --locked emo-agent research "比较四行业 2025 年第三季度" --json
python -m uv run --locked emo-agent research "请预测银行未来 5 日涨跌概率"
python -m uv run --locked emo-agent research --inventory
```

CLI 加 `--online` 可使用已经在本机配置的 DeepSeek。指定其他数据根可设置 `EMO_AGENT_DATA_ROOT`，目录须含 `configs/`、`docs/` 及获授权的本地快照。原 `agent`、`agent-tool`、`agent-check` 继续供光通信 MVP 兼容检查使用。

## 口径与覆盖

- 行业横比按共同日期复合历史在池沪深 A 股公司等权日收益。光通信官方指数 931723 独立展示，宽基使用中证全指 000985。等权成分贡献可复算，官方指数的成分贡献缺少历史权重。
- 四行业共用 2026-06-30 截止日。共同的历史成员行情与股吧观察从 2023-10-31 开始，共 645 个交易日。汽车、家电、银行另外保留 2019–2023 的历史公司面板，已补入 2023 年断档。光通信发布前可查 931723 回算，历史等权公司的数据从发布日开始；中证全指 000985 自 2019 年起连续覆盖至共同截止日。[数据覆盖验收](docs/records/2026-12-03-research-data-coverage.md)
- CNRDS GUBA 的首次真实可得时间和修订记录未核实。报告中的情绪、注意力和异常用于描述历史。预测入口只核查资格，当前没有可发布的模型预测，报告可返回待验证的因子方案。
- 统一设计及验收以[设计文档](docs/EMO-Agent_统一行业金融研究Agent_设计文档.md)为准。相关历史结论见[研究证据库](docs/research_evidence_v1.json)和[项目进度](PROGRESS.md)。

## 安装与验证

项目要求 Python 3.13、Git 和 uv 0.13.7。获得授权的数据按 [data/README.md](data/README.md) 准备。新入口的文件和 SHA-256 在 [行业注册表](configs/industries_v1.json) 中登记。没有本地快照时可用合成测试；研究依据仍可查阅，前提是相应来源随检出可定位。

```powershell
python -m uv sync --locked
python -m uv run --locked pytest
python -m uv run --locked emo-agent audit-data --read-only
python -m uv run --locked python scripts/verify_unified_research.py --run-id fresh_validation_id
```

验收脚本用独立价格和成员键复算四份样例及共同日期，核对离线页面、追问和开发题自动契约。结果写到新目录 `outputs/<run-id>/`，要求新运行编号。加 `--online` 才会实际调用 DeepSeek。可另用 `scripts/verify_agent_mvp.py` 回归旧光通信工具和页面。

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
