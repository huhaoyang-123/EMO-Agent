# 2026-11-29 简化启动与可量化改进方案

[Issue #22](https://github.com/huhaoyang-123/EMO-Agent/issues/22)，分支 `feat/22-one-click-agent`。基线是已合并规范及 MVP 的主线提交 `7e14a25`。发布状态见 Issue 关联的 PR。

- 新增 Windows 双击入口 `Start EMO-Agent.cmd`，从文件自身目录启动。入口选择 Python 3.13，按需准备 uv 并使用锁文件启动本机 Streamlit。页面已有数据审计，因此入口复用该检查。
- 新增空模板 `.env.example`，在本机仓库创建受 Git 忽略的 `.env`。界面和 CLI 读取本地密钥及模型配置，并保留已有环境变量优先规则和界面临时覆盖。没有从聊天转存密钥。
- 记录当前 MVP 的证据摘要限制、DeepSeek 接口可行性与受控对照方案。见 `docs/agent_evaluation_plan.md`。本轮不实施联网、跨工具重构、多 Agent 或基准实验。
- 第一次从仓库外调用 Windows 入口时，Streamlit 首次运行弹出邮箱提示并退出。入口关闭该提示后重新验证，服务监听 `127.0.0.1:8501`，健康端点返回 `ok`。
- 锁定安装和 92 项 pytest 通过（6 条既有警告）；`verify_agent_mvp.py` 的真实数据和离线界面验收通过。以假凭据核查 `.env` 读取、覆盖规则和官方端点参数。未执行真实 DeepSeek 鉴权请求、未安装或实际使用外部数据工具。工作树无真实数据与模型提交。

下一步冻结任务与独立参考答案，量出当前 MVP 基线，再在同一组问题上评价提示和证据编排的候选版本。
