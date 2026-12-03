"""Command-line access to the same report and follow-up workflow as Streamlit."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys

from emo_agent.agent.client import create_client, deepseek_settings
from emo_agent.analysis.loader import config_at
from .data import IndustryStore
from .tools import ResearchTools
from .workflow import answer


def run(args):
    root = (args.root or Path(os.getenv("EMO_AGENT_DATA_ROOT", Path.cwd()))).resolve()
    try:
        store = IndustryStore(root)
        if args.inventory:
            print(json.dumps(store.inventory(), ensure_ascii=False, indent=2))
            return 0
        if not args.question:
            raise ValueError("请输入历史研究问题，或使用 --inventory 查看数据。")
        research = ResearchTools(store)
        config = config_at(root)
        key, model = deepseek_settings(root) if args.online else ("", None)
        if args.online and not key:
            print("未配置 DeepSeek 密钥，将在本地生成报告。", file=sys.stderr)
        session = create_client(config, api_key=key) if key else nullcontext(None)
        context = {}
        reports = []
        with session as client:
            for question in (args.question, *args.follow_up):
                report = answer(question, research, context=context, client=client, config=config, model=model)
                reports.append(report)
                context = report["context"]
    except (OSError, ValueError) as exc:
        print(str(exc))
        return 2
    if args.json:
        output = reports[0] if len(reports) == 1 else reports
        print(json.dumps(output, ensure_ascii=False, allow_nan=False, indent=2))
    else:
        for report in reports:
            print(report["markdown"])
    return 2 if any(r["status"] in {"needs_input", "unsupported", "error"} for r in reports) else 0
