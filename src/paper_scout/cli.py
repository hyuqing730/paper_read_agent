from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path


def nonnegative(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="paper-scout", description="论文检索与标题摘要筛选；标准输出为 JSON。")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="检查本地依赖和配置，不联网")
    run = commands.add_parser("run", help="创建并执行研究任务")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--refresh-sources", action="store_true")
    run.add_argument("--enrich-limit", type=nonnegative, default=0)
    run.add_argument("--max-new-calls", type=nonnegative, default=0)
    run.add_argument("--output", type=Path)
    resume = commands.add_parser("resume", help="继续运行，按新增调用限额")
    resume.add_argument("--run-id", required=True)
    resume.add_argument("--max-new-calls", type=nonnegative, default=0)
    status = commands.add_parser("status", help="读取运行检查点")
    status.add_argument("--run-id", required=True)
    export = commands.add_parser("export", help="复制该运行已保存的导出快照")
    export.add_argument("--run-id", required=True)
    export.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            from . import workflow
            from .database import get_run, init_db
            from .models import ResearchConfig
            if args.command == "doctor":
                result = workflow.doctor()
            elif args.command == "run":
                import yaml
                config = ResearchConfig.model_validate(yaml.safe_load(args.config.read_text(encoding="utf-8")))
                result = workflow.start_run(config, max_new_calls=args.max_new_calls, refresh_sources=args.refresh_sources,
                                            enrich_limit=args.enrich_limit, output=args.output)
            elif args.command == "resume":
                result = workflow.resume_run(args.run_id, max_new_calls=args.max_new_calls)
            else:
                init_db()
                result = get_run(args.run_id)
                if args.command == "export":
                    import shutil
                    source = Path(result["output"])
                    if not (source / "run.json").exists():
                        raise ValueError("该运行还没有导出快照，请先完成检索和筛选步骤。")
                    if args.output.resolve() != source.resolve():
                        shutil.copytree(source, args.output, dirs_exist_ok=True)
                    result = {"run_id": args.run_id, "output": str(args.output.resolve())}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1 if result.get("status") in {"failed", "screening_failed"} else 0
    except Exception as exc:
        result = {"error": str(exc), "error_type": type(exc).__name__}
        if hasattr(exc, "run_id"):
            result["run_id"] = exc.run_id
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
