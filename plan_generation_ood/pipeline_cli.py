"""OOD 完整管线 CLI：一次命令从原始轨迹驱动到各意图终态。

真实环境直接运行（与 debug 脚本同目录时无需参数，密钥从 config.json 读）：

.. code-block:: bash

    python -m plan_generation_ood.pipeline_cli \\
        --input_file intent_ood_trajectories.jsonl \\
        --output_dir generated_plans_ood

等价于依次执行 debug_step1（分诊）→ debug_step2（批跑价值判断+冻结计划）
→ debug_step3（基线下发+固定前置链）→ Phase C（Agent 探索循环），
并全程断点续跑：中断后重跑同一条命令即从断点继续。

常用参数：
    --api_key/--base_url   不传时按 --config_path 指定的 config.json 读取
    --use_local_runner     接真机（需要 scripts.* 可导入的部署环境）
    --max_intents N        只处理候选数最多的前 N 个意图（0=全部）
    --skip_dispatch        不下发真机，只消费已落盘的基线结果（调 LLM 链路）
    --reset_intent_dirs    运行前删除各意图的 recovery 目录（会重跑真机！）
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from . import OODPipeline


DEFAULT_CONFIG_PATH = "config.json"
DEFAULT_BASE_URL = "http://mlops.huawei.com/mlops-service/api/v2/agentService/v1"
DEFAULT_MODEL = "qwen38-27b-vl"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m plan_generation_ood.pipeline_cli",
        description=(
            "OOD 完整管线：分诊 → 批跑价值判断 → 基线下发 → 固定前置链 → Agent 探索"
        ),
    )
    parser.add_argument("--input_file", required=True, help="路由后的 OOD 意图轨迹 JSONL")
    parser.add_argument("--output_dir", required=True, help="管线产物根目录")
    # ---- 模型配置（缺省从 config.json 读） ----
    parser.add_argument("--api_key", default="", help="模型服务 API Key（缺省读 config.json）")
    parser.add_argument("--base_url", default="", help="OpenAI 兼容接口地址")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"模型名（默认 {DEFAULT_MODEL}）")
    parser.add_argument(
        "--config_path",
        default=DEFAULT_CONFIG_PATH,
        help=f"chat_api_key 配置文件路径（默认 {DEFAULT_CONFIG_PATH}）",
    )
    # ---- 真机 ----
    parser.add_argument(
        "--use_local_runner",
        action="store_true",
        help="接真机 LocalDeviceRunner（需要 scripts.* 可导入的环境）",
    )
    parser.add_argument(
        "--runner_result_root",
        default="",
        help="真机产物根目录（默认 <output_dir>/recovery/<intent>/runner_results）",
    )
    # ---- debug 脚本对齐的调试开关 ----
    parser.add_argument(
        "--max_intents",
        type=int,
        default=0,
        help="最多编排多少个 EXPLORABLE 意图（0=全部；与 debug step2 LIMIT 一致）",
    )
    parser.add_argument(
        "--min_candidates",
        type=int,
        default=1,
        help="只处理候选轨迹数不低于该值的意图（与 debug step2 MIN_CANDIDATES 一致）",
    )
    parser.add_argument(
        "--max_agent_rounds",
        type=int,
        default=12,
        help="单意图 Agent 探索轮数上限（默认 12）",
    )
    parser.add_argument(
        "--skip_dispatch",
        action="store_true",
        help="跳过真机下发，只消费已落盘的基线结果（与 debug step3 SKIP_DISPATCH 一致）",
    )
    parser.add_argument(
        "--reset_intent_dirs",
        action="store_true",
        help="运行前删除各意图的 recovery 目录，从零重跑（会重跑真机，慎用）",
    )
    return parser


def load_api_key(args: argparse.Namespace) -> str:
    if args.api_key:
        return args.api_key.strip()
    config_path = Path(args.config_path)
    if not config_path.is_file():
        raise SystemExit(
            f"缺少配置文件: {config_path}；请提供 --api_key 或 --config_path"
        )
    data = json.loads(config_path.read_text(encoding="utf-8"))
    key = data.get("chat_api_key")
    if not isinstance(key, str) or not key.strip():
        raise SystemExit(f"{config_path} 缺少 chat_api_key")
    return key.strip()


def _build_runner(args: argparse.Namespace):
    """真机 Runner：result_root 缺省挂在 output_dir 下，产物集中管理。"""
    if not args.use_local_runner:
        return None
    from .runner.local_runner import LocalDeviceRunner, ScriptDeviceTaskApi

    result_root = args.runner_result_root or (
        Path(args.output_dir) / "recovery" / "_shared_runner_results"
    )
    return LocalDeviceRunner(
        result_root=result_root,
        task_api=ScriptDeviceTaskApi(),
    )


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    api_key = load_api_key(args)
    base_url = args.base_url or DEFAULT_BASE_URL
    runner = _build_runner(args)

    pipeline = OODPipeline(
        output_dir=args.output_dir,
        api_key=api_key,
        base_url=base_url,
        model=args.model,
        runner=runner,
        execution_authorized=args.use_local_runner,
        max_agent_rounds=args.max_agent_rounds,
        max_intents=args.max_intents,
        min_candidates=args.min_candidates,
        skip_dispatch=args.skip_dispatch,
        reset_intent_dirs=args.reset_intent_dirs,
    )
    report = pipeline.run(args.input_file)
    payload = report.to_dict()
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    print(
        f"\n意图总数={report.total_intent_count} "
        f"进入编排={report.orchestrable_intent_count} "
        f"终态分布={payload['final_state_counts']} "
        f"报告={Path(args.output_dir) / 'pipeline_report.json'}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
