"""OOD 完整管线 CLI：一次命令从原始轨迹驱动到各意图终态。

真实环境调试入口（薄封装，不另写执行逻辑）：

.. code-block:: bash

    python -m plan_generation_ood.pipeline_cli \\
        --input_file intent_ood_trajectories.jsonl \\
        --output_dir artifacts/ood_run \\
        --api_key <chat_api_key> \\
        --base_url <OpenAI 兼容接口地址> \\
        --model qwen38-27b-vl \\
        --use_local_runner

不带 ``--use_local_runner`` 时第三段不接真机：价值判断冻结基线计划，
编排器进入 BASELINE_PENDING/NOT_DISPATCHED 语义（用于先调 LLM 链路）。
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from . import OODPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m plan_generation_ood.pipeline_cli",
        description="OOD 完整管线：分诊 → 批跑价值判断 → 逐意图 Agent 编排",
    )
    parser.add_argument("--input_file", required=True, help="路由后的 OOD 意图轨迹 JSONL")
    parser.add_argument("--output_dir", required=True, help="管线产物根目录")
    parser.add_argument("--api_key", default="", help="模型服务 API Key")
    parser.add_argument("--base_url", default="", help="OpenAI 兼容接口地址")
    parser.add_argument("--model", default="qwen38-27b-vl", help="模型名")
    parser.add_argument(
        "--use_local_runner",
        action="store_true",
        help="接真机 LocalDeviceRunner（需要 scripts.* 可导入的环境）",
    )
    parser.add_argument(
        "--runner_root_dir",
        default="",
        help="对方仓库根目录，供 load_config 使用（--use_local_runner 时建议显式传）",
    )
    parser.add_argument(
        "--runner_result_root",
        default="runner_results",
        help="真机产物根目录（默认 ./runner_results/）",
    )
    parser.add_argument(
        "--max_agent_rounds",
        type=int,
        default=12,
        help="单意图 Agent 探索轮数上限（默认 12）",
    )
    parser.add_argument(
        "--max_experiments",
        type=int,
        default=6,
        help="单意图实验预算上限（默认 6）",
    )
    return parser


def _build_runner(args: argparse.Namespace):
    if not args.use_local_runner:
        return None
    from .local_runner import LocalDeviceRunner, ScriptDeviceTaskApi

    task_api = ScriptDeviceTaskApi(root_dir=args.runner_root_dir or None)
    return LocalDeviceRunner(
        result_root=args.runner_result_root,
        task_api=task_api,
    )


def _needs_llm_config(args: argparse.Namespace) -> bool:
    """分诊段零 LLM；只要有意图要跑价值判断或编排就需要客户端配置。"""
    return True


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    runner = _build_runner(args)
    pipeline = OODPipeline(
        output_dir=args.output_dir,
        api_key=args.api_key,
        base_url=args.base_url,
        model=args.model,
        runner=runner,
        execution_authorized=args.use_local_runner,
        max_agent_rounds=args.max_agent_rounds,
    )
    if args.use_local_runner and args.max_experiments != 6:
        from plan_generation_ood import OODExperimentConfig

        pipeline.experiment_config = OODExperimentConfig(max_experiments=args.max_experiments)
    report = pipeline.run(args.input_file)
    payload = report.to_dict()
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    print(
        f"\n意图总数={report.total_intent_count} "
        f"进入编排={report.orchestrable_intent_count} "
        f"报告={Path(args.output_dir) / 'pipeline_report.json'}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
