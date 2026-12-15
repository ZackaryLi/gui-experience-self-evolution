import os
import random
import re
import json
import copy
import asyncio
import time
import numpy as np
from dataclasses import dataclass
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
from pathlib import Path

from openai import OpenAI
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import pairwise_distances_argmin_min
from tqdm import tqdm
from tqdm.asyncio import tqdm_asyncio

from .log import log
from .llm import LLMAgent

from .prompt import (
    build_candidate_golden_path_prompt,
    build_golden_path_prompt,
    build_redundant_prompt,
    build_patch_plan_prompt,
    build_from_scratch_plan_prompt,
    build_plan_diff_prompt,
    build_baseline_plan_selection_prompt,
    build_confidence_review_prompt
)

from .schemas import (
    TrajectoryRecord,
    TrajectoryStep,
    IntentGroup,
    GoldenPathPattern,
    RedundantPattern,
    PlanPhase,
    EfficientPlan
)

from .confidence import (
    ConfidenceConfig,
    compute_stat_score,
    fuse_confidence,
    Calibrator,
    NoopCalibrator,
)

from .path_quantification import (
    extract_task_status,
    compute_path_type_quantification,
    compute_path_margins,
    canonical_type_id,
    resolve_chosen_type_id,
    format_quantification_table,
)

from esi.trajectory_routing_pipeline.pipeline import TrajectoryRoutingPipeline

MAX_LLM_CONCURRENCY = 6
MLOPS_MODEL = "qwen38-27b-vl"
MAX_EMBEDDING_CONCURRENCY = 20
MAX_INPUT_SIZE = 25


@dataclass(frozen=True)
class LLMTokenUsage:
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    usage_available: bool = False

    @classmethod
    def from_dict(cls, usage: Optional[Dict[str, Any]]) -> "LLMTokenUsage":
        if not isinstance(usage, dict):
            return cls()

        def normalize(value: Any) -> Optional[int]:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                return None
            return value

        prompt_tokens = normalize(usage.get("prompt_tokens"))
        completion_tokens = normalize(usage.get("completion_tokens"))
        total_tokens = normalize(usage.get("total_tokens"))
        if prompt_tokens is None and total_tokens is not None and completion_tokens is not None:
            prompt_tokens = max(0, total_tokens - completion_tokens)

        return cls(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            usage_available=any(
                value is not None for value in (prompt_tokens, completion_tokens, total_tokens)
            ),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "usage_available": self.usage_available,
        }


@dataclass(frozen=True)
class LLMCallResult:
    content: Optional[str]
    usage: LLMTokenUsage
    stage: str
    task_cls: str = ""
    app: str = ""
    intent: str = ""
    stage_attempt: int = 1


class PlanGenerationError(Exception):
    """意图组 Plan 生成失败（重试耗尽或产物无效），不写入结果文件。"""
    pass


with open("config.json", "r", encoding="utf-8") as f:
    config = json.load(f)
    EMBEDDING_TOKEN = config["embedding_api_key"]
    CHAT_TOKEN = config["chat_api_key"]


def sanitize_filename(name: str) -> str:
    name = str(name).strip()
    name = re.sub(r'[\\/:*?"<>|]+', "_", name)
    name = re.sub(r"\s+", "_", name)
    return name[:180] if len(name) > 180 else name

def semantic_diversity_sampling(
        trajectories: List[Dict[str, Any]],
        target_samples: int,
        instruction_key: str = "instruction",
        random_state: int = 42,
        batch_size: int = 64,
        embedding_token: str = "",
) -> List[Dict[str, Any]]:
    # ---------------- 阶段 1: 前置鲁棒性校验 ----------------
    if not trajectories or target_samples <= 0:
        return []

    total_count = len(trajectories)
    # 如果现有样本量本身就不多于目标数，直接全部返回
    if total_count <= target_samples:
        return list(trajectories)

    # ---------------- 阶段 2: 数据清洗与索引对齐 ----------------
    valid_indices = []
    texts_to_embed = []
    empty_indices = []

    for idx, item in enumerate(trajectories):
        inst = item.get(instruction_key)
        # 校验字段是否存在且非空字符串
        if isinstance(inst, str) and inst.strip():
            valid_indices.append(idx)
            texts_to_embed.append(inst.strip())
        else:
            empty_indices.append(idx)

    # 脏数据兜底：若所有文本均无效，直接随机采样
    if not valid_indices:
        chosen_indices = np.random.RandomState(random_state).choice(
            total_count, size=target_samples, replace=False
        )
        return [trajectories[i] for i in chosen_indices]

    # 若有效文本总量小于等于目标采样数，优先保留所有有效数据，剩余名额补充空数据
    if len(valid_indices) <= target_samples:
        needed_more = target_samples - len(valid_indices)
        additional_indices = empty_indices[:needed_more]
        selected_indices = valid_indices + additional_indices
        return [trajectories[i] for i in selected_indices]

    # ---------------- 阶段 3: 获取 Embedding 向量 ----------------
    # 请确保全局已定义 EMBEDDING_API_KEY，或在此处作为参数传入
    client = OpenAI(
        api_key=embedding_token,
        base_url="http://mlops.huawei.com/mlops-service/api/v2/agentService/v1"
    )

    all_embeddings = []

    # 增加 tqdm 进度条与分批处理
    for i in tqdm(range(0, len(texts_to_embed), batch_size), desc="Generating Embeddings"):
        batch_texts = texts_to_embed[i: i + batch_size]

        response = client.embeddings.create(
            input=batch_texts,
            model="bge-m3"
        )

        # 提取真正的 embedding 向量列表，并追加到总列表中
        batch_embeddings = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embeddings)

    # 将嵌套列表转为 numpy 数组，供聚类算法使用
    embeddings = np.array(all_embeddings, dtype=np.float32)

    if len(embeddings) != len(texts_to_embed):
        raise ValueError("Embedding 函数返回的向量数量与输入文本数量不一致")

    # ---------------- 阶段 4: 聚类与中心代表点提取 ----------------
    # 确定实际聚类簇数（不得大于唯一有效样本数）
    k = min(target_samples, len(valid_indices))

    # 使用 MiniBatchKMeans，兼顾速度与内存消耗
    kmeans = MiniBatchKMeans(
        n_clusters=k,
        random_state=random_state,
        batch_size=min(1024, len(embeddings)),
        n_init=3
    )
    kmeans.fit(embeddings)
    cluster_centers = kmeans.cluster_centers_

    # 为每个聚类中心找到距离最近的样本点索引（基于欧氏距离最近邻）
    closest_indices, _ = pairwise_distances_argmin_min(cluster_centers, embeddings)

    # 去重处理（避免极少数情况下两个中心最近点为同一个样本）
    selected_internal_indices = list(dict.fromkeys(closest_indices))

    # 如果去重后不足目标数，从剩余点中按距离补齐
    if len(selected_internal_indices) < target_samples:
        remaining_indices = list(set(range(len(embeddings))) - set(selected_internal_indices))
        # 补齐所需数量
        shortage = target_samples - len(selected_internal_indices)
        selected_internal_indices.extend(remaining_indices[:shortage])

    # ---------------- 阶段 5: 还原到原轨迹数据 ----------------
    final_trajectories = [
        trajectories[valid_indices[internal_idx]]
        for internal_idx in selected_internal_indices
    ]

    return final_trajectories


def random_sampling(
        trajectories: List[TrajectoryRecord],
        target_samples: int,
        random_state: int = 42
) -> List[TrajectoryRecord]:

    # 1. 前置校验：如果输入为空或目标数为 0，直接返回空列表
    if not trajectories or target_samples <= 0:
        return []

    # 2. 数量校验：如果总数据量不足或刚好等于目标数，直接返回原始数据的副本
    if len(trajectories) <= target_samples:
        return trajectories

    # 3. 设定随机种子（如果需要固定结果的话）
    if random_state is not None:
        random.seed(random_state)

    # 4. 执行无放回随机采样 (random.sample)
    return random.sample(trajectories, target_samples)

class PlanGenerationPipeline:
    def __init__(
            self,
            output_dir: str,
            max_retries: int = 4,
            confidence_config: Optional[ConfidenceConfig] = None,
            calibrator: Optional[Calibrator] = None
    ):
        self.out_dir = Path(output_dir)
        self.work_dir = Path("")
        self.log_dir = self.out_dir / "logs"
        self.max_retries = max_retries
        self.max_input_size = MAX_INPUT_SIZE

        self.llm = LLMAgent(
            api_token=CHAT_TOKEN,
            model=MLOPS_MODEL,
            api_url="http://mlops.huawei.com/mlops-service/api/v2/agentService/v1/chat/completions",
            max_concurrent=MAX_LLM_CONCURRENCY
        )

        self.sampling_method = random_sampling
        self.token_usage_report: Optional[Dict[str, Any]] = None
        self._llm_call_records: List[LLMCallResult] = []

        # 置信度计算配置与校准器
        self.confidence_config = confidence_config or ConfidenceConfig()
        self.calibrator = calibrator or NoopCalibrator()

    def update_work_dir(self, task_cls: str, app: str):
        self.work_dir = self.out_dir / f"{task_cls}-{app}"
        self.log_dir = self.work_dir / "logs"

    def _scenario_work_dir(self, task_cls: str, app: str) -> Path:
        """场景目录完全由 task_cls/app 派生，不依赖实例状态，保证跨场景并发时各意图组写到正确目录"""
        return self.out_dir / f"{task_cls}-{app}"

    def _intent_log_file(self, task_cls: str, app: str, intent: str) -> Path:
        return self._scenario_work_dir(task_cls, app) / "logs" / f"{task_cls}-{app}-{intent}.log"

    # =========================
    # 工具函数 (Static / Class Methods)
    # =========================
    @staticmethod
    def load_json(file_path: str) -> Any:
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            with open(file_path, "r", encoding="utf-8") as f:
                return [json.loads(line) for line in f.readlines()]

    async def _file_writer_task(self, queue: asyncio.Queue):
        while True:
            item = await queue.get()
            # 接收到停止信号，退出循环
            if item is None:
                queue.task_done()
                break

            data, file_name, log_file = item
            try:
                valid, invalid_reason = self._validate_plan_payload(data)
                if not valid:
                    log(f"拒绝写入无效结果: {file_name} | 原因: {invalid_reason}", log_file)
                    continue
                os.makedirs(os.path.dirname(file_name), exist_ok=True)
                with open(file_name, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=2)
            except Exception as e:
                log(f"生成经验保存错误: {e}", log_file)
            finally:
                queue.task_done()

    @classmethod
    def dataclass_to_dict(cls, obj) -> Dict[str, Any]:
        if hasattr(obj, '__dataclass_fields__'):
            result = {}
            for field_name in obj.__dataclass_fields__:
                value = getattr(obj, field_name)
                if isinstance(value, list):
                    result[field_name] = [
                        cls.dataclass_to_dict(v) if hasattr(v, '__dataclass_fields__') else v
                        for v in value
                    ]
                elif hasattr(value, '__dataclass_fields__'):
                    result[field_name] = cls.dataclass_to_dict(value)
                else:
                    result[field_name] = value
            return result
        return obj

    @staticmethod
    def extract_json_from_text(text: str) -> Optional[Dict[str, Any]]:
        if not text:
            return None
        text = text.strip()
        text = re.sub(r"^```json\s*", "", text)
        text = re.sub(r"^```\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

        try:
            return json.loads(text)
        except Exception:
            pass

        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except Exception:
                return None
        return None

    # mapped_actions 强制格式: "页面（执行动作）"，中文括号包裹动作
    ACTION_FORMAT_RE = re.compile(r"^.+（.+）$")

    @classmethod
    def _validate_plan_parsed(cls, parsed: Optional[Dict[str, Any]]) -> List[str]:
        """校验 plan 生成的 LLM 输出结构，返回违规项列表（空列表 = 通过）"""
        if not parsed:
            return ["输出为空或无法解析为合法 JSON"]
        phases = parsed.get("execution_plan")
        if not phases:
            return ["execution_plan 为空"]

        errors = []
        for p_idx, phase in enumerate(phases, start=1):
            actions = phase.get("mapped_actions") or []
            if not actions:
                errors.append(f"阶段{p_idx}的 mapped_actions 为空")
                continue
            for a_idx, action in enumerate(actions, start=1):
                action = str(action)
                if "->" in action:
                    errors.append(
                        f"阶段{p_idx}动作{a_idx}内部含 '->'，必须拆分为列表中的独立元素: {action[:60]}"
                    )
                elif not cls.ACTION_FORMAT_RE.match(action):
                    errors.append(
                        f"阶段{p_idx}动作{a_idx}不符合 '页面（执行动作）' 格式: {action[:60]}"
                    )
        return errors

    @classmethod
    def _validate_plan_payload(cls, payload: Any) -> Tuple[bool, str]:
        """校验最终 Plan 产物是否有效（生成、缓存、索引、导出共用）。

        payload 支持三种形态：
        - EfficientPlan 实例
        - 落盘的 group_result dict（含 generated_plans）
        - 已序列化的 generated_plans dict
        返回 (是否有效, 失败原因)；失败原因为空字符串表示通过。
        """
        if hasattr(payload, "__dataclass_fields__"):
            plan = cls.dataclass_to_dict(payload)
        elif isinstance(payload, dict) and "generated_plans" in payload:
            plan = payload.get("generated_plans")
        else:
            plan = payload

        if not isinstance(plan, dict):
            return False, "generated_plans 为空或不是 dict"
        if not plan.get("app") or not plan.get("intent"):
            return False, "app/intent 为空"

        phases = plan.get("execution_plan")
        if not isinstance(phases, list) or not phases:
            return False, "execution_plan 为空"

        for p_idx, phase in enumerate(phases, start=1):
            if not isinstance(phase, dict):
                return False, f"阶段{p_idx}不是 dict"
            actions = phase.get("mapped_actions")
            if not isinstance(actions, list) or not actions:
                return False, f"阶段{p_idx}的 mapped_actions 为空"
            for a_idx, action in enumerate(actions, start=1):
                action = str(action)
                if "->" in action:
                    return False, f"阶段{p_idx}动作{a_idx}内部含 '->'"
                if not cls.ACTION_FORMAT_RE.match(action):
                    return False, f"阶段{p_idx}动作{a_idx}不符合 '页面（执行动作）' 格式"
        return True, ""

    def _log_llm_stage_stats(
            self,
            *,
            stage: str,
            task_cls: str,
            app: str,
            intent: str,
            stage_attempt: int,
            duration_seconds: float,
            usage: LLMTokenUsage,
            response_received: bool,
            error_type: Optional[str] = None,
    ):
        log_file = (
            self._intent_log_file(task_cls, app, intent)
            if task_cls and app and intent
            else self.out_dir / "pipeline.log"
        )

        def format_tokens(value: Optional[int]) -> str:
            return str(value) if value is not None else "NA"

        fields = [
            f"stage={stage}",
            f"task_cls={task_cls}",
            f"app={app}",
            f"intent={intent}",
            f"attempt={stage_attempt}",
            f"duration_seconds={duration_seconds:.3f}",
            f"prompt_tokens={format_tokens(usage.prompt_tokens)}",
            f"completion_tokens={format_tokens(usage.completion_tokens)}",
            f"total_tokens={format_tokens(usage.total_tokens)}",
            f"response_received={response_received}",
            f"usage_available={usage.usage_available}",
        ]
        if error_type:
            fields.append(f"error_type={error_type}")
        log("[LLM阶段统计] " + " | ".join(fields), log_file)

    async def _ainvoke_llm(
            self,
            prompt: str,
            *,
            stage: str,
            count_usage: bool = False,
            temperature: Optional[float] = None,
            task_cls: str = "",
            app: str = "",
            intent: str = "",
            stage_attempt: int = 1,
    ) -> LLMCallResult:
        started_at = time.perf_counter()
        try:
            raw_response = await self.llm.ainvoke(
                prompt,
                temperature=temperature,
                count_usage=count_usage,
            )
        except Exception as e:
            if count_usage:
                self._log_llm_stage_stats(
                    stage=stage,
                    task_cls=task_cls,
                    app=app,
                    intent=intent,
                    stage_attempt=stage_attempt,
                    duration_seconds=time.perf_counter() - started_at,
                    usage=LLMTokenUsage(),
                    response_received=False,
                    error_type=type(e).__name__,
                )
            raise

        if isinstance(raw_response, tuple):
            content, raw_usage = raw_response
        else:
            content, raw_usage = raw_response, None

        result = LLMCallResult(
            content=content,
            usage=LLMTokenUsage.from_dict(raw_usage),
            stage=stage,
            task_cls=task_cls,
            app=app,
            intent=intent,
            stage_attempt=stage_attempt,
        )
        if count_usage:
            self._llm_call_records.append(result)
            self._log_llm_stage_stats(
                stage=stage,
                task_cls=task_cls,
                app=app,
                intent=intent,
                stage_attempt=stage_attempt,
                duration_seconds=time.perf_counter() - started_at,
                usage=result.usage,
                response_received=result.content is not None,
            )
        return result

    @staticmethod
    def _accumulate_token_usage(
            target: Dict[str, Any],
            source: Optional[Dict[str, Any]] | LLMTokenUsage,
    ):
        """将一次 LLM 调用的 token 用量累加进目标统计（值为 int，缺失/None 按 0 处理）"""
        if isinstance(source, LLMTokenUsage):
            source = source.to_dict()
        if not source:
            return
        for key in ("prompt_tokens", "total_tokens", "completion_tokens"):
            target[key] = target.get(key, 0) + (source.get(key) or 0)

    @staticmethod
    def _empty_token_usage() -> Dict[str, int]:
        return {"prompt_tokens": 0, "total_tokens": 0, "completion_tokens": 0}

    @staticmethod
    def _count_part_for_stage(stage: str) -> str:
        if stage in {
            "candidate_golden_path",
            "baseline_plan_selection",
            "golden_path_merge",
            "redundancy_analysis",
        }:
            return "intent group analysis"
        if stage in {"plan_generation", "plan_diff_review", "confidence_review"}:
            return "plan generation"
        return stage

    def _get_llm_calls(
            self,
            task_cls: str,
            app: str,
            intent: str,
            stage: Optional[str] = None,
    ) -> List[LLMCallResult]:
        return [
            call for call in self._llm_call_records
            if call.task_cls == task_cls
            and call.app == app
            and call.intent == intent
            and (stage is None or call.stage == stage)
        ]

    def _get_llm_usage_records(
            self,
            task_cls: str,
            app: str,
            intent: str,
            stage: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        records = []
        for call in self._get_llm_calls(task_cls, app, intent, stage):
            usage = call.usage.to_dict()
            usage["count_part"] = self._count_part_for_stage(call.stage)
            records.append(usage)
        return records

    @staticmethod
    def _empty_call_stats() -> Dict[str, int]:
        return {
            "total_calls": 0,
            "successful_calls": 0,
            "failed_calls": 0,
            "missing_usage_calls": 0,
        }

    @classmethod
    def _empty_stage_usage(cls) -> Dict[str, int]:
        return {
            **cls._empty_token_usage(),
            "call_count": 0,
            "successful_calls": 0,
            "failed_calls": 0,
            "missing_usage_calls": 0,
        }

    @classmethod
    def _summarize_llm_calls(
            cls,
            calls: Optional[List[LLMCallResult]],
    ) -> Tuple[Dict[str, int], Dict[str, Dict[str, int]], List[Dict[str, Any]]]:
        call_stats = cls._empty_call_stats()
        by_stage: Dict[str, Dict[str, int]] = {}
        call_records = []

        for call in calls or []:
            response_received = call.content is not None
            call_stats["total_calls"] += 1
            status_key = "successful_calls" if response_received else "failed_calls"
            call_stats[status_key] += 1
            if not call.usage.usage_available:
                call_stats["missing_usage_calls"] += 1

            stage_usage = by_stage.setdefault(call.stage, cls._empty_stage_usage())
            cls._accumulate_token_usage(stage_usage, call.usage)
            stage_usage["call_count"] += 1
            stage_usage[status_key] += 1
            if not call.usage.usage_available:
                stage_usage["missing_usage_calls"] += 1

            call_records.append({
                "stage": call.stage,
                "stage_attempt": call.stage_attempt,
                "response_received": response_received,
                "token_usage": call.usage.to_dict(),
            })

        return call_stats, by_stage, call_records

    @classmethod
    def _summarize_token_usage_records(
            cls,
            records: Optional[List[Dict[str, Any]]],
    ) -> Tuple[Dict[str, int], Dict[str, Dict[str, int]]]:
        total = cls._empty_token_usage()
        by_part: Dict[str, Dict[str, int]] = {}
        for record in records or []:
            part = record.get("count_part", "unknown")
            part_usage = by_part.setdefault(part, cls._empty_token_usage())
            cls._accumulate_token_usage(total, record)
            cls._accumulate_token_usage(part_usage, record)
        return total, by_part

    @classmethod
    def _build_intent_usage_record(
            cls,
            task_cls: str,
            app: str,
            intent: str,
            result_status: str,
            records: Optional[List[Dict[str, Any]]] = None,
            error_type: Optional[str] = None,
            calls: Optional[List[LLMCallResult]] = None,
    ) -> Dict[str, Any]:
        total, by_part = cls._summarize_token_usage_records(records)
        call_stats, by_stage, call_records = cls._summarize_llm_calls(calls)
        result = {
            "task_cls": task_cls,
            "app": app,
            "intent": intent,
            "result_status": result_status,
            "token_usage": total,
            "by_part": by_part,
            "by_stage": by_stage,
            "call_stats": call_stats,
            "call_records": call_records,
        }
        if error_type:
            result["error_type"] = error_type
        return result

    @staticmethod
    def _intent_usage_key(record: Dict[str, Any]) -> str:
        return f"{record['task_cls']}:{record['app']}:{record['intent']}"

    @classmethod
    def _build_token_usage_report(
            cls,
            started_at: str,
            intent_records: List[Dict[str, Any]],
            status: str,
            error_type: Optional[str] = None,
            workflow: str = "plan_generation",
    ) -> Dict[str, Any]:
        total = cls._empty_token_usage()
        by_part: Dict[str, Dict[str, int]] = {}
        by_stage: Dict[str, Dict[str, int]] = {}
        call_stats = cls._empty_call_stats()
        intent_counts = {"succeeded": 0, "failed": 0, "cached": 0}
        by_intent = {}

        for record in intent_records:
            result_status = record["result_status"]
            count_key = {"success": "succeeded", "cache": "cached"}.get(result_status, result_status)
            if count_key in intent_counts:
                intent_counts[count_key] += 1

            cls._accumulate_token_usage(total, record["token_usage"])
            for part, usage in record["by_part"].items():
                part_total = by_part.setdefault(part, cls._empty_token_usage())
                cls._accumulate_token_usage(part_total, usage)
            for stage, usage in record["by_stage"].items():
                stage_total = by_stage.setdefault(stage, cls._empty_stage_usage())
                cls._accumulate_token_usage(stage_total, usage)
                for key in ("call_count", "successful_calls", "failed_calls", "missing_usage_calls"):
                    stage_total[key] += usage[key]
            for key in call_stats:
                call_stats[key] += record["call_stats"][key]
            by_intent[cls._intent_usage_key(record)] = record

        report = {
            "report_version": 2,
            "workflow": workflow,
            "started_at": started_at,
            "finished_at": datetime.now().isoformat(),
            "status": status,
            "token_usage_complete": call_stats["missing_usage_calls"] == 0,
            "token_usage": {
                "all_stages_total": total,
                "by_part": by_part,
                "by_stage": by_stage,
                "by_intent": by_intent,
            },
            "calls": {
                **call_stats,
                "successful_call_definition": "content_returned",
                "length_truncated_calls": None,
                "truncation_tracking_available": False,
            },
            "intents": intent_counts,
        }
        if error_type:
            report["error_type"] = error_type
        return report

    def _write_token_usage_report(self, filename: str = "perf_and_token_report.json"):
        if self.token_usage_report is None:
            return
        report_file = self.out_dir / filename
        temp_file = self.out_dir / f"{filename}.tmp"
        try:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            with open(temp_file, "w", encoding="utf-8") as f:
                json.dump(self.token_usage_report, f, ensure_ascii=False, indent=2)
            os.replace(temp_file, report_file)
        except Exception as e:
            try:
                temp_file.unlink(missing_ok=True)
            except OSError:
                pass
            log(f"Token 统计报告写入失败: {type(e).__name__}: {e}", self.out_dir / "pipeline.log")

    # =========================
    # 1. 数据加载与解析 (CPU 密集型，保持同步)
    # =========================
    def parse_trajectory(self, raw_data: Dict[str, Any], trajectory_id: str) -> TrajectoryRecord:
        steps = []
        for key, value in raw_data.items():
            if not key.startswith("step"):
                continue
            try:
                step_num = int(key.replace("step", ""))
            except ValueError:
                continue

            if isinstance(value, dict):
                step = TrajectoryStep(
                    step_num=step_num,
                    manager_action=value.get("manager_action", ""),
                    thought=value.get("thought", ""),
                    action=value.get("action", ""),
                    role=value.get("role", "")
                )
                steps.append(step)

        steps.sort(key=lambda x: x.step_num)

        return TrajectoryRecord(
            trajectory_id=trajectory_id,
            task_cls=sanitize_filename(raw_data.get("category", {}).get("category")),
            app=raw_data.get("app", ""),
            instruction=raw_data.get("instruction", ""),
            intent_name=sanitize_filename(raw_data.get("intent_cluster_name", "") or raw_data.get("cluster_name", "")),
            steps=steps,
            # Verdict 接入（P0-1）：路由意图级再分流可能把部分成功意图的失败轨迹一并送入 IND，
            # 从 verdict.completion_status 提取真实状态；字段缺失时回退 success（兼容旧输入文件）
            task_status=extract_task_status(raw_data),
            raw_data=raw_data,
            raw_plan=raw_data.get("plan", ""),
        )

    def group_by_intent(self, trajectories: List[TrajectoryRecord]) -> List[IntentGroup]:
        intent_groups: Dict[str, List[TrajectoryRecord]] = defaultdict(list)
        for traj in trajectories:
            task = traj.task_cls if traj.task_cls else "None"
            app = traj.app if traj.app else "None"
            if traj.intent_name:
                intent_groups[
                    f"{task.replace('-', '')}-{app.replace('-', '')}-{traj.intent_name.replace('-', '')}"
                ].append(traj)

        groups = []
        for intent_name, trajs in intent_groups.items():
            intent = intent_name.split("-")[2]
            app = intent_name.split("-")[1]
            task_cls = intent_name.split("-")[0]
            groups.append(IntentGroup(task_cls=task_cls, app=app, intent_name=intent, trajectories=trajs))
        return groups

    def filter_intent_groups(
            self,
            groups: List[IntentGroup],
            min_trajectories: int = 3,
            sample_ratio: float = 0.85
    ) -> List[IntentGroup]:

        processed_groups = []

        for group in groups:
            if len(group.trajectories) <= min_trajectories:
                continue
            if group.intent_name == "未成簇意图_噪声":
                continue

            new_group = copy.deepcopy(group)

            if len(new_group.trajectories) > self.max_input_size:
                target_size = int(self.max_input_size * sample_ratio)
                new_group.trajectories = self.sampling_method(new_group.trajectories, target_size)

            processed_groups.append(new_group)

        return processed_groups

    # =========================
    # 3. 核心算法: 异步 LLM 调用
    # =========================
    async def identify_candidate_golden_path_patterns(
            self, group: IntentGroup, count_usage: bool = False
    ) -> Dict[str, Any]|Tuple[Dict[str, Any], ...]:
        task_cls = group.task_cls
        app = group.app
        intent = group.intent_name
        trajectories = group.trajectories
        token_usage = {}
        traj_idx_mapping = {f"轨迹_{idx}": traj for idx, traj in enumerate(trajectories, start=1)}
        retries = 0
        prompt = build_candidate_golden_path_prompt(intent, trajectories)

        while retries < self.max_retries:
            try:
                llm_result = await self._ainvoke_llm(
                    prompt,
                    stage="candidate_golden_path",
                    count_usage=count_usage,
                    task_cls=task_cls,
                    app=app,
                    intent=intent,
                    stage_attempt=retries + 1,
                )
                raw_output = llm_result.content
                if count_usage:
                    self._accumulate_token_usage(token_usage, llm_result.usage)
                parsed = self.extract_json_from_text(raw_output)

                results = []
                for item in parsed.get("golden_paths", []):
                    pattern = GoldenPathPattern(
                        golden_path=item.get("golden_path", []),
                        # 遗留缺陷修复：旧代码读取的 relevant_redundant_trajectory_idx 字段
                        # 从未出现在 Prompt 输出 Schema 中（relevant_trajectories 恒为空），
                        # 改为 Schema 实际存在的 candidate_trajectory_idx
                        relevant_trajectories=[
                            t for t in [traj_idx_mapping.get(item.get("candidate_trajectory_idx"))] if t
                        ]
                    )
                    results.append(pattern)

                # P0-2：全量路径类型分配（量化统计底账）——类型元数据 + 每轨迹显式归属
                type_meta: Dict[str, Dict[str, Any]] = {}
                for tp in parsed.get("path_types", []) or []:
                    type_id = str(tp.get("type_id", "")).strip()
                    if not type_id:
                        continue
                    type_meta[type_id] = {
                        "label": tp.get("label", ""),
                        "description": tp.get("description", ""),
                        "representative_sequence": tp.get("representative_sequence", []) or [],
                    }
                assignment: Dict[str, str] = {}
                for asg in parsed.get("path_type_assignment", []) or []:
                    traj = traj_idx_mapping.get(asg.get("trajectory_idx"))
                    type_id = str(asg.get("type_id", "")).strip()
                    if traj is None or not type_id:
                        continue
                    assignment[traj.trajectory_id] = type_id

                output_res = {
                    "optimal_path_type_analysis": parsed.get("optimal_path_type_analysis", ""),
                    "representative_optimal_trajectory_idx": [traj_idx_mapping.get(traj_id) for traj_id in
                                                              parsed.get("representative_optimal_trajectory_idx", [])],
                    "golden_paths": results,
                    "path_types": type_meta,
                    "path_type_assignment": assignment,
                }
                return output_res if not count_usage else (output_res, token_usage)

            except Exception as e:
                retries += 1
                await asyncio.sleep(5)
                log(f"      -> [{intent}] Golden Path生成错误，重试中: {e}", self._intent_log_file(task_cls, app, intent))
        return {} if not count_usage else ({}, token_usage)

    async def identify_golden_path_patterns(
            self, group: IntentGroup, candidate_golden_paths: List[List[str]], count_usage: bool = False,
            quantification_table: str = "",
    ) -> Dict[str, Any] | None:
        task_cls = group.task_cls
        app = group.app
        intent = group.intent_name
        trajectories = group.trajectories
        token_usage = {}
        retries = 0
        prompt = build_golden_path_prompt(intent, trajectories, candidate_golden_paths, quantification_table)

        while retries < self.max_retries:
            try:
                llm_result = await self._ainvoke_llm(
                    prompt,
                    stage="golden_path_merge",
                    count_usage=count_usage,
                    task_cls=task_cls,
                    app=app,
                    intent=intent,
                    stage_attempt=retries + 1,
                )
                raw_output = llm_result.content
                if count_usage:
                    self._accumulate_token_usage(token_usage, llm_result.usage)
                parsed = self.extract_json_from_text(raw_output)
                golden_pattern = GoldenPathPattern(
                    golden_path=parsed.get("optimal_path", []),
                    relevant_trajectories=trajectories
                )
                output_res = {
                    "golden_pattern": golden_pattern,
                    "golden_path_analysis": parsed.get("golden_path_analysis", ""),
                    # A-1：LLM 声明最终路径对应的量化类型（供 margin 计算确定性解析）
                    "chosen_type_id": str(parsed.get("chosen_type_id", "") or "").strip(),
                }
                return output_res if not count_usage else (output_res, token_usage)
            except Exception as e:
                retries += 1
                await asyncio.sleep(5)
                log(f"      -> [{intent}] Golden Path生成错误，重试中: {e}", self._intent_log_file(task_cls, app, intent))

        return None if not count_usage else (None, token_usage)

    async def _select_baseline_plan(
            self,
            group: IntentGroup,
            count_usage: bool = False
    ):
        task_cls = group.task_cls
        app = group.app
        intent = group.intent_name
        trajectories = group.trajectories
        token_usage = {}
        plans = [traj.raw_plan for traj in trajectories if traj.raw_plan]
        # 如果这个group下所有轨迹的plan都无效，则不选择baseline plan
        if not (True in [TrajectoryRoutingPipeline.plan_effectiveness_detection(plan) for plan in plans]):
            return None if not count_usage else (None, token_usage)

        retries = 0
        prompt = build_baseline_plan_selection_prompt(intent, trajectories)

        while retries < self.max_retries:
            try:
                llm_result = await self._ainvoke_llm(
                    prompt,
                    stage="baseline_plan_selection",
                    count_usage=count_usage,
                    task_cls=task_cls,
                    app=app,
                    intent=intent,
                    stage_attempt=retries + 1,
                )
                raw_output = llm_result.content
                if count_usage:
                    self._accumulate_token_usage(token_usage, llm_result.usage)
                parsed = self.extract_json_from_text(raw_output)
                return parsed if not count_usage else (parsed, token_usage)
            except Exception as e:
                retries += 1
                await asyncio.sleep(5)
                log(f"      -> [{intent}] Baseline Plan生成错误，重试中: {e}", self._intent_log_file(task_cls, app, intent))
        return None if not count_usage else (None, token_usage)

    async def identify_redundant_patterns(
            self,
            group: IntentGroup,
            golden_path: List[str],
            redundant_trajectories: List[TrajectoryRecord],
            count_usage: bool = False
    ) -> Tuple[List[RedundantPattern], str]|Tuple[List[RedundantPattern], str, Dict[str, int]]:
        task_cls = group.task_cls
        app = group.app
        intent = group.intent_name

        token_usage = {}

        traj_idx_mapping = {f"轨迹_{idx}": traj for idx, traj in enumerate(redundant_trajectories, start=1)}
        retries = 0
        prompt = build_redundant_prompt(intent, golden_path, redundant_trajectories)

        while retries < self.max_retries:
            try:
                llm_result = await self._ainvoke_llm(
                    prompt,
                    stage="redundancy_analysis",
                    count_usage=count_usage,
                    task_cls=task_cls,
                    app=app,
                    intent=intent,
                    stage_attempt=retries + 1,
                )
                raw_output = llm_result.content
                if count_usage:
                    self._accumulate_token_usage(token_usage, llm_result.usage)
                parsed = self.extract_json_from_text(raw_output)
                patterns = []
                for traj in parsed.get("trajectory_diagnostics", []):
                    t_obj = traj_idx_mapping.get(traj.get("trajectory_idx"))
                    if not t_obj: continue
                    patterns.append(RedundantPattern(
                        trajectory_id=t_obj.trajectory_id,
                        instruction=t_obj.instruction,
                        redundancy_analysis=traj.get("redundancy_analysis", ""),
                        redundancy_types=traj.get("redundancy_types", []),
                        redundant_steps=traj.get("redundant_steps", []),
                        detailed_analysis=traj.get("detailed_analysis", ""),
                        plan_defect_analysis=traj.get("plan_defect_analysis", "")
                    ))
                summary = parsed.get("path_vulnerability_summary", "")
                return (patterns, summary) if not count_usage else (patterns, summary, token_usage)
            except Exception as e:
                retries += 1
                await asyncio.sleep(5)
                log(f"      -> [{intent}] Redundancy 分析错误，重试中: {e}", self._intent_log_file(task_cls, app, intent))
        return ([], "") if not count_usage else ([], "", token_usage)

    async def analyze_intent_group(self, group: IntentGroup, count_usage: bool = False) -> Dict[str, Any]:

        task_cls = group.task_cls
        app = group.app
        intent = group.intent_name
        trajs = group.trajectories

        token_usage = {} if not count_usage else {"total_tokens": 0, "completion_tokens": 0}

        step_counts = [t.step_count for t in trajs]
        avg_steps = sum(step_counts) / len(step_counts) if step_counts else 0
        min_steps = min(step_counts) if step_counts else 0
        max_steps = max(step_counts) if step_counts else 0

        # 并发获取候选 Golden Path 和 Baseline Plan
        golden_task = asyncio.create_task(self.identify_candidate_golden_path_patterns(group, count_usage))
        baseline_task = asyncio.create_task(self._select_baseline_plan(group, count_usage))

        golden_patterns, baseline_plan = await asyncio.gather(golden_task, baseline_task)
        if isinstance(golden_patterns, tuple):
            golden_patterns, golden_pattern_usage = golden_patterns
            self._accumulate_token_usage(token_usage, golden_pattern_usage)
        if isinstance(baseline_plan, tuple):
            baseline_plan, baseline_plan_usage = baseline_plan
            self._accumulate_token_usage(token_usage, baseline_plan_usage)

        # P0-3：路径类型量化——基于 stage-1 的全量分配表做确定性统计。
        # 分配表为空（stage-1 彻底失败）时 stats 为空列表，量化表与 margin 均走降级路径，不阻断。
        path_type_assignment = golden_patterns.get("path_type_assignment", {}) or {}
        path_type_meta = golden_patterns.get("path_types", {}) or {}
        try:
            path_type_stats = compute_path_type_quantification(
                assignment=path_type_assignment,
                type_meta=path_type_meta,
                trajectories=trajs,
            )
        except Exception as e:
            log(f"      -> [{intent}] 路径类型量化计算异常，降级跳过: {e}",
                self._intent_log_file(task_cls, app, intent))
            path_type_stats = []
        path_quantification_table = format_quantification_table(path_type_stats)

        golden_path_patterns = [pattern.golden_path for pattern in golden_patterns.get("golden_paths", [])]
        golden_path_pattern_obj = {}
        if len(golden_path_patterns) > 1:
            golden_path_pattern_obj = await self.identify_golden_path_patterns(
                group, golden_path_patterns, count_usage, quantification_table=path_quantification_table
            )
            if isinstance(golden_path_pattern_obj, tuple):
                golden_path_pattern_obj, golden_path_obj_usage = golden_path_pattern_obj
                self._accumulate_token_usage(token_usage, golden_path_obj_usage)

            golden_path_pattern = golden_path_pattern_obj.get(
                "golden_pattern",
                GoldenPathPattern(golden_path=[], relevant_trajectories=[])
            ).golden_path if golden_path_pattern_obj.get("golden_pattern") else golden_path_patterns[0]
        elif len(golden_path_patterns) == 1:
            golden_path_pattern = golden_path_patterns[0]
        else:
            golden_path_pattern = []

        # A-1：选中类型的确定性解析——stage-2 LLM 声明 → 候选来源轨迹溯源 → 候选路径相似度兜底。
        # 纯文本相似度跨抽象层不可靠（stage-1 抽象措辞 vs 最终路径具体措辞），必须逐级下沉。
        candidate_type_ids: List[Optional[str]] = []
        for pattern in golden_patterns.get("golden_paths", []):
            src_traj = next((t for t in pattern.relevant_trajectories), None)
            src_type = path_type_assignment.get(src_traj.trajectory_id) if src_traj else None
            candidate_type_ids.append(
                canonical_type_id(src_type, path_type_stats) if src_type else None
            )
        llm_chosen_type_id = ""
        if isinstance(golden_path_pattern_obj, dict):
            llm_chosen_type_id = str(golden_path_pattern_obj.get("chosen_type_id", "") or "").strip()

        # C-5：被选中路径相对最优备选的 margin 输入（供置信度信号层消费）。
        # 量化缺失 / 无备选 / 全成功意图等情况由 confidence.compute_stat_score 内部剔除信号。
        try:
            chosen_type_id = resolve_chosen_type_id(
                golden_path_pattern, path_type_stats,
                candidate_type_ids=candidate_type_ids,
                candidate_paths=golden_path_patterns,
                llm_chosen_type_id=llm_chosen_type_id,
            )
            path_margin_inputs = (
                compute_path_margins(path_type_stats, chosen_type_id) if chosen_type_id else None
            )
        except Exception as e:
            log(
                f"      -> [{intent}] 路径 margin 计算异常，降级跳过: {e}",
                self._intent_log_file(task_cls, app, intent),
            )
            path_margin_inputs = None
            chosen_type_id = None

        if chosen_type_id:
            merged_note = ""
            chosen_stats = next(
                (s for s in path_type_stats if s.type_id == chosen_type_id), None
            )
            if chosen_stats and chosen_stats.merged_from:
                merged_note = f"（含合并自 {'/'.join(chosen_stats.merged_from)}）"
            log(
                f"      -> [{intent}] 路径 margin 选中类型: {chosen_type_id}{merged_note}",
                self._intent_log_file(task_cls, app, intent),
            )

        # C-1：选中路径类型的类型内一致性——置信度层"轨迹一致性"信号的正确口径
        # （簇级 pairwise 一致性把路径多样性当不可信，对多类型簇系统性压分）。
        chosen_intra_consistency = None
        if chosen_type_id:
            chosen_stats_obj = next(
                (s for s in path_type_stats if s.type_id == chosen_type_id), None
            )
            if chosen_stats_obj and chosen_stats_obj.support > 0:
                chosen_intra_consistency = chosen_stats_obj.intra_consistency

        redundant_results = await self.identify_redundant_patterns(group, golden_path_pattern, trajs, count_usage)
        if len(redundant_results) == 3:
            redundant_patterns, vuln_summary, redundant_token_usage = redundant_results
            self._accumulate_token_usage(token_usage, redundant_token_usage)
        elif len(redundant_results) == 2:
            redundant_patterns, vuln_summary = redundant_results
        else:
            redundant_patterns, vuln_summary = [], ""

        redundant_analysis = {
            "golden_path_pattern": golden_path_pattern,
            "baseline_plan": baseline_plan.get("optimal_intent_plan", "") if baseline_plan else "",
            "vulnerability_summary": vuln_summary,
            "redundant_patterns": [pattern.to_json() for pattern in redundant_patterns]
        }

        golden_path = {
            "golden_path": redundant_analysis["golden_path_pattern"],
            "relevant_trajectory": {
                t.trajectory_id: {
                    "action_list": t.get_actions(),
                    "raw_plan": t.get_raw_plan(),
                }
                for t in trajs
            },
        }

        formatted_redundant_patterns = [
            {
                "trajectory_id": pattern.get("trajectory_id"),
                "instruction": pattern.get("instruction"),
                "redundancy_types": pattern.get("redundancy_types"),
                "redundant_steps": pattern.get("redundant_steps"),
                "analysis": pattern.get("detailed_analysis"),
                "plan_defect_analysis": pattern.get("plan_defect_analysis")
            } for pattern in redundant_analysis["redundant_patterns"]
        ]

        reduction_potential = (avg_steps - min_steps) / avg_steps if len(
            trajs) >= 2 and 0 < min_steps < avg_steps else 0.0

        return_content = {
            "intent_name": intent,
            "total_trajectories": len(trajs),
            "step_stats": {
                "avg": round(avg_steps, 2),
                "min": min_steps,
                "max": max_steps,
                "distribution": sorted(step_counts)
            },
            "golden_path_pattern": golden_path,

            # stage 1: 获取候选最优路径的过程性输出
            "candidate_golden_paths": ["->".join(path.golden_path) for path in golden_patterns.get("golden_paths", [])],
            "candidate_golden_path_selection_reason": golden_patterns.get("optimal_path_type_analysis", ""),
            "candidate_trajectories_of_golden_path": [
                {
                    "sessionid": item.trajectory_id,
                    "instruction": item.instruction,
                    "raw_plan": item.raw_plan
                } for item in golden_patterns.get("representative_optimal_trajectory_idx", [])
            ],

            # P0-5：全量路径类型的量化统计与 margin 输入（量化表三处消费：
            # stage-2 决策注入 / 置信度信号层 / 产物审计）
            "path_type_quantification": [s.to_json() for s in path_type_stats],
            "path_type_assignment": dict(path_type_assignment),
            "path_quantification_table": path_quantification_table,
            "path_margin_inputs": path_margin_inputs,
            "chosen_type_id": chosen_type_id,
            "chosen_intra_consistency": chosen_intra_consistency,

            # stage 2: 选择baseline_plan的过程性输出(包含意图分析，最优plan的推理过程，选出的最优baseline)
            "baseline_plan_content": baseline_plan,

            # stage 3: 选择golden_path的过程性输出(选择golden_path的理由)
            "golden_path_selection_reason": golden_path_pattern_obj.get(
                "golden_path_analysis", ""
            ),

            "redundant_patterns": formatted_redundant_patterns,
            "step_reduction_potential": reduction_potential,
            "redundant_analysis": redundant_analysis
        }

        return return_content if not count_usage else (return_content, token_usage)

    # =========================
    # 4. Plan 生成
    # =========================
    async def generate_optimal_path_plan(
            self,
            group: IntentGroup,
            trajectories_mapping: Dict[str, TrajectoryRecord],
            golden_path: List[str], vulnerability_summary: str,
            baseline_plan: str | None = None,
            redundant_patterns: List[Dict[str, Any]] | None = None,
            count_usage: bool = False,
            margin_inputs: Optional[Dict[str, Any]] = None,
            chosen_intra_consistency: Optional[float] = None
    ) -> Optional[EfficientPlan]:

        task_cls = group.task_cls
        app = group.app
        intent = group.intent_name

        token_usage = {}

        redundant_patterns_objs = [RedundantPattern.from_json(pattern) for pattern in (redundant_patterns or [])]
        traj_redundancy_tuples = [
            (
                trajectories_mapping[rp.trajectory_id], rp.redundancy_types, rp.redundant_steps,
                rp.detailed_analysis, rp.plan_defect_analysis
            )
            for rp in redundant_patterns_objs if rp.trajectory_id in trajectories_mapping
        ]

        retries = 0
        if baseline_plan:
            log(f"      -> [{intent}] 检测到plan基线，改进中", self._intent_log_file(task_cls, app, intent))
            prompt = build_patch_plan_prompt(intent, golden_path, baseline_plan, traj_redundancy_tuples)
            mode = "patched"
        else:
            log(f"      -> [{intent}] 无历史plan基线，从零生成", self._intent_log_file(task_cls, app, intent))
            prompt = build_from_scratch_plan_prompt(intent, golden_path, traj_redundancy_tuples)
            mode = "from_scratch"

        if not golden_path:
            log(f"      -> [{intent}] 警告: 未提炼出最优路径，plan 质量可能受限",
                self._intent_log_file(task_cls, app, intent))

        current_prompt = prompt
        while retries < self.max_retries:
            validation_errors: List[str] = []
            try:
                llm_result = await self._ainvoke_llm(
                    current_prompt,
                    stage="plan_generation",
                    count_usage=count_usage,
                    task_cls=task_cls,
                    app=app,
                    intent=intent,
                    stage_attempt=retries + 1,
                )
                raw_output = llm_result.content
                if count_usage:
                    self._accumulate_token_usage(token_usage, llm_result.usage)
                parsed = self.extract_json_from_text(raw_output)

                validation_errors = self._validate_plan_parsed(parsed)
                if validation_errors:
                    raise ValueError("plan 输出校验失败: " + "; ".join(validation_errors))

                phases = [
                    PlanPhase(
                        phase_idx=p.get("phase_idx", idx), phase_goal=p.get("phase_goal", ""),
                        mapped_actions=p.get("mapped_actions", []),
                        expected_visual_state=p.get("expected_visual_state", ""),
                        attention_warning=p.get("attention_warning", "None")
                    ) for idx, p in enumerate(parsed.get("execution_plan", []), start=1)
                ]

                plan = EfficientPlan(
                    intent=intent, app=app, summary=parsed.get("plan_overview", ""),
                    execution_plan=phases, generation_mode=mode, diff_review=None
                )

                # diff 评审独立降级：失败仅置 diff_review=None，不触发整个 plan 重生成
                if mode == "patched":
                    try:
                        diff_prompt = build_plan_diff_prompt(
                            baseline_plan=baseline_plan,
                            new_plan_json_str=json.dumps(self.dataclass_to_dict(plan), ensure_ascii=False),
                            diagnostics_summary=vulnerability_summary
                        )
                        diff_result = await self._ainvoke_llm(
                            diff_prompt,
                            stage="plan_diff_review",
                            count_usage=count_usage,
                            task_cls=task_cls,
                            app=app,
                            intent=intent,
                            stage_attempt=retries + 1,
                        )
                        diff_raw = diff_result.content
                        if count_usage:
                            self._accumulate_token_usage(token_usage, diff_result.usage)
                        diff_res = self.extract_json_from_text(diff_raw) if diff_raw else None
                        if diff_res:
                            plan.diff_review = diff_res
                    except Exception as e:
                        log(f"      -> [{intent}] Diff 评审失败，降级跳过: {e}",
                            self._intent_log_file(task_cls, app, intent))

                # 置信度计算（信号层 + 独立评审 + 融合），失败时降级不阻断 plan 产出
                plan, review_usage = await self._evaluate_plan_confidence(
                    plan=plan,
                    group=group,
                    golden_path=golden_path,
                    vulnerability_summary=vulnerability_summary,
                    has_baseline=bool(baseline_plan),
                    redundant_patterns_objs=redundant_patterns_objs,
                    plan_gen_parsed=parsed,
                    count_usage=count_usage,
                    margin_inputs=margin_inputs,
                    chosen_intra_consistency=chosen_intra_consistency
                )
                self._accumulate_token_usage(token_usage, review_usage)

                return plan if not count_usage else (plan, token_usage)
            except Exception as e:
                retries += 1
                if validation_errors:
                    # 校验失败无需退避等待，且重试时附带纠正反馈，而非原样盲重试
                    current_prompt = prompt + (
                        "\n\n# 上一次输出校验失败，请严格修正以下问题后重新输出完整 JSON：\n"
                        + "\n".join(f"- {err}" for err in validation_errors)
                    )
                else:
                    await asyncio.sleep(5)
                log(f"      -> [{intent}] Plan 生成错误，重试中({retries}/{self.max_retries}): {e}",
                    self._intent_log_file(task_cls, app, intent))
        return None if not count_usage else (None, token_usage)

    async def _evaluate_plan_confidence(
            self,
            plan: EfficientPlan,
            group: IntentGroup,
            golden_path: List[str],
            vulnerability_summary: str,
            has_baseline: bool,
            redundant_patterns_objs: List[RedundantPattern],
            plan_gen_parsed: Dict[str, Any],
            count_usage: bool = False,
            margin_inputs: Optional[Dict[str, Any]] = None,
            chosen_intra_consistency: Optional[float] = None
    ) -> Tuple[EfficientPlan, Dict[str, int]]:
        """为 plan 计算置信度：统计信号层 + 双阶段 LLM 评估 + 融合，失败时降级为统计分或 None"""
        intent = group.intent_name
        task_cls = group.task_cls
        app = group.app

        token_usage = {}

        try:
            # ---- 阶段 A: 生成时自评 ----
            llm_initial = None
            try:
                raw_initial = plan_gen_parsed.get("confidence_self_assessment")
                if raw_initial is not None:
                    llm_initial = min(1.0, max(0.0, float(raw_initial)))
            except (TypeError, ValueError):
                llm_initial = None

            # ---- 统计信号层 ----
            step_counts = [t.step_count for t in group.trajectories]
            diff_improved = None
            if plan.diff_review:
                di = plan.diff_review.get("is_improved")
                if isinstance(di, bool):
                    diff_improved = di
                elif isinstance(di, str):
                    diff_improved = di.strip().lower() in ("true", "1", "yes", "是", "pass")

            stat_score, signal_scores = compute_stat_score(
                config=self.confidence_config,
                total_trajectories=len(group.trajectories),
                step_counts=step_counts,
                redundant_patterns=redundant_patterns_objs,
                has_baseline=has_baseline,
                diff_improved=diff_improved,
                trajectories=group.trajectories,
                margin_inputs=margin_inputs,
                chosen_intra_consistency=chosen_intra_consistency,
            )

            # ---- 阶段 B: 独立评审 ----
            llm_review = None
            review_reason = ""
            critical_flaws: List[str] = []
            if self.confidence_config.lambda_ < 1.0:
                # stat_signal_summary = "\n".join(
                #     f"- {k}: {v:.3f}" for k, v in signal_scores.items()
                # )
                # redundancy_summary = "\n".join(
                #     f"//轨迹_{idx}: 冗余类型={rp.redundancy_types} | 缺陷诊断={rp.plan_defect_analysis}"
                #     for idx, rp in enumerate(redundant_patterns_objs, start=1)
                # )
                review_prompt = build_confidence_review_prompt(
                    task_cls=task_cls,
                    app=app,
                    intent=intent,
                    instructions=[traj.instruction for traj in group.trajectories],
                    plan_content="->".join(["->".join(item.mapped_actions) for item in plan.execution_plan]),
                )
                review_result = await self._ainvoke_llm(
                    review_prompt,
                    stage="confidence_review",
                    count_usage=count_usage,
                    task_cls=task_cls,
                    app=app,
                    intent=intent,
                )
                review_raw = review_result.content
                if count_usage:
                    self._accumulate_token_usage(token_usage, review_result.usage)
                review_parsed = self.extract_json_from_text(review_raw) if review_raw else None
                if review_parsed:
                    try:
                        rv = review_parsed.get("final_prm_confidence")
                        if rv is not None:
                            llm_review = min(1.0, max(0.0, float(rv)))
                    except (TypeError, ValueError):
                        llm_review = None
                    review_reason = review_parsed.get("overall_analysis", "")
                    step_analysis = review_parsed.get("step_analysis") or []
                    flaws = [step.get("step_content") for step in step_analysis if step.get("score", 1.0) < 1.0]
                    if isinstance(flaws, list):
                        critical_flaws = [str(f) for f in flaws]

            # ---- 融合 ----
            final_confidence, breakdown = fuse_confidence(
                self.confidence_config, stat_score, llm_initial, llm_review
            )
            breakdown["signal_scores"] = {k: round(v, 4) for k, v in signal_scores.items()}
            # C-6：margin 输入随分解明细落盘（选中类型、备选对比、margin 原始值），保持既有键全部兼容
            if margin_inputs:
                breakdown["path_margin_inputs"] = margin_inputs
            if critical_flaws:
                breakdown["critical_flaws"] = critical_flaws

            final_confidence = self.calibrator.transform(final_confidence)

            plan.confidence = round(float(final_confidence), 4)
            plan.confidence_reason = review_reason
            plan.confidence_breakdown = breakdown
            plan.filtered = plan.confidence < self.confidence_config.threshold

            log(
                f"      -> [{intent}] 置信度: {plan.confidence} "
                f"(stat={stat_score:.3f}, initial={llm_initial}, review={llm_review}, "
                f"filtered={plan.filtered})",
                self._intent_log_file(task_cls, app, intent)
            )
        except Exception as e:
            log(
                f"      -> [{intent}] 置信度计算异常，降级为默认值: {e}",
                self._intent_log_file(task_cls, app, intent)
            )
        return plan, token_usage

    async def generate_plans(
            self,
            group: IntentGroup,
            analysis_result: Dict[str, Any],
            count_usage: bool = False,
    ) -> EfficientPlan | None | Tuple[EfficientPlan | None, Dict[str, int]]:
        trajectories_mapping = {t.trajectory_id: t for t in group.trajectories}
        # app_name = group.trajectories[0].app if group.trajectories else "Unknown"
        redundant_analysis = analysis_result.get("redundant_analysis", {})

        return await self.generate_optimal_path_plan(
            group=group,
            trajectories_mapping=trajectories_mapping,
            vulnerability_summary=redundant_analysis.get("vulnerability_summary", ""),
            golden_path=redundant_analysis.get("golden_path_pattern", []),
            baseline_plan=redundant_analysis.get("baseline_plan", ""),
            redundant_patterns=redundant_analysis.get("redundant_patterns", []),
            count_usage=count_usage,
            margin_inputs=analysis_result.get("path_margin_inputs"),
            chosen_intra_consistency=analysis_result.get("chosen_intra_consistency"),
        )

    # =========================
    # 单组处理逻辑 (并发调用)
    # =========================
    async def generate_plan_by_intent(
            self,
            group: IntentGroup,
            log_file: str,
            queue: asyncio.Queue,
            count_usage: bool = False,
    ) -> Tuple[Dict[str, Any], str] | Exception:
        """处理单一意图组的完整流程，返回结果和生成的文件名供索引记录"""
        task_cls = group.task_cls
        app = group.app
        intent = group.intent_name
        work_dir = self._scenario_work_dir(task_cls, app)
        token_usage_record = []
        group_info = f"{group.task_cls}-{group.app}-{group.intent_name}"
        log(f"\n[启动并发任务] 处理意图: {group.intent_name}", self._intent_log_file(task_cls, app, intent), append=False)

        group_result = {
            "task_cls": group.task_cls, "app": group.app, "intent_name": group.intent_name,
            "instructions": list(set(t.instruction for t in group.trajectories)),
            "total_trajectories": len(group.trajectories),
            "timestamp": datetime.now().isoformat()
        }

        # 3.1 分析簇并生成诊断
        try:
            analysis = await self.analyze_intent_group(group, count_usage)
            if isinstance(analysis, tuple):
                analysis, token_usage_intent_analysis = analysis
                token_usage_intent_analysis.update({"count_part": "intent group analysis"})
                token_usage_record.append(token_usage_intent_analysis)
        except Exception as e:
            log(f"意图组处理失败 (intent Group 分析) | 意图: {group_info} | 错误详情: {e}",
                self._intent_log_file(task_cls, app, group.intent_name))
            log(f"意图组处理失败 (intent Group 分析) | 意图: {group_info} | 错误详情: {e}", work_dir / log_file)
            return e

        # 输出步骤统计量
        group_result["step_statistics"] = analysis.get("step_stats", {})

        # 输出候选的最优路径 pattern
        group_result["golden_path_pattern"] = analysis.get("golden_path_pattern", [])
        # 从候选中选择这一条 golden path 的 reason
        group_result["golden_path_selection_reason"] = analysis.get("golden_path_selection_reason", {})

        # 候选的golden_paths以及选择这些候选路径的reason
        group_result["candidate_golden_paths"] = analysis.get("candidate_golden_paths", [])
        group_result["candidate_golden_path_selection_reason"] = analysis.get("candidate_golden_path_selection_reason", "")
        # 候选的golden_path对应的轨迹
        group_result["candidate_trajectories_of_golden_path"] = analysis.get("candidate_trajectories_of_golden_path", [])
        # P0-5：路径类型量化产物审计（全量类型统计、分配表、margin 输入、选中类型）
        group_result["path_type_quantification"] = analysis.get("path_type_quantification", [])
        group_result["path_type_assignment"] = analysis.get("path_type_assignment", {})
        group_result["path_margin_inputs"] = analysis.get("path_margin_inputs")
        group_result["chosen_type_id"] = analysis.get("chosen_type_id")
        group_result["chosen_intra_consistency"] = analysis.get("chosen_intra_consistency")
        # 选择baseline plan的具体信息
        group_result["baseline_plan_content"] = analysis.get("baseline_plan_content", {})

        group_result["redundant_patterns"] = analysis.get("redundant_analysis", {}).get("redundant_patterns", [])
        group_result["clusters_analysis"] = {
            "baseline_plan": analysis.get("redundant_analysis", {}).get("baseline_plan"),
            "vulnerability_summary": analysis.get("redundant_analysis", {}).get("vulnerability_summary")
        }

        # 整理低效路径和动作列表...
        full_trajectory_actions = {}
        inefficient_paths_detail = []
        avg_steps = group_result["step_statistics"].get("avg", 0)

        for t in group.trajectories:
            full_trajectory_actions[t.trajectory_id] = {
                "step_count": t.step_count, "actions": t.get_actions(), "manager_actions": t.get_manager_actions()
            }
            if t.step_count > avg_steps * 1.3:
                inefficient_paths_detail.append({
                    "trajectory_id": t.trajectory_id, "raw_plan": t.get_raw_plan(), "step_count": t.step_count,
                    "avg_steps": avg_steps, "extra_steps": t.step_count - avg_steps, "actions": t.get_actions()
                })

        group_result["full_trajectory_actions"] = full_trajectory_actions
        group_result["inefficient_paths_detail"] = inefficient_paths_detail

        # 3.2 生成 Plan
        try:
            plan = await self.generate_plans(group, analysis, count_usage)
            if isinstance(plan, tuple):
                plan, token_usage_plan_gen = plan
                token_usage_plan_gen.update({"count_part": "plan generation"})
                token_usage_record.append(token_usage_plan_gen)
        except Exception as e:
            log(f"意图组处理失败 (Plan 生成) | 意图: {group_info} | 错误详情: {e}",
                self._intent_log_file(task_cls, app, group.intent_name))
            log(f"意图组处理失败 (Plan 生成) | 意图: {group_info} | 错误详情: {e}", work_dir / log_file)
            return e
        group_result["generated_plans"] = self.dataclass_to_dict(plan)

        # 生成失败（重试耗尽返回 None）或产物无效时，不落盘、不返回成功文件名。
        # 返回 Exception 实例以复用 _run_scenario_jobs 的失败跳过逻辑；不要 raise，
        # 因为 tqdm_asyncio.gather 默认 return_exceptions=False，raise 会中断整个场景。
        valid, invalid_reason = self._validate_plan_payload(group_result)
        if not valid:
            log(
                f"意图组处理失败 (Plan 产物无效) | 意图: {group_info} | 原因: {invalid_reason}",
                self._intent_log_file(task_cls, app, group.intent_name)
            )
            log(
                f"意图组处理失败 (Plan 产物无效) | 意图: {group_info} | 原因: {invalid_reason}",
                work_dir / log_file
            )
            return PlanGenerationError(f"plan 产物无效: {invalid_reason}")

        # 落地文件
        safe_filename = sanitize_filename(f"{group.task_cls}-{group.app}-{group.intent_name}")
        intent_filename = f"{safe_filename}.json"
        intent_file = os.path.join(work_dir / "intents", intent_filename)

        # 使用多线程写入避免阻塞事件循环（传入完整日志路径，写手不再依赖实例状态）
        await queue.put((group_result, intent_file, work_dir / log_file))

        log(f"[任务完成] 保存结果到: {intent_filename}", self._intent_log_file(task_cls, app, intent))

        log(f"意图组处理成功 | 意图: {group_info}", work_dir / log_file)

        return (group_result, intent_filename) if not count_usage else (group_result, intent_file, token_usage_record)

    # =========================
    # 5. 主Pipeline（跨场景统一调度）
    # =========================
    def _prepare_scenario(
            self,
            input_data: List[Dict[str, Any]],
            task_cls: str,
            app: str,
            target_intents: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """单场景准备：解析轨迹、分组初筛、缓存检测（断点续跑）。
        返回场景作业描述；无有效意图簇时返回 None。纯同步，不触碰 LLM。"""
        pipeline_start_time = datetime.now()
        work_dir = self._scenario_work_dir(task_cls, app)
        intents_dir = work_dir / "intents"
        log_file = f"{task_cls}-{app}-total.log" if not target_intents else f"{task_cls}-{app}-partial.log"

        # Step 1: 解析轨迹
        trajectories = [
            self.parse_trajectory(
                item,
                f"traj_{item.get('sessionid', idx)}"
            ) for idx, item in enumerate(input_data) if all(
                [
                    item.get("category", {}).get('category') == task_cls,
                    item.get("app") == app,
                    item.get("intent_cluster_name") in target_intents if target_intents else True
                ]
            )
        ]

        # Step 2: 分组与初筛
        intent_groups = self.group_by_intent(trajectories)
        intent_groups = self.filter_intent_groups(intent_groups)

        if target_intents:
            # 预处理 target_intents 以匹配格式
            processed_targets = set(intent.replace('-', '') for intent in target_intents)
            found_intents = set(g.intent_name for g in intent_groups)
            missed_intents = processed_targets - found_intents

            if missed_intents:
                log(f"[{task_cls}-{app}] 存在未命中的目标意图: {missed_intents}", work_dir / log_file)

            # 过滤 intent_groups
            intent_groups = [
                g for g in intent_groups if g.intent_name in processed_targets
            ]

        if not intent_groups:
            return None

        os.makedirs(intents_dir, exist_ok=True)

        # =========================
        # 检测本地已生成意图并跳过（断点续跑）
        # =========================
        to_process_groups: List[IntentGroup] = []
        cached_results: List[Dict[str, Any]] = []
        successful_filenames: List[str] = []

        for group in intent_groups:
            safe_filename = sanitize_filename(f"{group.task_cls}-{group.app}-{group.intent_name}")
            intent_filename = f"{safe_filename}.json"
            target_path = intents_dir / intent_filename

            # 1. 检查文件是否存在且非空
            if target_path.exists() and target_path.stat().st_size > 0:
                try:
                    # 尝试读取，确认不是半写入或损坏的非法 json
                    cached_data = self.load_json(str(target_path))
                    valid, invalid_reason = self._validate_plan_payload(cached_data)
                    if valid:
                        cached_results.append(cached_data)
                        successful_filenames.append(intent_filename)
                        log(f"[跳过生成] 检测到本地已存在有效意图结果: {intent_filename}", work_dir / log_file)
                        continue
                    log(
                        f"[缓存无效] 本地结果缺少有效 Plan，将重新生成: {intent_filename}, 原因: {invalid_reason}",
                        work_dir / log_file
                    )
                except Exception as e:
                    log(f"[检测异常] 读取本地已存在文件失败，重新生成: {intent_filename}, 错误: {e}",
                        work_dir / log_file)

            to_process_groups.append(group)

        log(f"意图统计: 总计 {len(intent_groups)} 个 | 本地复用 {len(successful_filenames)} 个 | 待生成 {len(to_process_groups)} 个", work_dir / log_file)

        return {
            "task_cls": task_cls,
            "app": app,
            "work_dir": work_dir,
            "intents_dir": intents_dir,
            "log_file": log_file,
            "groups": to_process_groups,
            "intent_results": cached_results,
            "successful_filenames": successful_filenames,
            "start_time": pipeline_start_time,
        }

    def _finalize_scenario(self, job: Dict[str, Any]):
        """单场景收尾：合并意图索引、写执行统计日志"""
        successful_filenames = job["successful_filenames"]
        intents_dir = job["intents_dir"]
        index_file = intents_dir / "intents_index.json"

        # 统一更新索引：只登记有效产物，并清理历史遗留的无效/缺失条目。
        # 即使本次全部失败（successful_filenames 为空），只要索引已存在也要对账，
        # 否则历史 null 条目会一直留在索引里，导出继续缺失。
        if successful_filenames or os.path.exists(index_file):
            index_data = {"intents": []}
            if os.path.exists(index_file):
                try:
                    with open(index_file, "r", encoding="utf-8") as f:
                        index_data = json.load(f)
                except Exception:
                    pass

            if not isinstance(index_data, dict):
                index_data = {"intents": []}

            existing_intents = set(index_data.get("intents") or [])
            new_valid = set(successful_filenames)

            # 本次未重新生成的历史条目，逐个校验；无效或文件缺失则剔除。
            # 不能直接用 successful_filenames 重建索引：--intent 部分运行时，
            # 本次未涉及的合法意图也必须保留。
            kept_intents = set()
            for filename in existing_intents - new_valid:
                target_path = intents_dir / filename
                if not target_path.exists():
                    continue
                try:
                    cached_data = self.load_json(str(target_path))
                    valid, _ = self._validate_plan_payload(cached_data)
                    if valid:
                        kept_intents.add(filename)
                except Exception:
                    pass

            index_data["intents"] = sorted(kept_intents | new_valid)
            with open(index_file, "w", encoding="utf-8") as f:
                json.dump(index_data, f, ensure_ascii=False, indent=4)

        scenario_duration = (datetime.now() - job["start_time"]).total_seconds()
        log("\n" + "=" * 80, job["work_dir"] / job["log_file"])
        log(f"Pipeline执行完成 | 耗时: {scenario_duration:.1f}秒", job["work_dir"] / job["log_file"])
        log("=" * 80, job["work_dir"] / job["log_file"])

    async def _run_scenario_jobs(
            self,
            jobs: List[Dict[str, Any]],
            count_usage: bool = False,
    ) -> List[Dict[str, Any]]:
        """跨场景统一调度核心：所有场景的意图组汇入同一个并发池，
        共享 LLM 并发额度（LLMAgent 信号量）与文件写队列，
        使任意时刻尽量以最大并发调用 LLM，不受单个场景意图量多寡的影响"""
        started_at = datetime.now().isoformat()
        report_status = "completed"
        report_error_type = None
        intent_usage_records: List[Dict[str, Any]] = []
        self.token_usage_report = None
        self._llm_call_records = []

        if count_usage:
            for job in jobs:
                for cached_result in job["intent_results"]:
                    intent_usage_records.append(self._build_intent_usage_record(
                        task_cls=cached_result.get("task_cls", job["task_cls"]),
                        app=cached_result.get("app", job["app"]),
                        intent=cached_result.get("intent_name", ""),
                        result_status="cache",
                    ))

        all_intent_results: List[Dict[str, Any]] = []
        write_queue = asyncio.Queue()
        writer_task = asyncio.create_task(self._file_writer_task(write_queue))
        group_jobs = [(job, group) for job in jobs for group in job["groups"]]
        handled_groups = set()
        try:
            # 展开所有场景的待处理意图组（保持场景顺序，gather 结果与之按序对应）
            if group_jobs:
                log(f"\n[全局调度] {len(jobs)} 个场景共 {len(group_jobs)} 个意图组进入并发池 (LLM并发上限 {MAX_LLM_CONCURRENCY})",
                    self.out_dir / "pipeline.log")
                # 保持与原单场景日志一致：各场景的 total 日志中保留启动行
                for job in jobs:
                    if job["groups"]:
                        log(f"\n开始并发处理剩余 {len(job['groups'])} 个意图组...", job["work_dir"] / job["log_file"])

                tasks = [
                    self.generate_plan_by_intent(
                        group,
                        job["log_file"],
                        count_usage=count_usage,
                        queue=write_queue,
                    ) for job, group in group_jobs
                ]

                results = await tqdm_asyncio.gather(
                    *tasks,
                    desc=f"Processing intent groups ({len(group_jobs)} groups / {len(jobs)} scenarios)"
                )

                # 按展开顺序将结果归还到各自场景
                for (job, group), res in zip(group_jobs, results):
                    handled_groups.add(id(group))
                    if isinstance(res, Exception):
                        if count_usage:
                            intent_usage_records.append(self._build_intent_usage_record(
                                task_cls=group.task_cls,
                                app=group.app,
                                intent=group.intent_name,
                                result_status="failed",
                                records=self._get_llm_usage_records(
                                    group.task_cls,
                                    group.app,
                                    group.intent_name,
                                ),
                                calls=self._get_llm_calls(
                                    group.task_cls,
                                    group.app,
                                    group.intent_name,
                                ),
                                error_type=type(res).__name__,
                            ))
                        continue

                    token_usage = []
                    if len(res) == 2:
                        group_result, filename = res
                    elif len(res) == 3:
                        group_result, filename, token_usage = res
                    else:
                        group_result, filename = [], ""

                    if count_usage and isinstance(group_result, dict):
                        intent_usage_records.append(self._build_intent_usage_record(
                            task_cls=group_result.get("task_cls", group.task_cls),
                            app=group_result.get("app", group.app),
                            intent=group_result.get("intent_name", group.intent_name),
                            result_status="success",
                            records=token_usage,
                            calls=self._get_llm_calls(
                                group.task_cls,
                                group.app,
                                group.intent_name,
                            ),
                        ))
                    job["intent_results"].append(group_result)
                    job["successful_filenames"].append(filename)

            for job in jobs:
                self._finalize_scenario(job)
                all_intent_results.extend(job["intent_results"])
        except Exception as e:
            report_status = "failed"
            report_error_type = type(e).__name__
            if count_usage:
                for _, group in group_jobs:
                    if id(group) in handled_groups:
                        continue
                    intent_usage_records.append(self._build_intent_usage_record(
                        task_cls=group.task_cls,
                        app=group.app,
                        intent=group.intent_name,
                        result_status="failed",
                        records=self._get_llm_usage_records(
                            group.task_cls,
                            group.app,
                            group.intent_name,
                        ),
                        calls=self._get_llm_calls(
                            group.task_cls,
                            group.app,
                            group.intent_name,
                        ),
                        error_type=report_error_type,
                    ))
            raise
        finally:
            try:
                await write_queue.put(None)
                await writer_task
            finally:
                try:
                    if self.llm is not None:
                        await self.llm.close()
                        self.llm = None
                finally:
                    if count_usage:
                        self.token_usage_report = self._build_token_usage_report(
                            started_at=started_at,
                            intent_records=intent_usage_records,
                            status=report_status,
                            error_type=report_error_type,
                        )
                        self._write_token_usage_report()
        return all_intent_results

    async def run_pipeline(
            self,
            input_data: List[Dict[str, Any]],
            task_cls: str,
            app: str,
            target_intents: Optional[List[str]] = None,
            count_usage: bool = False,
    ):
        """单场景执行（兼容旧入口）：内部走统一的跨场景调度核心"""
        for data in input_data:
            data.pop("intent_embedding", None)

        job = self._prepare_scenario(input_data, task_cls, app, target_intents)
        if job is None:
            return await self._run_scenario_jobs([], count_usage=True) if count_usage else []
        return await self._run_scenario_jobs([job], count_usage=count_usage)

    async def run_multi_pipeline(
            self,
            input_data: List[Dict[str, Any]],
            scenarios: List[Tuple[str, str]],
            target_intents: Optional[List[str]] = None,
            count_usage: bool = False,
    ) -> List[Dict[str, Any]]:
        """跨场景批量执行：一次事件循环内处理所有 <task_cls-app> 场景。
        所有场景的意图组统一进入并发池，小场景的意图自动填充
        大场景串行链等待期间空出的并发名额，最大化 LLM 并发利用率。"""
        for data in input_data:
            data.pop("intent_embedding", None)

        jobs = []
        for task_cls, app in scenarios:
            job = self._prepare_scenario(input_data, task_cls, app, target_intents)
            if job is None:
                log(f"[{task_cls}-{app}] 检测到不存在意图簇，跳过", self.out_dir / "pipeline.log")
                continue
            jobs.append(job)

        if not jobs:
            return await self._run_scenario_jobs([], count_usage=True) if count_usage else []
        return await self._run_scenario_jobs(jobs, count_usage=count_usage)


    def run(self, data_file: str, task_cls: str, app_name: str,
            intent_name: Optional[List[str]] = None, count_usage: bool = False):
        data = self.load_json(data_file)
        filtered_data = [d for d in data if d.get("cluster_effectiveness", {}).get("is_match", True)]
        self.update_work_dir(task_cls, app_name)
        if not isinstance(data, list):
            raise ValueError(f"输入数据应该是list格式，实际: {type(data)}")
        return asyncio.run(
            self.run_pipeline(
                input_data=filtered_data,
                task_cls=task_cls,
                app=app_name,
                target_intents=intent_name,
                count_usage=count_usage,
            )
        )

    def run_multi(
            self,
            data_file: str,
            scenarios: List[Tuple[str, str]],
            intent_name: Optional[List[str]] = None,
            count_usage: bool = False,
    ):
        """跨场景批量执行的同步入口。scenarios 为 (task_cls, app_name) 列表，
        所有场景在一次事件循环内统一调度，最大化 LLM 并发利用率"""
        data = self.load_json(data_file)
        if not isinstance(data, list):
            raise ValueError(f"输入数据应该是list格式，实际: {type(data)}")
        filtered_data = [d for d in data if d.get("cluster_effectiveness", {}).get("is_match", True)]
        return asyncio.run(
            self.run_multi_pipeline(
                input_data=filtered_data,
                scenarios=scenarios,
                target_intents=intent_name,
                count_usage=count_usage,
            )
        )

    async def llm_gen_instructions(
            self,
            app: str,
            intent: str,
            plan_content: str,
            instructions: List[str],
            generated_num: int,
            count_usage: bool = False,
            task_cls: str = "",
    ) -> List[str] | Tuple[List[str], Dict[str, int]]:
        '''
        根据 Intent、最终 Plan 和 Instructions 清洗现有指令，并生成范围一致的多样化新指令。

        Args:
            intent: 具体的意图描述
            plan_content: 最终执行计划正文，用于约束指令的实际能力范围
            instructions: 现有的 instruction 列表（可能包含高度相似的冗余数据）
            generated_num: 期望最终达到的 instruction 总数

        Returns:
            最终 instruction 列表；count_usage=True 时同时返回本次 LLM 调用的 Token 用量。
        '''

        # 将现有的 instructions 格式化为字符串
        existing_inst_str = "\n".join([f"- {inst}" for inst in instructions])

        # 设计 Prompt：要求 LLM 同时处理“去重”和“补充生成”
        prompt = f"""
    你是一个专业的指令生成与优化助手。请根据下面提供的具体意图（Intent）、最终执行计划正文和现有指令示例，清理重复或超出实际能力范围的指令，并生成与正文终点一致的多样化新指令。

    【app】
    {app}

    【意图描述】
    {intent}

    【最终执行计划正文】（所有指令必须与其实际操作范围和终点对齐）
    {plan_content}

    【现有指令示例】（可能包含高度相似的重复项或意图外噪声）
    {existing_inst_str}

    【任务要求】
    1. 范围对齐：先从【意图描述】和【最终执行计划正文】共同确定操作方向、业务对象、必要限定、目标数量、目标状态和停止终点。每条保留或生成的指令都必须同时符合二者，不得只凭宽意图扩大正文能力。
    2. 去重与筛选：审查【现有指令示例】，剔除表达高度相似或重复的指令，以及与正文业务对象、操作方向、目标状态或终点不一致的噪声指令，仅保留具备多样性且正文能够完成的优质指令。
    3. 参数变体边界：正文已抽象为 `<目标座位>` 等参数且有原始指令证据支持时，可保留或生成相应的具体参数变体；正文只支持主驾时，不得生成副驾、前排、全车或同时开启两个座位等指令。开启/关闭、加热/通风、单个/多个等范围和效果不得互相扩张。
    4. 补充生成：在保留的合规指令基础上补充新指令，使最终输出的“保留指令 + 新指令”总数严格等于 {generated_num} 个。新指令不得要求正文之外的页面、动作、对象、数量、授权或业务结果。
    5. 全局多样性：多样性只能体现在表达方式、句式结构、语气或有证据支持的参数变体上，绝对避免相互之间高度重复，不得通过扩大任务范围制造多样性。
    6. 输出格式：请直接输出最终组合好的 {generated_num} 个指令，每个指令占一行。
    7. 严格限制：不要输出任何开场白、解释性文字、序号（如"1."、"2."）或项目符号（如"-"、"*"），纯文本输出即可。
    """

        llm_result = await self._ainvoke_llm(
            prompt,
            stage="instruction_generation",
            count_usage=count_usage,
            task_cls=task_cls,
            app=app,
            intent=intent,
        )
        response = llm_result.content
        token_usage = {}
        if count_usage:
            self._accumulate_token_usage(token_usage, llm_result.usage)

        if not response:
            print("[错误] LLM 未返回任何结果。")
            # 如果调用失败，采取降级策略：至少去重现有的并返回
            final_instructions = list(set(instructions))[:generated_num]
            return final_instructions if not count_usage else (final_instructions, token_usage)

        # 解析和清洗 LLM 返回的结果
        final_instructions = []

        # 按行分割
        lines = response.split('\n')
        for line in lines:
            line = line.strip()
            if not line:
                continue

            # 使用正则表达式清洗可能存在的序号或项目符号 (例如 "1. ", "- ", "* ", "1、")
            cleaned_line = re.sub(r'^(\d+[\.\)、]\s*|[-*]\s*)', '', line).strip()

            # 简单代码层面的二次去重过滤，防止大模型抽风输出一模一样的行
            if cleaned_line and cleaned_line not in final_instructions:
                final_instructions.append(cleaned_line)

        # 截取所需数量（以防 LLM 生成了过多或过少的结果），如果不够则原样返回已解析的
        final_instructions = final_instructions[:generated_num]
        return final_instructions if not count_usage else (final_instructions, token_usage)

    async def _output_generated_plan_async(self, count_usage: bool = False):
        """真正的异步执行逻辑，全程共享同一个事件循环和 TCP 连接池"""
        from datetime import date

        started_at = datetime.now().isoformat()
        report_status = "completed"
        report_error_type = None
        intent_usage_records: List[Dict[str, Any]] = []
        self.token_usage_report = None
        self._llm_call_records = []

        today = date.today()
        date = today.strftime("%Y-%m-%d")
        output_plans = []

        try:
            if self.llm is None:
                self.llm = LLMAgent(
                    api_token=CHAT_TOKEN,
                    model=MLOPS_MODEL,
                    api_url="http://mlops.huawei.com/mlops-service/api/v2/agentService/v1/chat/completions",
                    max_concurrent=MAX_LLM_CONCURRENCY
                )

            scenario_list = [entry.name for entry in os.scandir(self.out_dir) if entry.is_dir()]
            for scenario in scenario_list:
                path = self.out_dir / scenario / "intents" / "intents_index.json"
                if os.path.exists(path):
                    with open(path, "r", encoding="utf-8") as f:
                        intents = json.load(f)
                else:
                    continue

                plans = intents['intents']
                for p in tqdm(plans, desc="⚙️ 正在生成指令及转换格式", unit="plan"):
                    file_path = self.out_dir / scenario / "intents" / f"{p}"

                    if not os.path.exists(file_path):
                        tqdm.write(f"⚠️ 文件未找到，跳过: {file_path}")
                        continue

                    with open(file_path, 'r', encoding='utf-8') as f:
                        p_json = json.load(f)

                    if not isinstance(p_json, dict):
                        tqdm.write(f"⚠️ 跳过无效结果（不是 JSON 对象）: {file_path}")
                        continue

                    original_instructions = p_json.get('instructions', [])
                    generated_plans = p_json.get("generated_plans")

                    if not isinstance(generated_plans, dict):
                        tqdm.write(f"⚠️ 跳过无效结果（generated_plans 为空）: {file_path}")
                        continue
                    if not generated_plans.get("app") or not generated_plans.get("intent"):
                        tqdm.write(f"⚠️ 跳过无效结果（app/intent 为空）: {file_path}")
                        continue

                    task_cls = p_json.get("task_cls", scenario)
                    app = generated_plans["app"]
                    intent = generated_plans["intent"]
                    plan_content = "->".join(
                        ["->".join(item['mapped_actions']) for item in generated_plans["execution_plan"]]
                    )
                    try:
                        instruction_result = await self.llm_gen_instructions(
                            app=app,
                            intent=intent,
                            plan_content=plan_content,
                            instructions=original_instructions,
                            generated_num=7,
                            count_usage=count_usage,
                            task_cls=task_cls,
                        )
                        token_usage = []
                        if isinstance(instruction_result, tuple):
                            new_instructions, usage = instruction_result
                            usage["count_part"] = "instruction_generation"
                            token_usage.append(usage)
                        else:
                            new_instructions = instruction_result
                    except Exception as e:
                        if count_usage:
                            intent_usage_records.append(self._build_intent_usage_record(
                                task_cls=task_cls,
                                app=app,
                                intent=intent,
                                result_status="failed",
                                records=self._get_llm_usage_records(
                                    task_cls,
                                    app,
                                    intent,
                                    stage="instruction_generation",
                                ),
                                calls=self._get_llm_calls(
                                    task_cls,
                                    app,
                                    intent,
                                    stage="instruction_generation",
                                ),
                                error_type=type(e).__name__,
                            ))
                        tqdm.write(f"⚠️ 指令生成失败，跳过: {file_path} | {type(e).__name__}: {e}")
                        continue

                    if count_usage:
                        intent_usage_records.append(self._build_intent_usage_record(
                            task_cls=task_cls,
                            app=app,
                            intent=intent,
                            result_status="success",
                            records=token_usage,
                            calls=self._get_llm_calls(
                                task_cls,
                                app,
                                intent,
                                stage="instruction_generation",
                            ),
                        ))

                    final_instructions = new_instructions
                    out = {
                        "_id": "",
                        "date": date.replace("-", ""),
                        "task": generated_plans["intent"],
                        "description": generated_plans.get("summary", ""),
                        "app_name": [generated_plans["app"]],
                        "bundle_name": [],
                        "instructions": final_instructions,
                        "difficulty": "",
                        "content": plan_content,
                        "task_id": "",
                        "confidence": generated_plans.get("confidence"),
                        "confidence_details": generated_plans.get("confidence_breakdown"),
                        "confidence_reason": generated_plans.get("confidence_reason", ""),
                    }
                    output_plans.append(out)

            with open(self.out_dir / f"generated_plans_{date}.json", 'w', encoding='utf-8') as f:
                for plan in output_plans:
                    f.write(json.dumps(plan, ensure_ascii=False) + '\n')
        except Exception as e:
            report_status = "failed"
            report_error_type = type(e).__name__
            raise
        finally:
            try:
                if self.llm is not None:
                    await self.llm.close()
                    self.llm = None
            finally:
                if count_usage:
                    self.token_usage_report = self._build_token_usage_report(
                        started_at=started_at,
                        intent_records=intent_usage_records,
                        status=report_status,
                        error_type=report_error_type,
                        workflow="instruction_generation",
                    )
                    self._write_token_usage_report("instruction_generation_perf_and_token_report.json")

    def output_generated_plan(self, count_usage: bool = False):
        """同步入口：对外暴露的接口不变，内部启动一次全局事件循环"""
        asyncio.run(self._output_generated_plan_async(count_usage))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Success Experience Generation Pipeline (Async)")
    parser.add_argument("--input_file", type=str, required=True, help="输入数据文件（JSON格式）")
    parser.add_argument("--output_dir", type=str, required=True, help="输出目录")
    parser.add_argument("--task_cls", type=str, required=True,
                        help="任务类别，多个用逗号分隔（与 --app_name 一一对应）")
    parser.add_argument("--app_name", type=str, required=True,
                        help="应用名称，多个用逗号分隔（与 --task_cls 一一对应）")
    parser.add_argument("--intent", type=str, help="指定意图名称（可选）")
    parser.add_argument("--count_usage", action="store_true", help="统计 LLM Token 用量并输出报告")
    args = parser.parse_args()

    task_clses = [t.strip() for t in args.task_cls.split(",") if t.strip()]
    apps = [a.strip() for a in args.app_name.split(",") if a.strip()]
    if len(task_clses) != len(apps):
        raise ValueError(f"--task_cls 与 --app_name 数量不一致: {len(task_clses)} vs {len(apps)}")

    pipeline = PlanGenerationPipeline(output_dir=args.output_dir, max_retries=4)

    if len(task_clses) == 1:
        # 单场景：走兼容入口，行为与原版一致
        result = pipeline.run(
            data_file=args.input_file,
            task_cls=task_clses[0],
            app_name=apps[0],
            intent_name=args.intent,
            count_usage=args.count_usage,
        )
    else:
        # 多场景：所有场景的意图组统一进入并发池，最大化 LLM 并发利用率
        results = pipeline.run_multi(
            data_file=args.input_file,
            scenarios=list(zip(task_clses, apps)),
            intent_name=args.intent,
            count_usage=args.count_usage,
        )
        result = f"[多场景完成] 共生成/复用 {len(results)} 个意图结果"

    print(result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, indent=2))