"""OOD 完整管线：一次输入，从分诊驱动到每个意图的终态报告。

串联三段既有入口（本模块只做装配与编排，不新增决策逻辑）：

1. **分诊**：``OODTriagePipeline``（确定性、零 LLM）——已有 ``summary.json``
   时整体跳过；
2. **批跑价值判断**：``OODBatchValuePipeline``（``LLMAgent``）——逐意图判断，
   已有 ``batch_value.json`` 的意图跳过（省真实 LLM 调用）；
3. **意图编排**：``OODIntentOrchestrator``（官方 ``AsyncOpenAI`` + 可选真机
   ``DeviceRunner``）——串行逐意图执行，单意图异常隔离进报告，不中断其他意图。

两种 LLM 客户端由本管线内部按 ``api_key / base_url / model`` 自动装配，
``close()`` 由管线统一负责；调用方也可注入现成客户端（注入者自管生命周期）。

断点续跑语义贯穿全程：重跑同一条命令 = 从断点继续，已有产物不重算、
已提交状态不重复执行真机。
"""

import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..intake.batch_pipeline import OODBatchValuePipeline
from ..common.config import (
    OODBaselineConfig,
    OODBatchValueConfig,
    OODExperimentConfig,
    OODRecoveryAgentConfig,
    OODTriageConfig,
)
from .intent_orchestrator import IntentRunReport, OODIntentOrchestrator
from ..intake.pipeline import OODTriagePipeline
from ..runner.runner import DeviceRunner
from ..common.schemas import DictSerializable, RecoveryState
from ..common.storage import atomic_write_json


PIPELINE_SCHEMA_VERSION = "1.0"

_TRIAGE_DIR = "triage"
_RECOVERY_DIR = "recovery"
_REPORT_FILE = "pipeline_report.json"


class OODPipelineError(ValueError):
    """管线配置或输入不合法。"""


@dataclass
class IntentOutcome(DictSerializable):
    """单个意图在完整管线下的执行结果摘要。"""

    intent_id: str
    triage_status: str
    batch_value_decision: str = ""
    final_state: str = ""
    final_reason: str = ""
    rounds_executed: int = 0
    experience_versions: List[str] = field(default_factory=list)
    experiment_ids: List[str] = field(default_factory=list)
    status: str = "OK"  # OK / SKIPPED / ERROR
    error: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "intent_id": self.intent_id,
            "triage_status": self.triage_status,
            "batch_value_decision": self.batch_value_decision,
            "final_state": self.final_state,
            "final_reason": self.final_reason,
            "rounds_executed": self.rounds_executed,
            "experience_versions": list(self.experience_versions),
            "experiment_ids": list(self.experiment_ids),
            "status": self.status,
            "error": self.error,
        }


@dataclass
class PipelineReport(DictSerializable):
    """一次完整管线运行的汇总报告，落盘 ``pipeline_report.json``。"""

    schema_version: str
    input_file: str
    created_at: str
    triage_reused: bool
    total_intent_count: int
    orchestrable_intent_count: int
    outcomes: List[IntentOutcome] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "input_file": self.input_file,
            "created_at": self.created_at,
            "triage_reused": self.triage_reused,
            "total_intent_count": self.total_intent_count,
            "orchestrable_intent_count": self.orchestrable_intent_count,
            "final_state_counts": self._final_state_counts(),
            "outcomes": [item.to_dict() for item in self.outcomes],
        }

    def _final_state_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for outcome in self.outcomes:
            key = outcome.final_state or outcome.triage_status
            counts[key] = counts.get(key, 0) + 1
        return dict(sorted(counts.items()))


class OODPipeline:
    """完整 OOD 管线：分诊 → 批跑价值判断 → 逐意图 Agent 编排。"""

    def __init__(
        self,
        output_dir: str | Path,
        api_key: str = "",
        base_url: str = "",
        model: str = "",
        runner: Optional[DeviceRunner] = None,
        execution_authorized: bool = False,
        # ---- 三段配置透传 ----
        triage_config: Optional[OODTriageConfig] = None,
        batch_value_config: Optional[OODBatchValueConfig] = None,
        baseline_config: Optional[OODBaselineConfig] = None,
        experiment_config: Optional[OODExperimentConfig] = None,
        agent_config: Optional[OODRecoveryAgentConfig] = None,
        # ---- 编排器透传 ----
        max_agent_rounds: int = 12,
        max_stalled_rounds: int = 2,
        # ---- 客户端注入（注入则自管生命周期） ----
        chat_llm=None,
        agent_llm=None,
        # ---- 分析组件注入（测试用；缺省由管线按 agent_llm 构造） ----
        baseline_analyzer=None,
        recovery_value_assessor=None,
        initial_experience_generator=None,
        patch_generator=None,
        verdict_analyzer=None,
        environment: Optional[Dict[str, Any]] = None,
        safety_context: Optional[Dict[str, Any]] = None,
        # ---- 调试开关（与真实环境 debug 脚本对齐） ----
        skip_dispatch: bool = False,
        reset_intent_dirs: bool = False,
        max_intents: int = 0,
        min_candidates: int = 1,
    ):
        if not str(output_dir).strip():
            raise OODPipelineError("output_dir 不能为空")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.triage_dir = self.output_dir / _TRIAGE_DIR
        self.recovery_root = self.output_dir / _RECOVERY_DIR
        self.skip_dispatch = skip_dispatch
        self.reset_intent_dirs = reset_intent_dirs
        self.max_intents = max_intents
        self.min_candidates = min_candidates

        # LLM 客户端：注入优先；否则按 api_key/base_url/model 自动装配。
        self._owns_chat_llm = chat_llm is None
        self._owns_agent_llm = agent_llm is None
        self.chat_llm = chat_llm or self._build_chat_llm(api_key, base_url, model)
        self.agent_llm = agent_llm or self._build_agent_llm(api_key, base_url, model)
        self.model = model

        self.runner = runner
        self.execution_authorized = execution_authorized
        self.triage_config = triage_config or OODTriageConfig()
        self.batch_value_config = batch_value_config or OODBatchValueConfig()
        self.baseline_config = baseline_config or OODBaselineConfig()
        self.experiment_config = experiment_config or OODExperimentConfig()
        self.agent_config = agent_config
        self.max_agent_rounds = max_agent_rounds
        self.max_stalled_rounds = max_stalled_rounds
        self.baseline_analyzer = baseline_analyzer
        self.recovery_value_assessor = recovery_value_assessor
        self.initial_experience_generator = initial_experience_generator
        self.patch_generator = patch_generator
        self.verdict_analyzer = verdict_analyzer
        self.environment = environment
        self.safety_context = safety_context

    # ------------------------------------------------------------------
    # 客户端装配
    # ------------------------------------------------------------------

    @staticmethod
    def _require_llm_config(api_key: str, base_url: str, purpose: str) -> None:
        if not api_key or not base_url:
            raise OODPipelineError(
                f"内部装配 {purpose} 客户端需要 api_key 与 base_url；"
                "或显式注入现成客户端"
            )

    def _build_chat_llm(self, api_key: str, base_url: str, model: str):
        """批跑价值判断使用的 aiohttp 文本客户端。"""
        self._require_llm_config(api_key, base_url, "chat_llm")
        from ..common.llm import LLMAgent

        return LLMAgent(api_token=api_key, api_url=base_url, model=model or "default")

    def _build_agent_llm(self, api_key: str, base_url: str, model: str):
        """Agent 探索使用的官方 AsyncOpenAI 客户端。"""
        self._require_llm_config(api_key, base_url, "agent_llm")
        from openai import AsyncOpenAI

        return AsyncOpenAI(api_key=api_key, base_url=base_url)

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------

    def run(self, input_file: str | Path) -> PipelineReport:
        return asyncio.run(self.arun(input_file))

    async def arun(self, input_file: str | Path) -> PipelineReport:
        try:
            return await self._arun(input_file)
        finally:
            await self._close_owned_llms()

    async def _arun(self, input_file: str | Path) -> PipelineReport:
        input_path = Path(input_file)
        if not input_path.is_file():
            raise OODPipelineError(f"输入文件不存在: {input_path}")

        # -------- 第一段：分诊（已有产物整体跳过） --------
        triage_reused = (self.triage_dir / "summary.json").is_file()
        if triage_reused:
            summary = self._read_triage_summary()
        else:
            summary = OODTriagePipeline(
                output_dir=self.triage_dir,
                config=self.triage_config,
            ).run(input_path)
        total_intent_count = len(summary.get("intents", []))

        # -------- 第二段：批跑价值判断（逐意图复用） --------
        batch_value_summary = await self._run_batch_value()

        # -------- 第三段：逐意图编排（串行 + 失败隔离） --------
        # 与真实环境 debug 脚本一致的排序：EXPLORABLE 意图按候选数降序
        # （信息量最大的优先），max_intents>0 时只取前 N 个。
        explorable_dirs = [
            intent_dir for intent_dir in self._iter_intent_dirs(summary)
            if self._triage_status(intent_dir.name, summary) == "EXPLORABLE"
            and self._candidate_count(intent_dir) >= self.min_candidates
        ]
        explorable_dirs.sort(
            key=lambda path: (-self._candidate_count(path), path.name)
        )
        if self.max_intents > 0:
            explorable_dirs = explorable_dirs[:self.max_intents]
        excluded_dirs = [
            path for path in self._iter_intent_dirs(summary)
            if path not in explorable_dirs
        ]

        outcomes: List[IntentOutcome] = []
        for intent_dir in self._iter_intent_dirs(summary):
            intent_id = intent_dir.name
            triage_status = self._triage_status(intent_id, summary)
            if intent_dir not in explorable_dirs:
                # 分诊终止 / 候选不足 / 超出本轮 max_intents 的意图不进入编排。
                reason = (
                    f"超出本轮 max_intents={self.max_intents}，下轮继续"
                    if intent_dir in excluded_dirs and triage_status == "EXPLORABLE"
                    else ""
                )
                outcomes.append(IntentOutcome(
                    intent_id=intent_id,
                    triage_status=triage_status,
                    status="SKIPPED",
                    error=reason,
                ))
                continue
            try:
                report = await self._run_single_intent(intent_dir)
            except Exception as error:  # 单意图失败不中断整条管线
                outcomes.append(IntentOutcome(
                    intent_id=intent_id,
                    triage_status=triage_status,
                    status="ERROR",
                    error=f"{type(error).__name__}: {error}",
                ))
                continue
            outcomes.append(self._outcome_from_report(intent_id, triage_status, report))

        report = PipelineReport(
            schema_version=PIPELINE_SCHEMA_VERSION,
            input_file=str(input_path),
            created_at=datetime.now(timezone.utc).isoformat(),
            triage_reused=triage_reused,
            total_intent_count=total_intent_count,
            orchestrable_intent_count=sum(
                1 for item in outcomes if item.status != "SKIPPED"
            ),
            outcomes=outcomes,
        )
        atomic_write_json(self.output_dir / _REPORT_FILE, report.to_dict())
        return report

    # ------------------------------------------------------------------
    # 分段实现
    # ------------------------------------------------------------------

    def _read_triage_summary(self) -> Dict[str, Any]:
        try:
            return json.loads(
                (self.triage_dir / "summary.json").read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as error:
            raise OODPipelineError(f"分诊 summary.json 损坏，请清理后重跑: {error}")

    async def _run_batch_value(self) -> Dict[str, Any]:
        """第二段：逐意图批跑价值判断，已有 batch_value.json 的意图跳过。

        与真实环境 debug 脚本一致：按候选数降序评估（信息量大的优先），
        尊重 max_intents/min_candidates；每次运行后把逐意图汇总落盘
        ``batch_value_summary.json``（部分跑时 ``.partial``）。
        """
        pending = []
        for intent_dir in self._iter_intent_dirs(None):
            triage_path = intent_dir / "triage.json"
            if not triage_path.is_file():
                continue
            triage = json.loads(triage_path.read_text(encoding="utf-8"))
            if triage.get("status") != "EXPLORABLE":
                continue
            if (intent_dir / "batch_value.json").is_file():
                continue  # 已有产物，不重复调用 LLM
            pending.append(intent_dir)
        pending.sort(key=lambda path: (-self._candidate_count(path), path.name))
        if self.max_intents > 0:
            pending = pending[:self.max_intents]

        for intent_dir in pending:
            pipeline = OODBatchValuePipeline(
                triage_dir=self._make_scoped_triage_dir(intent_dir),
                llm_agent=self.chat_llm,
                config=self.batch_value_config,
                baseline_config=self.baseline_config,
                close_llm=False,
            )
            await pipeline.arun()

        # 汇总所有已有 batch_value.json 的意图（含本轮与历史产物）。
        summaries = []
        decision_counts: Dict[str, int] = {}
        for intent_dir in self._iter_intent_dirs(None):
            value_path = intent_dir / "batch_value.json"
            if not value_path.is_file():
                continue
            payload = json.loads(value_path.read_text(encoding="utf-8"))
            decision = str(payload.get("decision", ""))
            decision_counts[decision] = decision_counts.get(decision, 0) + 1
            summaries.append({
                "intent_id": payload.get("intent_id", intent_dir.name),
                "intent_key": payload.get("intent_key", {}),
                "decision": decision,
                "llm_decision": payload.get("llm_decision"),
                "confidence": payload.get("confidence"),
                "candidate_count": payload.get("candidate_count"),
                "unique_instruction_count": payload.get("unique_instruction_count"),
                "planned_attempt_count": payload.get("planned_attempt_count"),
                "rule_findings": payload.get("rule_findings", []),
                "reason": payload.get("reason", ""),
            })
        summary = {
            "schema_version": PIPELINE_SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "triage_dir": str(self.triage_dir),
            "partial": bool(self.max_intents > 0),
            "evaluated_intent_count": len(summaries),
            "decision_counts": dict(sorted(decision_counts.items())),
            "baseline_config": self.baseline_config.to_dict(),
            "value_config": self.batch_value_config.to_dict(),
            "runner_status": "PROTOCOL_ONLY",
            "intents": summaries,
        }
        summary_name = (
            "batch_value_summary.partial.json"
            if self.max_intents > 0 else "batch_value_summary.json"
        )
        atomic_write_json(self.triage_dir / summary_name, summary)
        return summary

    @staticmethod
    def _candidate_count(intent_dir: Path) -> int:
        """读 triage.json 的 exploration_candidate_count，缺失按 0。"""
        triage_path = intent_dir / "triage.json"
        if not triage_path.is_file():
            return 0
        try:
            triage = json.loads(triage_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return 0
        return int(triage.get("exploration_candidate_count", 0) or 0)

    def _make_scoped_triage_dir(self, intent_dir: Path) -> Path:
        """构造单意图视图：batch_pipeline 期望 triage_dir/intents/<id>/ 布局。

        产物直接写入真实意图目录，不引入额外复制。
        """
        if intent_dir.parent.name == "intents":
            return intent_dir.parent.parent
        return intent_dir.parent

    async def _run_single_intent(self, intent_dir: Path) -> IntentRunReport:
        recovery_dir = self.recovery_root / intent_dir.name
        if self.reset_intent_dirs and recovery_dir.exists():
            # 与 debug 脚本 RESET 一致：整目录删除后从零重跑（会重跑真机）。
            import shutil

            shutil.rmtree(recovery_dir)
        orchestrator = OODIntentOrchestrator(
            intent_dir=intent_dir,
            recovery_dir=self.recovery_root / intent_dir.name,
            llm_agent=self.agent_llm,
            model=self.model,
            runner=self.runner,
            execution_authorized=self.execution_authorized,
            experiment_config=self.experiment_config,
            agent_config=self.agent_config,
            baseline_analyzer=(
                self.baseline_analyzer
                or self._build_baseline_analyzer()
            ),
            recovery_value_assessor=(
                self.recovery_value_assessor
                or self._build_recovery_value_assessor()
            ),
            initial_experience_generator=(
                self.initial_experience_generator
                or self._build_initial_experience_generator()
            ),
            patch_generator=self.patch_generator,
            verdict_analyzer=self.verdict_analyzer,
            environment=self.environment,
            safety_context=self.safety_context,
            max_agent_rounds=self.max_agent_rounds,
            max_stalled_rounds=self.max_stalled_rounds,
            skip_dispatch=self.skip_dispatch,
        )
        return await orchestrator.arun_intent()

    def _build_baseline_analyzer(self):
        from ..preparation.baseline_analysis import BaselineAnalyzer

        return BaselineAnalyzer(self.agent_llm, self.model)

    def _build_recovery_value_assessor(self):
        from ..preparation.recovery_value import RecoveryValueAssessor

        return RecoveryValueAssessor(self.agent_llm, self.model)

    def _build_initial_experience_generator(self):
        from ..preparation.initial_experience import InitialExperienceGenerator

        return InitialExperienceGenerator(self.agent_llm, self.model)

    @staticmethod
    def _outcome_from_report(
        intent_id: str,
        triage_status: str,
        report: IntentRunReport,
    ) -> IntentOutcome:
        return IntentOutcome(
            intent_id=intent_id,
            triage_status=triage_status,
            batch_value_decision=report.batch_value_decision,
            final_state=report.final_state,
            final_reason=report.final_reason,
            rounds_executed=report.rounds_executed,
            experience_versions=list(report.experience_versions),
            experiment_ids=list(report.experiment_ids),
        )

    # ------------------------------------------------------------------
    # 目录遍历与身份
    # ------------------------------------------------------------------

    def _iter_intent_dirs(self, summary: Optional[Dict[str, Any]]) -> List[Path]:
        """按分诊 summary 的意图顺序（或目录扫描）返回意图目录。"""
        intents_root = self.triage_dir / "intents"
        if not intents_root.is_dir():
            return []
        if summary is not None:
            ordered = []
            seen = set()
            for item in summary.get("intents", []):
                intent_id = item.get("intent_id", "")
                if not intent_id or intent_id in seen:
                    continue
                seen.add(intent_id)
                path = intents_root / intent_id
                if path.is_dir():
                    ordered.append(path)
            return ordered
        return sorted(
            (path for path in intents_root.iterdir() if path.is_dir()),
            key=lambda path: path.name,
        )

    @staticmethod
    def _triage_status(intent_id: str, summary: Dict[str, Any]) -> str:
        for item in summary.get("intents", []):
            if item.get("intent_id") == intent_id:
                return str(item.get("status", ""))
        return ""

    async def _close_owned_llms(self) -> None:
        """只关闭管线自建的两个客户端；注入的客户端由调用方负责。"""
        if self._owns_chat_llm and self.chat_llm is not None:
            close = getattr(self.chat_llm, "close", None)
            if close is not None:
                await close()
        if self._owns_agent_llm and self.agent_llm is not None:
            close = getattr(self.agent_llm, "close", None)
            if close is not None:
                await close()


# 编排终态到可读标签的映射（报告展示用，不影响状态机）。
_TERMINAL_LABELS = {
    RecoveryState.STOP_BLOCKED: "环境阻断",
    RecoveryState.STOP_UNSOLVABLE: "能力不可达",
    RecoveryState.STOP_RETRYABLE: "可重试阻断",
    RecoveryState.MANUAL_REVIEW: "转人工复核",
    RecoveryState.SUCCEEDED: "经验已注册",
    RecoveryState.VALIDATING: "等待验证闸门",
    RecoveryState.EXPERIENCE_EXPLORING: "探索中",
}
