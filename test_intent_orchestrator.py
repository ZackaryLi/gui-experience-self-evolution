"""OODIntentOrchestrator 顶层编排回归测试。

全部使用 Static 前置组件 + FakeSDK + FakeDeviceRunner，不访问真实模型或设备。
调试入口：`test_debug_full_intent_from_triage_to_validating` 在 FakeRunner、
submit_experiment、独立 Verdict 与 Agent 决策处打断点可观察整条链路。
"""

import json
import tempfile
import unittest
from pathlib import Path

from plan_generation_ood import (
    AttemptStatus,
    BaselinePlanner,
    ExecutionStatus,
    InfrastructureStatus,
    IntentKey,
    LoadedTrajectory,
    OODIntentOrchestrator,
    RecoveryDecision,
    RecoveryState,
    content_hash,
)
from plan_generation_ood.workflow.intent_orchestrator import IntentOrchestratorError
from plan_generation_ood.common.storage import append_jsonl, atomic_write_json
from test_baseline_analysis import content_response, verdict_payload
from test_initial_experience import make_assessment
from test_patch_generator import FakeSDK
from test_recovery_agent_debug import tool_response
from test_recovery_workflow import (
    StaticAnalyzer,
    StaticAssessor,
    StaticGenerator,
    diagnosis_for_plan,
    initial_for_assessment,
)

KEY = IntentKey(
    category="测试类别",
    app="测试 App",
    intent_name="查找并完成目标任务",
)
CANDIDATE_RECORD = {
    "sessionid": "source-1",
    "instruction": "查找目标内容并完成操作",
    "app": KEY.app,
    "category": {"category": KEY.category},
    "intent_cluster_name": KEY.intent_name,
}


class FakeDeviceRunner:
    """与 test_recovery_harness 相同语义的最小 Runner 替身。"""

    def __init__(self, status=ExecutionStatus.FINISHED, infrastructure=InfrastructureStatus.OK):
        self.status = status
        self.infrastructure = infrastructure
        self.requests = []
        self.keys = set()

    async def run_attempt(self, request):
        self.requests.append(request)
        self.keys.add(request.idempotency_key)
        return _fake_result(request)

    async def get_result(self, key):
        return None

    async def cancel(self, key):
        from plan_generation_ood import CancelResult

        return CancelResult(idempotency_key=key, cancelled=False, reason="unknown_key")

    async def health_check(self):
        from plan_generation_ood import RunnerHealth

        return RunnerHealth(ok=True, devices=["device-1"])

    async def close(self):
        pass


def _fake_result(request):
    from plan_generation_ood import RunResult

    return RunResult(
        schema_version="1.0",
        idempotency_key=request.idempotency_key,
        execution_status=ExecutionStatus.FINISHED,
        infrastructure_status=InfrastructureStatus.OK,
        instruction=request.instruction,
        app=request.app,
        attempt_index=request.attempt_index,
        injected_plan_text=request.plan_text,
        trajectory={
            "sessionid": f"session-{request.attempt_index}",
            "instruction": request.instruction,
            "app": request.app,
            "plan": request.plan_text,
            "step1": {"action": "打开目标页面", "thought": "开始执行"},
            "step2": {"action": "完成操作", "thought": "确认结果"},
        },
    )


def make_intent_dir(root: Path, batch_decision="RUN_BASELINE") -> Path:
    """构造一个包含分诊产物的意图目录，并冻结基线计划。"""
    intent_dir = root / "intents" / "intent-a"
    intent_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(intent_dir / "triage.json", {
        "intent_id": KEY.intent_id,
        "intent_key": KEY.to_dict(),
        "status": "EXPLORABLE",
    })
    atomic_write_json(intent_dir / "batch_value.json", {
        "intent_id": KEY.intent_id,
        "decision": batch_decision,
        "reason": "测试用第一层决策",
    })
    append_jsonl(intent_dir / "exploration_candidates.jsonl", CANDIDATE_RECORD)
    records = [LoadedTrajectory(
        record=CANDIDATE_RECORD,
        content_hash=content_hash(CANDIDATE_RECORD),
        line_number=1,
    )]
    plan, _ = BaselinePlanner().create_or_load(
        intent_dir / "baseline_plan.json", KEY, records
    )
    return intent_dir


def static_components(plan):
    diagnosis = diagnosis_for_plan(plan, failed=1)
    assessment = make_assessment(diagnosis)
    initial = initial_for_assessment(assessment)
    return (
        StaticAnalyzer(diagnosis),
        StaticAssessor(assessment),
        StaticGenerator(initial),
        diagnosis,
        assessment,
    )


def agent_decision(decision, reason="基于当前实验反馈继续", conclusion=None, hypothesis=None):
    return content_response({
        "decision": decision.value,
        "reason": reason,
        "evidence_refs": [{"sessionid": "session-1", "step_ids": ["step2"]}],
        "conclusion": conclusion,
        "hypothesis": hypothesis,
    })


def patch_payload(assessment):
    from test_initial_experience import experience_payload

    payload = experience_payload(assessment)
    payload["change_summary"] = "根据最新实验反馈扩大搜索范围"
    return content_response(payload)


def build_orchestrator(intent_dir, recovery_dir, sdk, runner=None, **kwargs):
    plan = BaselinePlanner()._load_and_validate(
        intent_dir / "baseline_plan.json",
        KEY,
        [LoadedTrajectory(
            record=CANDIDATE_RECORD,
            content_hash=content_hash(CANDIDATE_RECORD),
            line_number=1,
        )],
    )
    analyzer, assessor, generator, _, assessment = static_components(plan)
    return OODIntentOrchestrator(
        intent_dir=intent_dir,
        recovery_dir=recovery_dir,
        llm_agent=sdk,
        model="test-model",
        runner=runner,
        execution_authorized=kwargs.pop("execution_authorized", True),
        baseline_analyzer=analyzer,
        recovery_value_assessor=assessor,
        initial_experience_generator=generator,
        **kwargs,
    ), plan, assessment


class OrchestratorInputTest(unittest.IsolatedAsyncioTestCase):
    async def test_missing_triage_or_batch_value_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            intent_dir = root / "intents" / "intent-a"
            intent_dir.mkdir(parents=True)
            recovery = root / "recovery"
            sdk = FakeSDK([])
            orch = OODIntentOrchestrator(
                intent_dir=intent_dir, recovery_dir=recovery,
                llm_agent=sdk, model="m",
            )
            with self.assertRaises(IntentOrchestratorError):
                await orch.arun_intent()
            make_intent_dir(root)
            (intent_dir / "batch_value.json").unlink()
            with self.assertRaises(IntentOrchestratorError):
                await orch.arun_intent()

    async def test_unknown_batch_decision_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            intent_dir = make_intent_dir(root)
            atomic_write_json(intent_dir / "batch_value.json", {
                "intent_id": KEY.intent_id,
                "decision": "NOT_A_DECISION",
            })
            sdk = FakeSDK([])
            orch = OODIntentOrchestrator(
                intent_dir=intent_dir, recovery_dir=root / "recovery",
                llm_agent=sdk, model="m",
            )
            with self.assertRaises(IntentOrchestratorError):
                await orch.arun_intent()


class ShortCircuitTest(unittest.IsolatedAsyncioTestCase):
    async def test_non_run_baseline_decision_short_circuits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            intent_dir = make_intent_dir(root, batch_decision="SKIP_NO_BATCH_VALUE")
            runner = FakeDeviceRunner()
            sdk = FakeSDK([])
            orch = OODIntentOrchestrator(
                intent_dir=intent_dir, recovery_dir=root / "recovery",
                llm_agent=sdk, model="m", runner=runner,
            )
            report = await orch.arun_intent()
            self.assertEqual(report.final_state, "TRIAGED")
            self.assertEqual(report.batch_value_decision, "SKIP_NO_BATCH_VALUE")
            self.assertEqual(report.runner_status, "NOT_DISPATCHED")
            self.assertEqual(report.rounds_executed, 0)
            self.assertEqual(runner.requests, [])
            self.assertTrue((root / "recovery" / "intent_run_report.json").is_file())


class BaselineDispatchTest(unittest.IsolatedAsyncioTestCase):
    async def test_full_flow_dispatches_baseline_then_accept_reaches_validating(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            intent_dir = make_intent_dir(root)
            recovery = root / "recovery"
            runner = FakeDeviceRunner()
            sdk = FakeSDK([
                tool_response("call-1", "submit_experiment", {
                    "intent_id": KEY.intent_id,
                    "plan_item_id": "experiment-plan-1",
                }),
                content_response(verdict_payload(status="completed")),
                agent_decision(RecoveryDecision.ACCEPT_EXPERIENCE, conclusion="SUPPORTED"),
            ])
            orch, plan, assessment = build_orchestrator(intent_dir, recovery, sdk, runner)
            report = await orch.arun_intent()

            # Phase A：k×a 基线 attempt 已全部下发，探索又提交 1 个实验 attempt。
            self.assertEqual(report.runner_status, "DISPATCHED")
            self.assertEqual(report.baseline_attempt_count, plan.total_attempts)
            self.assertEqual(len(runner.requests), plan.total_attempts + 1)
            self.assertTrue((recovery / "baseline_results.jsonl").is_file())

            # Phase B：version=1 经验已注册。
            self.assertEqual(report.experience_versions,
                             [f"experience-initial:version-1"])

            # Phase C：一轮探索后 ACCEPT 请求验证。
            self.assertEqual(report.final_state, RecoveryState.VALIDATING.value)
            self.assertEqual(report.rounds_executed, 1)
            self.assertEqual(len(report.iterations), 1)
            self.assertTrue(report.iterations[0].decision_applied)
            self.assertIn("s17", report.final_reason)
            self.assertEqual(len(report.experiment_ids), 1)
            self.assertIn("VALIDATING 需要 s17", " ".join(report.notes))

    async def test_no_runner_with_no_results_stays_baseline_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            intent_dir = make_intent_dir(root)
            recovery = root / "recovery"
            sdk = FakeSDK([])
            orch, plan, _ = build_orchestrator(intent_dir, recovery, sdk, runner=None)
            report = await orch.arun_intent()
            self.assertEqual(report.final_state, RecoveryState.BASELINE_PENDING.value)
            self.assertEqual(report.runner_status, "NOT_DISPATCHED")
            self.assertEqual(report.baseline_attempt_count, 0)
            self.assertIn("NOT_DISPATCHED", " ".join(report.notes))
            # 未下发任何真机、未创建任何经验。
            self.assertEqual(report.experience_versions, [])
            self.assertFalse(sdk.requests)


class ResumeTest(unittest.IsolatedAsyncioTestCase):
    async def test_pre_persisted_baseline_results_skip_redispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            intent_dir = make_intent_dir(root)
            recovery = root / "recovery"
            recovery.mkdir(parents=True)
            sdk = FakeSDK([
                tool_response("call-1", "submit_experiment", {
                    "intent_id": KEY.intent_id,
                    "plan_item_id": "experiment-plan-1",
                }),
                content_response(verdict_payload(status="completed")),
                agent_decision(RecoveryDecision.ACCEPT_EXPERIENCE, conclusion="SUPPORTED"),
            ])
            orch, plan, _ = build_orchestrator(intent_dir, recovery, sdk, FakeDeviceRunner())
            # 模拟崩溃恢复：基线结果已落盘，但 state.json 还不存在。
            from test_baseline_analysis import make_results

            for item in make_results(plan, [AttemptStatus.FAILED] * plan.total_attempts):
                append_jsonl(recovery / "baseline_results.jsonl", item.to_dict())
            report = await orch.arun_intent()
            self.assertEqual(report.runner_status, "REUSED")
            self.assertEqual(report.baseline_attempt_count, plan.total_attempts)
            self.assertEqual(report.final_state, RecoveryState.VALIDATING.value)

    async def test_completed_intent_resumes_without_redispatch_or_model_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            intent_dir = make_intent_dir(root)
            recovery = root / "recovery"
            runner = FakeDeviceRunner()
            sdk = FakeSDK([
                tool_response("call-1", "submit_experiment", {
                    "intent_id": KEY.intent_id,
                    "plan_item_id": "experiment-plan-1",
                }),
                content_response(verdict_payload(status="completed")),
                agent_decision(RecoveryDecision.ACCEPT_EXPERIENCE, conclusion="SUPPORTED"),
            ])
            orch, _, _ = build_orchestrator(intent_dir, recovery, sdk, runner)
            first = await orch.arun_intent()
            self.assertEqual(first.final_state, RecoveryState.VALIDATING.value)
            dispatched_before = len(runner.requests)

            # 第二次运行：VALIDATING 状态恢复，不再下发、不再调用模型。
            fresh_runner = FakeDeviceRunner()
            fresh_sdk = FakeSDK([])
            orch2, _, _ = build_orchestrator(intent_dir, recovery, fresh_sdk, fresh_runner)
            second = await orch2.arun_intent()
            self.assertEqual(second.final_state, RecoveryState.VALIDATING.value)
            self.assertEqual(second.rounds_executed, 0)
            self.assertEqual(second.runner_status, "REUSED")
            self.assertEqual(fresh_runner.requests, [])
            self.assertEqual(fresh_sdk.requests, [])
            # 首次运行 = k×a 基线 + 1 个探索实验 attempt；恢复运行零下发。
            self.assertEqual(dispatched_before, plan_total(intent_dir) + 1)


def plan_total(intent_dir):
    plan = json.loads((intent_dir / "baseline_plan.json").read_text(encoding="utf-8"))
    return sum(len(sample["attempt_indices"]) for sample in plan["samples"])


class ExplorationLoopTest(unittest.IsolatedAsyncioTestCase):
    async def test_revise_then_accept_registers_two_versions_in_two_rounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            intent_dir = make_intent_dir(root)
            recovery = root / "recovery"
            runner = FakeDeviceRunner()
            orch, plan, assessment = build_orchestrator(intent_dir, recovery, FakeSDK([]), runner)
            sdk = orch.llm
            sdk.responses.extend([
                # 第一轮：实验 → 失败反馈 → REVISE → 新经验 version=2。
                tool_response("call-1", "submit_experiment", {
                    "intent_id": KEY.intent_id,
                    "plan_item_id": "experiment-plan-1",
                }),
                content_response(verdict_payload(status="failed")),
                agent_decision(RecoveryDecision.REVISE_EXPERIENCE, conclusion="INCONCLUSIVE"),
                patch_payload(assessment),
                # 第二轮：新假设实验 → 完成反馈 → ACCEPT 请求验证。
                tool_response("call-2", "submit_experiment", {
                    "intent_id": KEY.intent_id,
                    "plan_item_id": "experiment-plan-2",
                }),
                content_response(verdict_payload(status="completed")),
                agent_decision(RecoveryDecision.ACCEPT_EXPERIENCE, conclusion="SUPPORTED"),
            ])
            report = await orch.arun_intent()
            self.assertEqual(report.final_state, RecoveryState.VALIDATING.value)
            self.assertEqual(report.rounds_executed, 2)
            self.assertEqual(len(report.experience_versions), 2)
            self.assertEqual(report.experience_versions[0], "experience-initial:version-1")
            self.assertTrue(report.experience_versions[1].endswith(":version-2"))
            self.assertEqual(len(report.experiment_ids), 2)
            self.assertEqual(len(runner.requests), plan.total_attempts + 2)

    async def test_stalled_rounds_stop_the_loop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            intent_dir = make_intent_dir(root)
            recovery = root / "recovery"
            sdk = FakeSDK([
                agent_decision(RecoveryDecision.RETRY_EXPERIENCE),
                agent_decision(RecoveryDecision.RETRY_EXPERIENCE),
            ])
            orch, plan, _ = build_orchestrator(
                intent_dir, recovery, sdk, runner=None, max_stalled_rounds=2
            )
            # 无 Runner 时需要预置基线结果才能进入探索循环。
            from test_baseline_analysis import make_results

            for item in make_results(plan, [AttemptStatus.FAILED] * plan.total_attempts):
                append_jsonl(recovery / "baseline_results.jsonl", item.to_dict())
            report = await orch.arun_intent()
            self.assertEqual(report.final_state, RecoveryState.EXPERIENCE_EXPLORING.value)
            self.assertEqual(report.rounds_executed, 2)
            self.assertIn("连续 2 轮", report.final_reason)
            for record in report.iterations:
                self.assertFalse(record.decision_applied)

    async def test_budget_exhaustion_stops_loop_in_current_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            intent_dir = make_intent_dir(root)
            recovery = root / "recovery"
            runner = FakeDeviceRunner()
            sdk = FakeSDK([
                tool_response("call-1", "submit_experiment", {
                    "intent_id": KEY.intent_id,
                    "plan_item_id": "experiment-plan-1",
                }),
                content_response(verdict_payload(status="failed")),
                agent_decision(RecoveryDecision.RETRY_EXPERIENCE),
            ])
            from plan_generation_ood import OODExperimentConfig

            orch, plan, _ = build_orchestrator(
                intent_dir, recovery, sdk, runner,
                experiment_config=OODExperimentConfig(
                    max_experiments=1,
                    max_attempts_per_experiment=2,
                    max_total_attempts=10,
                ),
            )
            report = await orch.arun_intent()
            self.assertEqual(report.final_state, RecoveryState.EXPERIENCE_EXPLORING.value)
            self.assertEqual(report.rounds_executed, 1)
            self.assertIn("实验预算耗尽", report.final_reason)
            self.assertEqual(len(report.experiment_ids), 1)


class DebugFullIntentTest(unittest.IsolatedAsyncioTestCase):
    async def test_debug_full_intent_from_triage_to_validating(self):
        """联合调试入口：在 FakeRunner.run_attempt、ExperimentExecutor.aexecute、
        RecoveryHarness._apply_decision 打断点可观察三段编排全链路。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            intent_dir = make_intent_dir(root)
            recovery = root / "recovery"
            runner = FakeDeviceRunner()
            sdk = FakeSDK([
                tool_response("call-1", "submit_experiment", {
                    "intent_id": KEY.intent_id,
                    "plan_item_id": "experiment-plan-1",
                }),
                content_response(verdict_payload(status="completed")),
                agent_decision(RecoveryDecision.ACCEPT_EXPERIENCE, conclusion="SUPPORTED"),
            ])
            orch, _, _ = build_orchestrator(intent_dir, recovery, sdk, runner)
            report = await orch.arun_intent()
            print("\n[顶层编排] 终态:", report.final_state)
            print("[顶层编排] 经验版本链:", report.experience_versions)
            print("[顶层编排] 实验记录:", report.experiment_ids)
            print("[顶层编排] 轮次:", json.dumps(
                [item.to_dict() for item in report.iterations], ensure_ascii=False, indent=2
            ))
            self.assertEqual(report.final_state, RecoveryState.VALIDATING.value)


if __name__ == "__main__":
    unittest.main()
