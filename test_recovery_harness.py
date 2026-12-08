import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from plan_generation_ood import (
    AttemptStatus,
    BaselineAnalyzer,
    CancelResult,
    ExecutionStatus,
    ExperimentBudgetExceeded,
    ExperienceMode,
    InfrastructureStatus,
    OODExperimentConfig,
    RecoveryDecision,
    RecoveryHarness,
    RecoveryState,
    RecoveryWorkflow,
    RunResult,
    RunnerAdapter,
    RunnerNotConfiguredError,
    RunnerResultNotReady,
    experience_to_plan_text,
)
from test_baseline_analysis import (
    content_response,
    make_plan,
    make_results,
    progress_payload,
    rubric_payload,
    verdict_payload,
)
from test_patch_generator import FakeSDK
from test_recovery_agent_debug import tool_response
from test_recovery_workflow import (
    StaticAnalyzer,
    StaticAssessor,
    StaticGenerator,
    diagnosis_for_plan,
    initial_for_assessment,
)
from test_initial_experience import experience_payload, make_assessment


class FakeDeviceRunner:
    def __init__(self, status=ExecutionStatus.FINISHED, infrastructure=InfrastructureStatus.OK):
        self.status = status
        self.infrastructure = infrastructure
        self.requests = []
        self.results = {}
        self.cancelled = []

    async def run_attempt(self, request):
        self.requests.append(request)
        if request.idempotency_key in self.results:
            return self.results[request.idempotency_key]
        result = RunResult(
            schema_version="1.0",
            idempotency_key=request.idempotency_key,
            execution_status=self.status,
            infrastructure_status=self.infrastructure,
            instruction=request.instruction,
            app=request.app,
            attempt_index=request.attempt_index,
            injected_plan_text=request.plan_text,
            trajectory=(
                None if self.status is not ExecutionStatus.FINISHED else {
                    "sessionid": "session-current",
                    "instruction": request.instruction,
                    "app": request.app,
                    "plan": request.plan_text,
                    "step1": {
                        "action": "检查搜索范围",
                        "actionPurpose": "确认当前搜索入口",
                        "observation": {"page_name": "搜索页", "text": "搜索范围可见"},
                    },
                    "step2": {
                        "action": "搜索目标",
                        "uiSummary": "目标结果和最终确认入口可见",
                        "observation": {"page_name": "结果页"},
                    },
                }
            ),
            raw_ref="raw/step_data.json",
            device_meta={"device_id": "fake-device", "app_version": "1.0"},
            run_context={"experience_mode": request.experience_mode.value},
            error=(
                {"type": "runner_error", "message": "模拟 Runner 异常", "retryable": True}
                if self.infrastructure is InfrastructureStatus.RUNNER_ERROR else None
            ),
            started_at="2026-01-01T00:00:00Z",
            finished_at="2026-01-01T00:00:01Z",
            duration_sec=1.0,
            runner_version="fake-runner-1",
            artifacts={"trajectory": "trajectory.json"},
        )
        self.results[request.idempotency_key] = result
        return result

    async def get_result(self, key):
        return self.results.get(key)

    async def cancel(self, key):
        self.cancelled.append(key)
        return CancelResult(idempotency_key=key, cancelled=True)

    async def health_check(self):
        from plan_generation_ood import RunnerHealth
        return RunnerHealth(ok=True, devices=["fake-device"], agent_endpoint_ok=True)

    async def close(self):
        return None


async def prepare_harness(directory, sdk, runner=None, authorized=True, config=None):
    baseline = make_plan()
    diagnosis = diagnosis_for_plan(baseline, failed=1)
    assessment = make_assessment(diagnosis)
    initial = initial_for_assessment(assessment)
    await RecoveryWorkflow(
        directory,
        baseline_analyzer=StaticAnalyzer(diagnosis),
        recovery_value_assessor=StaticAssessor(assessment),
        initial_experience_generator=StaticGenerator(initial),
    ).arun_fixed_preparation(
        baseline,
        results=make_results(baseline, [AttemptStatus.FAILED]),
        budget={"max_experiments": 3, "max_total_attempts": 6},
    )
    harness = RecoveryHarness(
        str(directory),
        baseline,
        diagnosis,
        assessment,
        sdk,
        "test-model",
        runner=runner,
        execution_authorized=authorized,
        experiment_config=config,
    )
    return baseline, diagnosis, assessment, harness


def agent_decision(decision, reason="基于当前实验反馈继续", conclusion=None, hypothesis=None):
    payload = {
        "decision": decision.value,
        "reason": reason,
        "evidence_refs": [{"sessionid": "session-current", "step_ids": ["step2"]}],
        "conclusion": conclusion,
        "hypothesis": hypothesis,
    }
    return content_response(payload)


def patch_payload(assessment, hypothesis=None):
    payload = experience_payload(assessment)
    if hypothesis is not None:
        payload["hypothesis"] = hypothesis
    payload["change_summary"] = "根据最新实验反馈增加页面状态复核"
    return content_response(payload)


class RunnerAdapterTest(unittest.IsolatedAsyncioTestCase):
    async def test_finished_baseline_maps_without_business_completion_flag(self):
        plan = make_plan()
        result = make_results(plan, [AttemptStatus.COMPLETED])[0]
        result.status = AttemptStatus.FINISHED
        result.task_completed = None
        sdk = FakeSDK([
            content_response(verdict_payload(status="completed")),
            content_response(rubric_payload()),
            content_response(progress_payload(stage="完成任务")),
        ])
        report = await BaselineAnalyzer(sdk, "test-model").aanalyze(plan, [result])
        analysis = report.attempt_analyses[0]
        self.assertEqual(report.overall_statistics.finished_count, 1)
        self.assertEqual(report.overall_statistics.valid_completed_count, 1)
        self.assertEqual(analysis.execution_status, AttemptStatus.FINISHED)
        self.assertFalse(analysis.conflict)
        self.assertTrue(analysis.included_in_strategy)
        self.assertEqual(analysis.verdict.completion_status, AttemptStatus.COMPLETED)

    async def test_adapter_freezes_experience_text_and_rejects_injection_mismatch(self):
        runner = FakeDeviceRunner()
        with tempfile.TemporaryDirectory() as directory:
            baseline, _, _, harness = await prepare_harness(
                directory,
                FakeSDK([]),
                runner,
            )
            current = harness.memory.build_context().current_experience
            request = replace(
                baseline.to_attempt_requests()[0],
                experience=current,
            )
            from plan_generation_ood import RunAttemptContext
            context = RunAttemptContext(
                app=baseline.intent_key.app,
                run_id="run-test",
                experiment_id="experiment-test",
            )
            adapter = RunnerAdapter()
            run_request = adapter.to_run_request(request, context)
            self.assertEqual(run_request.experience_mode, ExperienceMode.CANDIDATE)
            self.assertEqual(run_request.plan_text, experience_to_plan_text(current))
            self.assertEqual(run_request.candidate_patch_id, "experience-initial:version-1")
            baseline_request = adapter.to_run_request(
                baseline.to_attempt_requests()[0],
                context,
            )
            self.assertEqual(baseline_request.experience_mode, ExperienceMode.BASELINE)
            self.assertEqual(baseline_request.plan_text, "")
            result = await runner.run_attempt(run_request)
            attempt = adapter.to_attempt_result(run_request, request, result)
            self.assertEqual(attempt.status, AttemptStatus.FINISHED)
            self.assertIsNone(attempt.task_completed)
            self.assertEqual(attempt.trajectory["step2"]["observation"]["text"], "目标结果和最终确认入口可见")
            with self.assertRaisesRegex(ValueError, "实际注入文本"):
                adapter.to_attempt_result(
                    run_request,
                    request,
                    replace(result, injected_plan_text="其他经验"),
                )
            with self.assertRaises(RunnerResultNotReady):
                adapter.to_attempt_result(
                    run_request,
                    request,
                    replace(result, execution_status=ExecutionStatus.RUNNING),
                )
            cancelled = adapter.to_attempt_result(
                run_request,
                request,
                replace(
                    result,
                    execution_status=ExecutionStatus.CANCELLED,
                    infrastructure_status=InfrastructureStatus.UNKNOWN,
                    trajectory=None,
                ),
            )
            self.assertEqual(cancelled.status, AttemptStatus.CANCELLED)


class ExperimentExecutorTest(unittest.IsolatedAsyncioTestCase):
    async def test_missing_runner_does_not_mutate_plan_or_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            baseline, _, _, harness = await prepare_harness(directory, FakeSDK([]), runner=None)
            before = harness.memory.recover().to_dict()
            with self.assertRaises(RunnerNotConfiguredError):
                await harness.executor.aexecute("experiment-plan-1")
            self.assertEqual(harness.memory.recover().to_dict(), before)
            self.assertIsNone(harness.memory.load_plan().active_item)

    async def test_execute_collects_raw_finished_verdict_and_idempotent_resume(self):
        runner = FakeDeviceRunner()
        sdk = FakeSDK([content_response(verdict_payload(status="failed"))])
        with tempfile.TemporaryDirectory() as directory:
            _, _, _, harness = await prepare_harness(directory, sdk, runner)
            result = await harness.executor.aexecute("experiment-plan-1")
            experiment_id = result.experiment_id
            self.assertEqual(result.status, "COLLECTED")
            self.assertEqual(result.attempt_results[0].status, AttemptStatus.FINISHED)
            self.assertEqual(result.feedback[0].status, AttemptStatus.FAILED)
            self.assertEqual(len(runner.requests), 1)
            self.assertEqual(runner.requests[0].experience_mode, ExperienceMode.CANDIDATE)
            self.assertEqual(harness.memory.recover().budget["experiments_used"], 1)
            self.assertEqual(harness.memory.recover().budget["attempts_used"], 1)
            self.assertIsNotNone(harness.memory.load_plan().active_item)
            self.assertTrue((Path(directory) / "runner_results").is_dir())

            resumed = await harness.executor.aexecute("experiment-plan-1")
            self.assertEqual(resumed.experiment_id, experiment_id)
            self.assertEqual(len(runner.requests), 1)
            self.assertEqual(len(sdk.requests), 1)
            self.assertEqual(harness.memory.recover().budget["experiments_used"], 1)
            events = harness.memory.experiments.query(experiment_id=experiment_id, limit=50)
            self.assertEqual(len(events), 3)

    async def test_budget_journal_crash_resumes_without_double_reservation(self):
        runner = FakeDeviceRunner()
        sdk = FakeSDK([content_response(verdict_payload(status="failed"))])
        with tempfile.TemporaryDirectory() as directory:
            _, _, _, harness = await prepare_harness(directory, sdk, runner)
            from unittest.mock import patch

            with patch(
                "plan_generation_ood.workflow.memory.StateStore.commit",
                side_effect=RuntimeError("模拟预算提交前崩溃"),
            ):
                with self.assertRaisesRegex(RuntimeError, "预算提交前崩溃"):
                    await harness.executor.aexecute("experiment-plan-1")
            self.assertIsNotNone(harness.memory.pending_transition())
            self.assertEqual(harness.memory.recover().budget.get("experiments_used", 0), 0)
            self.assertEqual(runner.requests, [])

            result = await harness.executor.aexecute("experiment-plan-1")
            self.assertEqual(result.status, "COLLECTED")
            self.assertEqual(len(runner.requests), 1)
            self.assertEqual(harness.memory.recover().budget["experiments_used"], 1)
            self.assertEqual(harness.memory.recover().budget["attempts_used"], 1)
            self.assertIsNone(harness.memory.pending_transition())

    async def test_runner_error_is_not_business_feedback_and_skips_verdict(self):
        runner = FakeDeviceRunner(
            status=ExecutionStatus.RUNNER_ERROR,
            infrastructure=InfrastructureStatus.RUNNER_ERROR,
        )
        sdk = FakeSDK([])
        with tempfile.TemporaryDirectory() as directory:
            _, _, _, harness = await prepare_harness(directory, sdk, runner)
            result = await harness.executor.aexecute("experiment-plan-1")
            self.assertEqual(result.feedback[0].status, AttemptStatus.RUNNER_ERROR)
            self.assertIsNone(result.feedback[0].task_completed)
            self.assertEqual(sdk.requests, [])
            self.assertEqual(
                harness.memory.experiments.query(
                    experiment_id=result.experiment_id,
                    event_type="VERDICT_RECORDED",
                ),
                [],
            )

    async def test_budget_limit_stops_before_device_execution(self):
        runner = FakeDeviceRunner()
        with tempfile.TemporaryDirectory() as directory:
            _, _, _, harness = await prepare_harness(
                directory,
                FakeSDK([]),
                runner,
                config=OODExperimentConfig(max_experiments=1),
            )
            snapshot = harness.memory.recover()
            snapshot.budget["max_experiments"] = 0
            from plan_generation_ood.storage import atomic_write_json
            atomic_write_json(Path(directory) / "state.json", snapshot.to_dict())
            with self.assertRaises(ExperimentBudgetExceeded):
                await harness.executor.aexecute("experiment-plan-1")
            self.assertEqual(runner.requests, [])


class RecoveryHarnessTest(unittest.IsolatedAsyncioTestCase):
    async def test_unauthorized_submit_never_executes_handler(self):
        runner = FakeDeviceRunner()
        sdk = FakeSDK([
            tool_response("call-1", "submit_experiment", {
                "intent_id": make_plan().intent_id,
                "plan_item_id": "experiment-plan-1",
            }),
        ])
        with tempfile.TemporaryDirectory() as directory:
            _, _, _, harness = await prepare_harness(directory, sdk, runner, authorized=False)
            result = await harness.arun_iteration()
            self.assertEqual(result.agent_run.status.value, "MANUAL_REVIEW_REQUIRED")
            self.assertEqual(runner.requests, [])
            self.assertFalse(result.decision_applied)

    async def test_no_runner_does_not_register_experiment_tools(self):
        sdk = FakeSDK([
            tool_response("call-1", "get_recovery_context", {"intent_id": make_plan().intent_id}),
            agent_decision(RecoveryDecision.RETRY_EXPERIENCE),
        ])
        with tempfile.TemporaryDirectory() as directory:
            _, _, _, harness = await prepare_harness(directory, sdk, runner=None)
            result = await harness.arun_iteration()
            tool_names = {item["function"]["name"] for item in sdk.requests[0]["tools"]}
            self.assertNotIn("submit_experiment", tool_names)
            self.assertNotIn("cancel_experiment", tool_names)
            self.assertFalse(result.decision_applied)

    async def test_debug_submit_revise_and_register_version_two(self):
        runner = FakeDeviceRunner()
        baseline = make_plan()
        diagnosis = diagnosis_for_plan(baseline, failed=1)
        assessment = make_assessment(diagnosis)
        sdk = FakeSDK([
            tool_response("call-1", "submit_experiment", {
                "intent_id": baseline.intent_id,
                "plan_item_id": "experiment-plan-1",
                "instruction_ids": ["instruction-1"],
                "attempts_per_instruction": 1,
            }),
            content_response(verdict_payload(status="failed")),
            agent_decision(
                RecoveryDecision.REVISE_EXPERIENCE,
                conclusion="INCONCLUSIVE",
            ),
            patch_payload(assessment),
        ])
        with tempfile.TemporaryDirectory() as directory:
            _, _, _, harness = await prepare_harness(directory, sdk, runner)
            result = await harness.arun_iteration()
            self.assertTrue(result.decision_applied)
            self.assertEqual(result.patch.experience.version, 2)
            self.assertEqual(result.snapshot.state, RecoveryState.EXPERIENCE_EXPLORING)
            self.assertEqual(result.snapshot.round_index, 1)
            self.assertEqual(result.snapshot.current_experience_id, f"{result.patch.experience.experience_id}:version-2")
            self.assertEqual(len(runner.requests), 1)
            self.assertEqual(len(harness.memory.experiences.load()), 2)
            plan = harness.memory.load_plan()
            self.assertEqual(len(plan.items), 2)
            self.assertEqual(plan.items[0].status.value, "INCONCLUSIVE")
            self.assertEqual(plan.items[1].status.value, "PENDING")
            self.assertEqual(plan.items[1].parent_item_id, plan.items[0].item_id)
            self.assertEqual(harness.memory.recover().budget["experiments_used"], 1)
            print("\n[s15 调试决策]", result.agent_run.decision.value)
            print("[s15 新经验]", json.dumps(result.patch.experience.to_dict(), ensure_ascii=False, indent=2))
            print("[s15 当前状态]", json.dumps(result.snapshot.to_dict(), ensure_ascii=False, indent=2))

    async def test_accept_only_requests_validation_not_success(self):
        runner = FakeDeviceRunner()
        baseline = make_plan()
        sdk = FakeSDK([
            tool_response("call-1", "submit_experiment", {
                "intent_id": baseline.intent_id,
                "plan_item_id": "experiment-plan-1",
            }),
            content_response(verdict_payload(status="completed")),
            agent_decision(RecoveryDecision.ACCEPT_EXPERIENCE, conclusion="SUPPORTED"),
        ])
        with tempfile.TemporaryDirectory() as directory:
            _, _, _, harness = await prepare_harness(directory, sdk, runner)
            result = await harness.arun_iteration()
            self.assertTrue(result.decision_applied)
            self.assertEqual(result.snapshot.state, RecoveryState.VALIDATING)
            self.assertNotEqual(result.snapshot.state, RecoveryState.SUCCEEDED)
            self.assertEqual(result.snapshot.allowed_actions, ["GOAL_EVALUATION_REQUIRED"])
            self.assertEqual(harness.memory.load_plan().items[0].status.value, "SUPPORTED")

    async def test_refuted_direction_can_produce_explicit_new_hypothesis(self):
        runner = FakeDeviceRunner()
        baseline = make_plan()
        diagnosis = diagnosis_for_plan(baseline, failed=1)
        assessment = make_assessment(diagnosis)
        new_hypothesis = "失败来自结果页确认条件理解错误，需要调整完成判定步骤。"
        sdk = FakeSDK([
            tool_response("call-1", "submit_experiment", {
                "intent_id": baseline.intent_id,
                "plan_item_id": "experiment-plan-1",
            }),
            content_response(verdict_payload(status="failed")),
            agent_decision(
                RecoveryDecision.PROPOSE_EXPERIENCE,
                conclusion="REFUTED",
                hypothesis=new_hypothesis,
            ),
            patch_payload(assessment, hypothesis=new_hypothesis),
        ])
        with tempfile.TemporaryDirectory() as directory:
            _, _, _, harness = await prepare_harness(directory, sdk, runner)
            result = await harness.arun_iteration()
            self.assertTrue(result.decision_applied)
            self.assertEqual(result.patch.experience.hypothesis, new_hypothesis)
            self.assertEqual(result.snapshot.current_hypothesis, new_hypothesis)
            plan = harness.memory.load_plan()
            self.assertEqual(plan.items[0].status.value, "REFUTED")
            self.assertEqual(plan.items[1].hypothesis, new_hypothesis)
            self.assertEqual(plan.items[1].status.value, "PENDING")


if __name__ == "__main__":
    unittest.main(verbosity=2)
