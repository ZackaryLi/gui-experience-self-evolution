import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from plan_generation_ood import (
    AttemptRequest,
    AttemptResult,
    AttemptStatus,
    BaselineAnalysisError,
    BaselineAnalyzer,
    BaselinePlan,
    BaselineSample,
    BusinessStageRubric,
    ExperienceDraft,
    IntentKey,
    OODBaselineAnalysisConfig,
    SkillLoader,
)
from plan_generation_ood.common.schemas import content_hash


class FakeSDK:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create)
        )

    async def create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        message = SimpleNamespace(
            model_dump=lambda exclude_none: copy.deepcopy(response)
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def content_response(payload):
    return {
        "role": "assistant",
        "content": json.dumps(payload, ensure_ascii=False),
    }


def verdict_payload(status="failed", step="step2", confidence=0.9):
    completed = status == "completed"
    uncertain = status == "uncertain"
    return {
        "completion_status": status,
        "task_completed": None if uncertain else completed,
        "completion_analysis": "根据最终页面观察和实际步骤判断当前任务结果。",
        "failure_analysis": "在搜索阶段选择了错误路径。" if status == "failed" else "",
        "primary_failure_parent_category": "D" if status == "failed" else "",
        "primary_failure_subcategory": "D1" if status == "failed" else "",
        "key_evidence_steps": [step],
        "confidence": confidence,
        "blocker_type": "",
    }


def rubric_payload():
    return {
        "stages": [
            {
                "stage_name": "查找目标",
                "stage_order": 1,
                "description": "已经找到与指令匹配的目标内容。",
                "completion_evidence": ["页面观察中出现目标内容"],
            },
            {
                "stage_name": "完成任务",
                "stage_order": 2,
                "description": "最终页面证明用户任务已经完成。",
                "completion_evidence": ["最终操作成功且页面状态满足指令"],
            },
        ]
    }


def progress_payload(stage="查找目标", anchor="step2"):
    return {
        "stage_name": stage,
        "evidence_steps": [anchor],
        "furthest_anchor": anchor,
        "first_deviation_step": "step3",
    }


def make_plan(attempt_count=1):
    key = IntentKey(
        category="测试类别",
        app="测试 App",
        intent_name="查找并完成目标任务",
    )
    sample = BaselineSample(
        instruction_id="instruction-1",
        instruction="查找目标内容并完成操作",
        source_session_ids=["source-1"],
        source_content_hashes={"source-1": "source-hash"},
        attempt_indices=list(range(1, attempt_count + 1)),
    )
    return BaselinePlan(
        plan_id="baseline-plan-1",
        intent_id=key.intent_id,
        intent_key=key,
        status="FROZEN",
        instruction_sample_size=1,
        attempts_per_instruction=attempt_count,
        random_seed=0,
        source_candidate_count=1,
        source_fingerprint="source-fingerprint",
        samples=[sample],
        created_at="2026-01-01T00:00:00+00:00",
    )


def make_results(plan, statuses):
    results = []
    for index, (request, status) in enumerate(
        zip(plan.to_attempt_requests(), statuses),
        start=1,
    ):
        if status is AttemptStatus.COMPLETED:
            task_completed = True
        elif status is AttemptStatus.FAILED:
            task_completed = False
        else:
            task_completed = None
        results.append(AttemptResult(
            request=request,
            status=status,
            task_completed=task_completed,
            trajectory={
                "sessionid": f"session-{index}",
                "step1": {
                    "action": "打开搜索入口",
                    "observation": {"page_name": "首页", "text": "搜索入口可见"},
                },
                "step2": {
                    "action": "搜索目标",
                    "observation": {"page_name": "搜索页", "text": "目标内容已显示"},
                },
                "step3": {
                    "action": "搜索目标",
                    "observation": {"page_name": "首页", "text": "仍未完成最终操作"},
                },
            },
            environment={"device": "test-device"},
        ))
    return results


def frozen_rubric(plan):
    from plan_generation_ood import BusinessStage

    stages = [
        BusinessStage(**stage)
        for stage in rubric_payload()["stages"]
    ]
    return BusinessStageRubric(
        intent_id=plan.intent_id,
        stages=stages,
        rubric_id=content_hash({
            "intent_id": plan.intent_id,
            "stages": [stage.to_dict() for stage in stages],
        })[:24],
    )


class BaselineAnalysisDebugTest(unittest.IsolatedAsyncioTestCase):
    async def test_debug_failures_and_device_error_are_separated(self):
        plan = make_plan(3)
        results = make_results(plan, [
            AttemptStatus.FAILED,
            AttemptStatus.FAILED,
            AttemptStatus.DEVICE_ERROR,
        ])
        original = copy.deepcopy(results)
        llm = FakeSDK([
            content_response(verdict_payload()),
            content_response(verdict_payload()),
            content_response(rubric_payload()),
            content_response(progress_payload()),
            content_response(progress_payload()),
        ])
        analyzer = BaselineAnalyzer(llm, "test-model")

        # 断点建议：依次观察两次 Verdict、共享阶段生成和两次进度分析。
        report = await analyzer.aanalyze(plan, results)

        stats = report.overall_statistics
        self.assertEqual(stats.planned_count, 3)
        self.assertEqual(stats.received_count, 3)
        self.assertEqual(stats.valid_failed_count, 2)
        self.assertEqual(stats.device_error_count, 1)
        self.assertEqual(stats.conflict_count, 0)
        self.assertEqual(report.evidence_quality, "PARTIAL")
        self.assertEqual(len(report.failure_patterns), 1)
        self.assertEqual(len(report.progress_by_attempt), 2)
        self.assertEqual(len(llm.requests), 5)
        self.assertEqual(results, original)
        self.assertTrue(all("tools" not in request for request in llm.requests))
        first_input = json.loads(llm.requests[0]["messages"][1]["content"])
        self.assertNotIn("task_completed", first_input)
        self.assertNotIn("status", first_input)
        self.assertEqual(
            first_input["trajectory"]["step2"]["observation"]["text"],
            "目标内容已显示",
        )
        progress = next(iter(report.progress_by_attempt.values()))
        self.assertEqual(progress.repeated_action_steps, ["step2", "step3"])
        self.assertEqual(
            progress.page_oscillation_steps,
            ["step1", "step2", "step3"],
        )
        print("\n[s16a 调试摘要]", report.summary)
        print("[s16a 调试统计]", json.dumps(
            stats.to_dict(),
            ensure_ascii=False,
            indent=2,
        ))

    async def test_completed_attempt_is_sufficient_and_persisted(self):
        plan = make_plan()
        result = make_results(plan, [AttemptStatus.COMPLETED])[0]
        llm = FakeSDK([
            content_response(verdict_payload("completed", "step3")),
            content_response(rubric_payload()),
            content_response(progress_payload("完成任务", "step3")),
        ])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "diagnosis.json"
            report = await BaselineAnalyzer(llm, "test-model").aanalyze(
                plan,
                [result],
                output_path=output,
            )
            saved = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(report.evidence_quality, "SUFFICIENT")
        self.assertEqual(report.overall_statistics.valid_completed_count, 1)
        self.assertEqual(report.failure_patterns, [])
        self.assertEqual(saved["overall_statistics"]["valid_completed_count"], 1)
        self.assertEqual(saved["stage_rubric"]["stages"][-1]["stage_name"], "完成任务")

    async def test_verdict_conflict_is_preserved_and_excluded(self):
        plan = make_plan()
        result = make_results(plan, [AttemptStatus.FAILED])[0]
        llm = FakeSDK([content_response(verdict_payload("completed", "step3"))])
        report = await BaselineAnalyzer(llm, "test-model").aanalyze(plan, [result])
        analysis = report.attempt_analyses[0]
        self.assertEqual(report.evidence_quality, "CONFLICT")
        self.assertEqual(report.overall_statistics.valid_completed_count, 0)
        self.assertEqual(report.overall_statistics.conflict_count, 1)
        self.assertEqual(result.status, AttemptStatus.FAILED)
        self.assertEqual(analysis.verdict.completion_status, AttemptStatus.COMPLETED)
        self.assertIn("VERDICT_STATUS_CONFLICT", analysis.issues)
        self.assertEqual(len(llm.requests), 1)

    async def test_uncertain_and_infrastructure_do_not_call_llm(self):
        plan = make_plan(2)
        results = make_results(plan, [
            AttemptStatus.UNCERTAIN,
            AttemptStatus.RUNNER_ERROR,
        ])
        llm = FakeSDK([])
        report = await BaselineAnalyzer(llm, "test-model").aanalyze(plan, results)
        self.assertEqual(llm.requests, [])
        self.assertEqual(report.evidence_quality, "INSUFFICIENT")
        self.assertEqual(report.overall_statistics.uncertain_count, 1)
        self.assertEqual(report.overall_statistics.runner_error_count, 1)
        self.assertEqual(report.overall_statistics.valid_attempt_keys, [])

    async def test_invalid_evidence_is_corrected_with_bounded_retry(self):
        plan = make_plan()
        result = make_results(plan, [AttemptStatus.FAILED])[0]
        llm = FakeSDK([
            content_response(verdict_payload(step="step99")),
            content_response(verdict_payload()),
            content_response(rubric_payload()),
            content_response(progress_payload()),
        ])
        report = await BaselineAnalyzer(llm, "test-model").aanalyze(plan, [result])
        self.assertEqual(report.overall_statistics.valid_failed_count, 1)
        self.assertEqual(len(llm.requests), 4)
        correction_messages = llm.requests[1]["messages"]
        self.assertEqual(len(correction_messages), 4)
        self.assertIn("不存在的证据步骤", correction_messages[-1]["content"])

    async def test_persistent_invalid_verdict_becomes_analysis_issue(self):
        plan = make_plan()
        result = make_results(plan, [AttemptStatus.FAILED])[0]
        invalid = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "not-allowed"}],
        }
        llm = FakeSDK([invalid, invalid])
        report = await BaselineAnalyzer(llm, "test-model").aanalyze(plan, [result])
        self.assertEqual(len(llm.requests), 2)
        self.assertEqual(report.overall_statistics.valid_failed_count, 0)
        self.assertIn(
            "VERDICT_UNAVAILABLE",
            report.attempt_analyses[0].issues,
        )

    async def test_plan_identity_duplicate_and_experience_are_rejected(self):
        plan = make_plan()
        result = make_results(plan, [AttemptStatus.FAILED])[0]
        llm = FakeSDK([])
        analyzer = BaselineAnalyzer(llm, "test-model")
        with self.assertRaises(BaselineAnalysisError):
            await analyzer.aanalyze(plan, [result, result])
        mismatched = replace(
            result,
            request=replace(result.request, intent_id="another-intent"),
        )
        with self.assertRaises(BaselineAnalysisError):
            await analyzer.aanalyze(plan, [mismatched])
        experience = ExperienceDraft(
            experience_id="experience-1",
            intent_id=plan.intent_id,
            version=1,
            hypothesis="不应进入基线",
            applicable_scope="测试",
            trigger_conditions=["测试"],
            strategy="测试",
            expected_stage="完成任务",
            evidence_refs=[],
        )
        with_experience = replace(
            result,
            request=replace(result.request, experience=experience),
        )
        with self.assertRaises(BaselineAnalysisError):
            await analyzer.aanalyze(plan, [with_experience])
        self.assertEqual(llm.requests, [])

    async def test_missing_attempt_marks_partial_evidence(self):
        plan = make_plan(2)
        result = make_results(plan, [
            AttemptStatus.FAILED,
            AttemptStatus.FAILED,
        ])[0]
        llm = FakeSDK([
            content_response(verdict_payload()),
            content_response(rubric_payload()),
            content_response(progress_payload()),
        ])
        report = await BaselineAnalyzer(llm, "test-model").aanalyze(plan, [result])
        self.assertEqual(report.evidence_quality, "PARTIAL")
        self.assertEqual(report.overall_statistics.planned_count, 2)
        self.assertEqual(report.overall_statistics.received_count, 1)
        self.assertIn("ATTEMPT_MISSING", {issue.code for issue in report.issues})

    async def test_frozen_rubric_is_reused_without_regeneration(self):
        plan = make_plan()
        result = make_results(plan, [AttemptStatus.FAILED])[0]
        rubric = frozen_rubric(plan)
        llm = FakeSDK([
            content_response(verdict_payload()),
            content_response(progress_payload()),
        ])
        report = await BaselineAnalyzer(llm, "test-model").aanalyze(
            plan,
            [result],
            stage_rubric=rubric,
        )
        self.assertEqual(report.stage_rubric, rubric)
        self.assertEqual(len(llm.requests), 2)

    async def test_tampered_rubric_is_rejected_before_llm(self):
        plan = make_plan()
        result = make_results(plan, [AttemptStatus.FAILED])[0]
        rubric = replace(frozen_rubric(plan), rubric_id="tampered")
        llm = FakeSDK([])
        with self.assertRaises(BaselineAnalysisError):
            await BaselineAnalyzer(llm, "test-model").aanalyze(
                plan,
                [result],
                stage_rubric=rubric,
            )
        self.assertEqual(llm.requests, [])

    async def test_raw_completion_flag_conflict_is_not_silently_repaired(self):
        plan = make_plan()
        original = make_results(plan, [AttemptStatus.FAILED])[0]
        result = replace(original, task_completed=True)
        llm = FakeSDK([content_response(verdict_payload())])
        report = await BaselineAnalyzer(llm, "test-model").aanalyze(plan, [result])
        analysis = report.attempt_analyses[0]
        self.assertEqual(report.evidence_quality, "CONFLICT")
        self.assertEqual(report.overall_statistics.valid_failed_count, 0)
        self.assertIn("COMPLETION_FLAG_CONFLICT", analysis.issues)
        self.assertFalse(analysis.included_in_strategy)
        self.assertTrue(result.task_completed)
        self.assertEqual(analysis.verdict.completion_status, AttemptStatus.FAILED)

    async def test_summary_skill_is_optional_and_traceable(self):
        plan = make_plan()
        result = make_results(plan, [AttemptStatus.FAILED])[0]
        llm = FakeSDK([
            content_response(verdict_payload()),
            content_response(rubric_payload()),
            content_response(progress_payload()),
            content_response({"summary": "一次有效失败发生在查找目标阶段，没有稳定成功证据。"}),
        ])
        report = await BaselineAnalyzer(
            llm,
            "test-model",
            skill_loader=SkillLoader(),
        ).aanalyze(plan, [result])
        self.assertEqual(report.summary_skill_name, "diagnosis_summary")
        self.assertEqual(report.summary_skill_version, "1.0.0")
        self.assertTrue(report.summary_skill_content_hash)
        self.assertEqual(report.overall_statistics.valid_failed_count, 1)
        self.assertIn("一次有效失败", report.summary)

    async def test_progress_verdict_contradiction_does_not_change_verdict(self):
        plan = make_plan()
        result = make_results(plan, [AttemptStatus.COMPLETED])[0]
        llm = FakeSDK([
            content_response(verdict_payload("completed", "step3")),
            content_response(rubric_payload()),
            content_response(progress_payload("查找目标", "step2")),
            content_response(progress_payload("查找目标", "step2")),
        ])
        report = await BaselineAnalyzer(llm, "test-model").aanalyze(plan, [result])
        self.assertEqual(report.overall_statistics.valid_completed_count, 1)
        self.assertEqual(report.evidence_quality, "PARTIAL")
        self.assertEqual(report.progress_by_attempt, {})
        self.assertIn(
            "PROGRESS_UNAVAILABLE",
            report.attempt_analyses[0].issues,
        )

    async def test_low_confidence_and_empty_results_are_conservative(self):
        plan = make_plan()
        result = make_results(plan, [AttemptStatus.FAILED])[0]
        llm = FakeSDK([content_response(verdict_payload(confidence=0.2))])
        analyzer = BaselineAnalyzer(
            llm,
            "test-model",
            OODBaselineAnalysisConfig(min_verdict_confidence=0.6),
        )
        report = await analyzer.aanalyze(plan, [result])
        self.assertEqual(report.overall_statistics.valid_failed_count, 0)
        self.assertIn("VERDICT_LOW_CONFIDENCE", report.attempt_analyses[0].issues)
        with self.assertRaises(BaselineAnalysisError):
            await analyzer.aanalyze(plan, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
