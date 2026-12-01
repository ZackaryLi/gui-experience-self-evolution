import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from plan_generation_ood import (
    AttemptAnalysis,
    AttemptStatus,
    AttemptVerdict,
    BaselineStatistics,
    BusinessStage,
    BusinessStageRubric,
    DiagnosisReport,
    EvidenceRef,
    FailurePattern,
    RecoveryValueAssessor,
    RecoveryValueDecision,
    StageProgress,
)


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


def make_diagnosis(
    completed=0,
    failed=2,
    quality="SUFFICIENT",
    planned_count=None,
    blockers=None,
    subcategories=None,
):
    total = completed + failed
    stats = BaselineStatistics(
        planned_count=planned_count if planned_count is not None else total,
        received_count=total,
        completed_count=completed,
        failed_count=failed,
        valid_completed_count=completed,
        valid_failed_count=failed,
        conflict_count=1 if quality == "CONFLICT" else 0,
    )
    rubric = BusinessStageRubric(
        intent_id="intent-1",
        rubric_id="rubric-1",
        stages=[
            BusinessStage(
                stage_name="查找目标",
                stage_order=1,
                description="找到目标内容",
                completion_evidence=["页面出现目标内容"],
            ),
            BusinessStage(
                stage_name="完成任务",
                stage_order=2,
                description="任务目标已经满足",
                completion_evidence=["最终页面证明任务完成"],
            ),
        ],
    )
    analyses = []
    progress = {}
    for index in range(total):
        is_completed = index < completed
        failure_index = index - completed
        status = AttemptStatus.COMPLETED if is_completed else AttemptStatus.FAILED
        blocker = "" if is_completed else (blockers or [""] * failed)[failure_index]
        subcategory = (
            "" if is_completed
            else (subcategories or ["D1"] * failed)[failure_index]
        )
        parent = subcategory[:1]
        sessionid = f"session-{index + 1}"
        attempt_key = f"attempt-{index + 1}"
        verdict = AttemptVerdict(
            attempt_key=attempt_key,
            sessionid=sessionid,
            completion_status=status,
            task_completed=is_completed,
            completion_analysis="根据最终页面判断任务结果",
            failure_analysis="" if is_completed else "搜索策略选择了错误路径",
            primary_failure_parent_category=parent,
            primary_failure_subcategory=subcategory,
            key_evidence_steps=["step2"],
            confidence=0.9,
            blocker_type=blocker,
        )
        analyses.append(AttemptAnalysis(
            attempt_key=attempt_key,
            instruction_id="instruction-1",
            attempt_index=index + 1,
            sessionid=sessionid,
            execution_status=status,
            execution_class="NORMAL",
            included_in_strategy=True,
            verdict=verdict,
        ))
        progress[attempt_key] = StageProgress(
            stage_name="完成任务" if is_completed else "查找目标",
            stage_order=2 if is_completed else 1,
            evidence_steps=["step2"],
            furthest_anchor="step2",
        )
        stats.valid_attempt_keys.append(attempt_key)
    failure_refs = [
        EvidenceRef(analysis.sessionid, ["step2"])
        for analysis in analyses
        if analysis.execution_status is AttemptStatus.FAILED
    ]
    patterns = [
        FailurePattern(
            pattern_id="pattern-1",
            name="D1 @ 查找目标",
            description="有效失败在查找目标阶段呈现路径选择问题",
            evidence_refs=failure_refs,
            blocker_type=blockers[0] if blockers else "",
        )
    ] if failed else []
    return DiagnosisReport(
        intent_id="intent-1",
        baseline_plan_id="baseline-1",
        attempt_results=[],
        progress_by_attempt=progress,
        failure_patterns=patterns,
        summary="测试诊断",
        evidence_quality=quality,
        attempt_analyses=analyses,
        overall_statistics=stats,
        statistics_by_instruction={"instruction-1": copy.deepcopy(stats)},
        stage_rubric=rubric,
    )


def value_payload(diagnosis, decision="START_RECOVERY", confidence=0.9):
    failed = next(
        analysis for analysis in diagnosis.attempt_analyses
        if analysis.execution_status is AttemptStatus.FAILED
    )
    return {
        "decision": decision,
        "reason": "失败具有明确的策略可干预性，值得进行一次受控验证。",
        "confidence": confidence,
        "repair_potential": "MEDIUM" if decision == "START_RECOVERY" else "UNKNOWN",
        "intervention_rationale": "调整搜索范围和路径检查可能改变后续业务进展。",
        "primary_failure_pattern_id": "pattern-1",
        "primary_hypothesis": "失败来自搜索范围过窄，而不是目标能力缺失。",
        "expected_stage": "完成任务",
        "falsification_conditions": ["调整搜索范围并检查入口后仍无任何业务进展"],
        "evidence_refs": [{
            "sessionid": failed.sessionid,
            "step_ids": ["step2"],
        }],
        "blocker_type": "",
    }


class RecoveryValueAssessorTest(unittest.IsolatedAsyncioTestCase):
    async def test_deterministic_success_and_insufficient_prechecks(self):
        cases = [
            (
                make_diagnosis(completed=2, failed=0),
                RecoveryValueDecision.NO_REPAIR_NEEDED,
                "ALL_PLANNED_ATTEMPTS_COMPLETED",
            ),
            (
                make_diagnosis(
                    completed=1,
                    failed=0,
                    quality="PARTIAL",
                    planned_count=2,
                ),
                RecoveryValueDecision.STOP_RETRYABLE,
                "PARTIAL_BASELINE_ALL_COMPLETED",
            ),
            (
                make_diagnosis(completed=0, failed=0, quality="INSUFFICIENT"),
                RecoveryValueDecision.STOP_RETRYABLE,
                "NO_VALID_BASELINE",
            ),
            (
                make_diagnosis(completed=0, failed=1, quality="CONFLICT"),
                RecoveryValueDecision.MANUAL_REVIEW,
                "BASELINE_CONFLICT",
            ),
        ]
        for diagnosis, decision, finding in cases:
            with self.subTest(finding=finding):
                llm = FakeSDK([])
                result = await RecoveryValueAssessor(llm, "test-model").aassess(diagnosis)
                self.assertEqual(result.decision, decision)
                self.assertIn(finding, result.rule_findings)
                self.assertEqual(llm.requests, [])

    async def test_environment_block_and_mixed_failures_are_separated(self):
        blocked = make_diagnosis(
            failed=2,
            blockers=["LOGIN", "LOGIN"],
            subcategories=["B2", "B2"],
        )
        llm = FakeSDK([])
        result = await RecoveryValueAssessor(llm, "test-model").aassess(blocked)
        self.assertEqual(result.decision, RecoveryValueDecision.STOP_BLOCKED)
        self.assertEqual(result.blocker_type, "LOGIN")
        self.assertEqual(llm.requests, [])

        mixed = make_diagnosis(
            failed=2,
            blockers=["LOGIN", ""],
            subcategories=["B2", "D1"],
        )
        result = await RecoveryValueAssessor(llm, "test-model").aassess(mixed)
        self.assertEqual(result.decision, RecoveryValueDecision.MANUAL_REVIEW)
        self.assertIn("MIXED_ENVIRONMENT_AND_STRATEGY_FAILURES", result.rule_findings)
        self.assertEqual(llm.requests, [])

    async def test_llm_start_recovery_has_one_falsifiable_hypothesis(self):
        diagnosis = make_diagnosis(failed=2)
        original = copy.deepcopy(diagnosis)
        llm = FakeSDK([content_response(value_payload(diagnosis))])
        result = await RecoveryValueAssessor(llm, "test-model").aassess(diagnosis)
        self.assertEqual(result.decision, RecoveryValueDecision.START_RECOVERY)
        self.assertEqual(result.primary_failure_pattern_id, "pattern-1")
        self.assertEqual(result.expected_stage, "完成任务")
        self.assertEqual(result.assessment_mode, "LLM_WITH_RULE_GUARDS")
        self.assertEqual(diagnosis, original)
        request = llm.requests[0]
        self.assertNotIn("tools", request)
        payload = json.loads(request["messages"][1]["content"])
        self.assertNotIn("attempt_results", payload)
        self.assertIn("attempt_analyses", payload)

    async def test_single_instruction_failure_can_start_recovery(self):
        diagnosis = make_diagnosis(failed=1)
        llm = FakeSDK([content_response(value_payload(diagnosis))])
        result = await RecoveryValueAssessor(llm, "test-model").aassess(diagnosis)
        self.assertEqual(result.decision, RecoveryValueDecision.START_RECOVERY)

    async def test_low_confidence_becomes_manual_review(self):
        diagnosis = make_diagnosis(failed=1)
        llm = FakeSDK([
            content_response(value_payload(diagnosis, confidence=0.2)),
        ])
        result = await RecoveryValueAssessor(llm, "test-model").aassess(diagnosis)
        self.assertEqual(result.decision, RecoveryValueDecision.MANUAL_REVIEW)
        self.assertEqual(result.llm_decision, RecoveryValueDecision.START_RECOVERY)
        self.assertIn("LLM_CONFIDENCE_BELOW_THRESHOLD", result.rule_findings)

    async def test_invalid_pattern_is_corrected_before_acceptance(self):
        diagnosis = make_diagnosis(failed=1)
        invalid = value_payload(diagnosis)
        invalid["primary_failure_pattern_id"] = "unknown-pattern"
        llm = FakeSDK([
            content_response(invalid),
            content_response(value_payload(diagnosis)),
        ])
        result = await RecoveryValueAssessor(llm, "test-model").aassess(diagnosis)
        self.assertEqual(result.decision, RecoveryValueDecision.START_RECOVERY)
        self.assertEqual(len(llm.requests), 2)
        self.assertIn(
            "primary_failure_pattern_id",
            llm.requests[1]["messages"][-1]["content"],
        )

    async def test_persistent_invalid_output_returns_manual_review(self):
        diagnosis = make_diagnosis(failed=1)
        invalid = value_payload(diagnosis)
        invalid["evidence_refs"] = [{"sessionid": "unknown", "step_ids": ["step2"]}]
        llm = FakeSDK([content_response(invalid), content_response(invalid)])
        result = await RecoveryValueAssessor(llm, "test-model").aassess(diagnosis)
        self.assertEqual(result.decision, RecoveryValueDecision.MANUAL_REVIEW)
        self.assertIn("LLM_ASSESSMENT_UNAVAILABLE", result.rule_findings)
        self.assertEqual(len(llm.requests), 2)

    async def test_single_b1_cannot_directly_declare_unsolvable(self):
        diagnosis = make_diagnosis(
            failed=1,
            blockers=["CAPABILITY_UNSUPPORTED"],
            subcategories=["B1"],
        )
        unsolvable = value_payload(diagnosis, decision="STOP_UNSOLVABLE")
        unsolvable["blocker_type"] = "CAPABILITY_UNSUPPORTED"
        retryable = value_payload(diagnosis, decision="STOP_RETRYABLE")
        llm = FakeSDK([
            content_response(unsolvable),
            content_response(retryable),
        ])
        result = await RecoveryValueAssessor(llm, "test-model").aassess(diagnosis)
        self.assertEqual(result.decision, RecoveryValueDecision.STOP_RETRYABLE)
        self.assertEqual(len(llm.requests), 2)

    async def test_multiple_consistent_b1_results_can_support_unsolvable(self):
        diagnosis = make_diagnosis(
            failed=2,
            blockers=["CAPABILITY_UNSUPPORTED", "CAPABILITY_UNSUPPORTED"],
            subcategories=["B1", "B1"],
        )
        payload = value_payload(diagnosis, decision="STOP_UNSOLVABLE")
        payload["blocker_type"] = "CAPABILITY_UNSUPPORTED"
        llm = FakeSDK([content_response(payload)])
        result = await RecoveryValueAssessor(llm, "test-model").aassess(diagnosis)
        self.assertEqual(result.decision, RecoveryValueDecision.STOP_UNSOLVABLE)

    async def test_assessment_can_be_persisted(self):
        diagnosis = make_diagnosis(failed=1)
        llm = FakeSDK([content_response(value_payload(diagnosis))])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "recovery_value.json"
            result = await RecoveryValueAssessor(llm, "test-model").aassess(
                diagnosis,
                output_path=output,
            )
            saved = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(saved["decision"], "START_RECOVERY")
        self.assertEqual(
            saved["primary_hypothesis"],
            result.primary_hypothesis,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
