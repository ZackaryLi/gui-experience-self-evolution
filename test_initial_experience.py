import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from plan_generation_ood import (
    InitialExperienceError,
    InitialExperienceGenerator,
    RecoveryValueAssessment,
    RecoveryValueAssessor,
    RecoveryValueDecision,
)
from test_recovery_value import (
    FakeSDK,
    content_response,
    make_diagnosis,
    value_payload,
)


def make_assessment(diagnosis):
    return RecoveryValueAssessment(
        intent_id=diagnosis.intent_id,
        baseline_plan_id=diagnosis.baseline_plan_id,
        decision=RecoveryValueDecision.START_RECOVERY,
        reason="存在明确策略可干预性",
        evidence_refs=list(diagnosis.failure_patterns[0].evidence_refs[:1]),
        confidence=0.9,
        repair_potential="MEDIUM",
        intervention_rationale="调整搜索范围和路径检查可以改变业务进展",
        primary_failure_pattern_id="pattern-1",
        primary_hypothesis="失败来自搜索范围过窄，而不是目标能力缺失。",
        expected_stage="完成任务",
        falsification_conditions=["调整搜索范围并检查入口后仍无任何业务进展"],
        llm_decision=RecoveryValueDecision.START_RECOVERY,
    )


def experience_payload(assessment):
    ref = assessment.evidence_refs[0]
    return {
        "hypothesis": assessment.primary_hypothesis,
        "applicable_scope": "目标 App 的搜索页和目标结果页",
        "trigger_conditions": ["首次搜索没有出现目标内容"],
        "strategy": "先检查当前搜索范围和入口，再使用一个同义关键词重新搜索；出现目标后进入详情并完成最终确认。",
        "expected_stage": assessment.expected_stage,
        "evidence_refs": [{
            "sessionid": ref.sessionid,
            "step_ids": list(ref.step_ids),
        }],
        "forbidden_behaviors": ["不检查范围就重复相同关键词"],
        "exit_conditions": ["多种合法入口和关键词均无进展时停止当前假设"],
    }


class InitialExperienceGeneratorTest(unittest.IsolatedAsyncioTestCase):
    async def test_debug_value_assessment_then_initial_experience(self):
        diagnosis = make_diagnosis(failed=2)
        llm = FakeSDK([
            content_response(value_payload(diagnosis)),
            content_response(experience_payload(make_assessment(diagnosis))),
        ])
        assessor = RecoveryValueAssessor(llm, "test-model")
        generator = InitialExperienceGenerator(llm, "test-model")

        # 断点建议：先观察第二层选定假设，再观察固定生成器创建 version=1。
        assessment = await assessor.aassess(diagnosis)
        self.assertEqual(assessment.decision, RecoveryValueDecision.START_RECOVERY)
        result = await generator.agenerate(diagnosis, assessment)

        experience = result.experience
        self.assertEqual(experience.intent_id, diagnosis.intent_id)
        self.assertEqual(experience.version, 1)
        self.assertIsNone(experience.parent_experience_id)
        self.assertTrue(experience.experience_id.startswith("experience-"))
        self.assertEqual(experience.hypothesis, assessment.primary_hypothesis)
        self.assertEqual(experience.expected_stage, assessment.expected_stage)
        self.assertEqual(result.source_failure_pattern_id, "pattern-1")
        self.assertEqual(result.skill_name, "initial_experience")
        self.assertEqual(result.skill_version, "1.0.0")
        self.assertTrue(result.skill_content_hash)
        self.assertEqual(result.llm_calls, 1)
        self.assertIsNone(assessment.initial_experience)
        self.assertEqual(len(llm.requests), 2)
        self.assertTrue(all("tools" not in request for request in llm.requests))
        generator_input = json.loads(llm.requests[1]["messages"][1]["content"])
        self.assertNotIn("attempt_results", generator_input["diagnosis"])
        self.assertIn("OOD 第一条候选经验生成规范", llm.requests[1]["messages"][0]["content"])
        print("\n[s16b 调试决策]", assessment.decision.value, assessment.primary_hypothesis)
        print("[s16b 初步经验]", json.dumps(
            experience.to_dict(),
            ensure_ascii=False,
            indent=2,
        ))

    async def test_non_start_decision_cannot_generate_or_call_llm(self):
        diagnosis = make_diagnosis(failed=1)
        assessment = replace(
            make_assessment(diagnosis),
            decision=RecoveryValueDecision.MANUAL_REVIEW,
        )
        llm = FakeSDK([])
        with self.assertRaises(InitialExperienceError):
            await InitialExperienceGenerator(llm, "test-model").agenerate(
                diagnosis,
                assessment,
            )
        self.assertEqual(llm.requests, [])

    async def test_invalid_evidence_is_corrected_in_isolated_context(self):
        diagnosis = make_diagnosis(failed=1)
        assessment = make_assessment(diagnosis)
        invalid = experience_payload(assessment)
        invalid["evidence_refs"] = [{"sessionid": "unknown", "step_ids": ["step2"]}]
        llm = FakeSDK([
            content_response(invalid),
            content_response(experience_payload(assessment)),
        ])
        result = await InitialExperienceGenerator(llm, "test-model").agenerate(
            diagnosis,
            assessment,
        )
        self.assertEqual(result.llm_calls, 2)
        self.assertEqual(len(llm.requests[1]["messages"]), 4)
        self.assertIn("白名单之外", llm.requests[1]["messages"][-1]["content"])

    async def test_hypothesis_drift_stops_after_bounded_retry(self):
        diagnosis = make_diagnosis(failed=1)
        assessment = make_assessment(diagnosis)
        invalid = experience_payload(assessment)
        invalid["hypothesis"] = "模型自行选择了另一个根因"
        llm = FakeSDK([content_response(invalid), content_response(invalid)])
        with self.assertRaises(InitialExperienceError):
            await InitialExperienceGenerator(llm, "test-model").agenerate(
                diagnosis,
                assessment,
            )
        self.assertEqual(len(llm.requests), 2)

    async def test_invalid_assessment_stage_is_rejected_before_llm(self):
        diagnosis = make_diagnosis(failed=1)
        assessment = replace(make_assessment(diagnosis), expected_stage="不存在阶段")
        llm = FakeSDK([])
        with self.assertRaises(InitialExperienceError):
            await InitialExperienceGenerator(llm, "test-model").agenerate(
                diagnosis,
                assessment,
            )
        self.assertEqual(llm.requests, [])

    async def test_invalid_assessment_evidence_is_rejected_before_llm(self):
        diagnosis = make_diagnosis(failed=1)
        assessment = make_assessment(diagnosis)
        assessment.evidence_refs[0].step_ids[:] = ["step99"]
        llm = FakeSDK([])
        with self.assertRaises(InitialExperienceError):
            await InitialExperienceGenerator(llm, "test-model").agenerate(
                diagnosis,
                assessment,
            )
        self.assertEqual(llm.requests, [])

    async def test_initial_result_can_be_persisted(self):
        diagnosis = make_diagnosis(failed=1)
        assessment = make_assessment(diagnosis)
        llm = FakeSDK([content_response(experience_payload(assessment))])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "initial_experience.json"
            result = await InitialExperienceGenerator(llm, "test-model").agenerate(
                diagnosis,
                assessment,
                output_path=output,
            )
            saved = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(saved["experience"]["version"], 1)
        self.assertIsNone(saved["experience"]["parent_experience_id"])
        self.assertEqual(
            saved["experience"]["experience_id"],
            result.experience.experience_id,
        )
        self.assertEqual(saved["skill_name"], "initial_experience")


if __name__ == "__main__":
    unittest.main(verbosity=2)
