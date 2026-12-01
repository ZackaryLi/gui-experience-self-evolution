import copy
import json
import unittest
from types import SimpleNamespace

from plan_generation_ood import (
    AttemptRequest,
    AttemptResult,
    AttemptStatus,
    DiagnosisReport,
    EvidenceRef,
    ExperienceDraft,
    ExperimentPlan,
    FailurePattern,
    OODPatchGeneratorConfig,
    PatchGenerationError,
    PatchGenerator,
    RecoveryContext,
    RecoveryDecision,
    RecoveryState,
    RecoveryValueAssessment,
    RecoveryValueDecision,
)


class FakeSDK:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.closed = False
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create)
        )

    async def create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        response = self.responses.pop(0)
        message = SimpleNamespace(
            model_dump=lambda exclude_none: copy.deepcopy(response)
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    async def close(self):
        self.closed = True


def content_response(payload):
    return {
        "role": "assistant",
        "content": json.dumps(payload, ensure_ascii=False),
    }


class PatchGeneratorTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.current = ExperienceDraft(
            experience_id="experience-1",
            intent_id="intent-1",
            version=1,
            hypothesis="原搜索策略假设",
            applicable_scope="目标 App 搜索页",
            trigger_conditions=["首次搜索无结果"],
            strategy="重复当前关键词",
            expected_stage="进入目标详情页",
            evidence_refs=[EvidenceRef("baseline-session", ["step2"])],
            forbidden_behaviors=[],
            exit_conditions=["出现明确功能缺失提示"],
        )
        self.diagnosis = DiagnosisReport(
            intent_id="intent-1",
            baseline_plan_id="baseline-1",
            attempt_results=[],
            progress_by_attempt={},
            failure_patterns=[FailurePattern(
                pattern_id="pattern-search",
                name="重复无效搜索",
                description="重复关键词后没有业务进展",
                evidence_refs=[EvidenceRef("baseline-session", ["step2"])],
            )],
            summary="当前经验下仍然重复无效搜索",
        )
        self.feedback = AttemptResult(
            request=AttemptRequest(
                intent_id="intent-1",
                plan_id="baseline-1",
                instruction_id="instruction-1",
                instruction="查找目标内容",
                attempt_index=1,
                idempotency_key="attempt-key-1",
                experience=self.current,
            ),
            status=AttemptStatus.FAILED,
            task_completed=False,
            trajectory={
                "sessionid": "session-current",
                "step1": {"action": "搜索"},
                "step2": {"action": "重复搜索"},
            },
        )

    def make_plan(self, hypothesis="搜索范围过窄"):
        assessment = RecoveryValueAssessment(
            intent_id="intent-1",
            baseline_plan_id="baseline-1",
            decision=RecoveryValueDecision.START_RECOVERY,
            reason="存在策略可干预性",
            evidence_refs=[EvidenceRef("baseline-session", ["step2"])],
        )
        context = RecoveryContext(
            intent_id="intent-1",
            state=RecoveryState.EXPERIENCE_EXPLORING,
            recovery_value=assessment,
        )
        plan = ExperimentPlan.create(context)
        item = plan.add_item(
            hypothesis=hypothesis,
            research_question="调整搜索范围后能否出现目标结果？",
            expected_evidence=["出现目标结果并进入详情页"],
            falsification_conditions=["所有合法范围均无相关结果"],
            failure_pattern_refs=["pattern-search"],
            evidence_refs=[EvidenceRef("baseline-session", ["step2"])],
            reason="当前失败锚点位于搜索阶段",
        )
        plan.activate(
            item.item_id,
            reason="优先验证搜索范围假设",
            experience_version_id="experience-1:version-1",
            experiment_id="experiment-2",
        )
        return plan

    def valid_payload(self, hypothesis="搜索范围过窄"):
        return {
            "hypothesis": hypothesis,
            "applicable_scope": "目标 App 搜索页",
            "trigger_conditions": ["首次搜索无结果"],
            "strategy": "检查搜索范围后，更换一个同义关键词",
            "expected_stage": "进入目标详情页",
            "evidence_refs": [{
                "sessionid": "session-current",
                "step_ids": ["step2"],
            }],
            "forbidden_behaviors": ["重复相同关键词"],
            "exit_conditions": ["出现明确功能缺失提示"],
            "change_summary": "将重复搜索改为检查范围后替换关键词",
        }

    async def generate(self, plan, llm, mode=RecoveryDecision.REVISE_EXPERIENCE,
                       feedback=None, current=None, config=None):
        generator = PatchGenerator(
            llm_agent=llm,
            model="test-model",
            config=config,
        )
        return await generator.agenerate(
            plan=plan,
            diagnosis=self.diagnosis,
            current_experience=current or self.current,
            experiment_feedback=[self.feedback] if feedback is None else feedback,
            mode=mode,
            version_diff={"strategy": "当前策略需要围绕失败锚点调整"},
        )

    async def test_revision_uses_fresh_context_and_creates_child_version(self):
        llm = FakeSDK([content_response(self.valid_payload())])
        plan = self.make_plan()
        result = await self.generate(plan, llm)

        self.assertEqual(result.experience.version, 2)
        self.assertEqual(result.experience.parent_experience_id, "experience-1")
        self.assertNotEqual(result.experience.experience_id, "experience-1")
        self.assertEqual(result.experience.hypothesis, "搜索范围过窄")
        self.assertEqual(result.plan_item_id, plan.active_item.item_id)
        self.assertEqual(result.llm_calls, 1)
        self.assertEqual(len(llm.requests), 1)
        request = llm.requests[0]
        self.assertNotIn("tools", request)
        self.assertEqual([message["role"] for message in request["messages"]], [
            "system",
            "user",
        ])
        self.assertNotIn("主 Agent 无关对话", json.dumps(request, ensure_ascii=False))
        self.assertEqual(request["model"], "test-model")
        self.assertFalse(llm.closed)
        json.dumps(result.to_dict(), ensure_ascii=False)

    async def test_active_plan_item_is_required(self):
        plan = self.make_plan()
        item = plan.active_item
        plan.conclude(
            item.item_id,
            "INCONCLUSIVE",
            "结果不确定",
            [EvidenceRef("session-current", ["step2"])],
        )
        llm = FakeSDK([content_response(self.valid_payload())])
        with self.assertRaises(PatchGenerationError):
            await self.generate(plan, llm)
        self.assertEqual(llm.requests, [])

    async def test_current_version_must_match_active_plan_link(self):
        plan = self.make_plan()
        from dataclasses import replace

        current = replace(self.current, version=2)
        llm = FakeSDK([content_response(self.valid_payload())])
        with self.assertRaises(PatchGenerationError):
            await self.generate(plan, llm, current=current)
        self.assertEqual(llm.requests, [])

    async def test_new_direction_requires_refuted_hypothesis(self):
        plan = self.make_plan()
        llm = FakeSDK([content_response(self.valid_payload())])
        with self.assertRaises(PatchGenerationError):
            await self.generate(plan, llm, mode=RecoveryDecision.PROPOSE_EXPERIENCE)
        self.assertEqual(llm.requests, [])

    async def test_new_direction_after_refutation_creates_child_version(self):
        plan = self.make_plan()
        old_item = plan.active_item
        plan.conclude(
            old_item.item_id,
            "REFUTED",
            "调整搜索范围后仍无进展",
            [EvidenceRef("session-current", ["step2"])],
        )
        new_item = plan.add_item(
            hypothesis="功能入口理解错误",
            research_question="更换功能入口能否到达目标页面？",
            expected_evidence=["进入目标功能页"],
            falsification_conditions=["所有合法入口均无法到达"],
            failure_pattern_refs=["pattern-search"],
            evidence_refs=[EvidenceRef("baseline-session", ["step2"])],
            reason="搜索范围方向已被否定",
            parent_item_id=old_item.item_id,
        )
        plan.activate(
            new_item.item_id,
            reason="开始验证新的入口假设",
            experience_version_id="experience-1:version-1",
            experiment_id="experiment-3",
        )
        llm = FakeSDK([content_response(self.valid_payload("功能入口理解错误"))])
        result = await self.generate(
            plan,
            llm,
            mode=RecoveryDecision.PROPOSE_EXPERIENCE,
        )

        self.assertEqual(result.mode, RecoveryDecision.PROPOSE_EXPERIENCE)
        self.assertEqual(result.experience.version, 2)
        self.assertEqual(result.experience.parent_experience_id, "experience-1")
        request_text = json.dumps(llm.requests[0], ensure_ascii=False)
        self.assertIn("搜索范围过窄", request_text)
        self.assertIn("功能入口理解错误", request_text)

    async def test_infrastructure_only_feedback_is_rejected(self):
        invalid = copy.deepcopy(self.feedback)
        invalid.status = AttemptStatus.DEVICE_ERROR
        invalid.trajectory["sessionid"] = "device-error-session"
        llm = FakeSDK([content_response(self.valid_payload())])
        with self.assertRaises(PatchGenerationError):
            await self.generate(self.make_plan(), llm, feedback=[invalid])
        self.assertEqual(llm.requests, [])

    async def test_mixed_feedback_excludes_infrastructure_observations(self):
        invalid = copy.deepcopy(self.feedback)
        invalid.status = AttemptStatus.RUNNER_ERROR
        invalid.trajectory["sessionid"] = "private-runner-session"
        llm = FakeSDK([content_response(self.valid_payload())])
        result = await self.generate(
            self.make_plan(),
            llm,
            feedback=[invalid, self.feedback],
        )

        self.assertEqual(result.llm_calls, 1)
        request_text = json.dumps(llm.requests[0], ensure_ascii=False)
        self.assertNotIn("private-runner-session", request_text)
        self.assertIn("session-current", request_text)

    async def test_invalid_evidence_is_corrected_in_same_isolated_conversation(self):
        invalid = self.valid_payload()
        invalid["evidence_refs"] = [{
            "sessionid": "unknown-session",
            "step_ids": ["step9"],
        }]
        llm = FakeSDK([
            content_response(invalid),
            content_response(self.valid_payload()),
        ])
        result = await self.generate(self.make_plan(), llm)

        self.assertEqual(result.llm_calls, 2)
        self.assertEqual(len(llm.requests), 2)
        self.assertEqual([message["role"] for message in llm.requests[1]["messages"]], [
            "system",
            "user",
            "assistant",
            "user",
        ])
        self.assertIn("不存在的证据", llm.requests[1]["messages"][-1]["content"])

    async def test_invalid_schema_stops_after_configured_attempts(self):
        llm = FakeSDK([
            content_response({"hypothesis": "搜索范围过窄"}),
            content_response({"hypothesis": "搜索范围过窄"}),
        ])
        with self.assertRaises(PatchGenerationError):
            await self.generate(self.make_plan(), llm)
        self.assertEqual(len(llm.requests), 2)

    async def test_tool_calls_are_not_available_and_are_rejected(self):
        tool_response = {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "call-1", "type": "function"}],
        }
        llm = FakeSDK([tool_response, content_response(self.valid_payload())])
        result = await self.generate(self.make_plan(), llm)

        self.assertEqual(result.llm_calls, 2)
        self.assertNotIn("tools", llm.requests[0])
        self.assertIn("不允许工具调用", llm.requests[1]["messages"][-1]["content"])

    async def test_hypothesis_drift_is_rejected(self):
        llm = FakeSDK([
            content_response(self.valid_payload("另一个未经选择的假设"))
        ])
        with self.assertRaises(PatchGenerationError):
            await self.generate(
                self.make_plan(),
                llm,
                config=OODPatchGeneratorConfig(max_invalid_responses=1),
            )
        self.assertEqual(len(llm.requests), 1)

    async def generate_with_default_skill(self, llm, config=None):
        from plan_generation_ood import SkillLoader

        loader = SkillLoader()
        generator = PatchGenerator(
            llm_agent=llm,
            model="test-model",
            config=config,
            skill_loader=loader,
        )
        result = await generator.agenerate(
            plan=self.make_plan(),
            diagnosis=self.diagnosis,
            current_experience=self.current,
            experiment_feedback=[self.feedback],
            mode=RecoveryDecision.REVISE_EXPERIENCE,
            version_diff={"strategy": "使用版本化 Skill 修订"},
        )
        return result, loader

    async def test_patch_generator_uses_and_records_versioned_skill(self):
        llm = FakeSDK([content_response(self.valid_payload())])
        result, loader = await self.generate_with_default_skill(llm)
        document = loader.load("experience_revision")

        self.assertEqual(result.skill_name, "experience_revision")
        self.assertEqual(result.skill_version, "1.1.0")
        self.assertEqual(result.skill_content_hash, document.content_hash)
        system_content = llm.requests[0]["messages"][0]["content"]
        self.assertIn("OOD 经验修订规范", system_content)
        self.assertIn("change_summary", system_content)
        self.assertNotIn("tools", llm.requests[0])

    async def test_skill_cannot_bypass_evidence_validation(self):
        invalid = self.valid_payload()
        invalid["evidence_refs"] = [{
            "sessionid": "unknown-skill-session",
            "step_ids": [],
        }]
        llm = FakeSDK([content_response(invalid)])
        with self.assertRaises(PatchGenerationError):
            await self.generate_with_default_skill(
                llm,
                config=OODPatchGeneratorConfig(max_invalid_responses=1),
            )
        self.assertEqual(len(llm.requests), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
