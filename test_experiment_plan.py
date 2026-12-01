import copy
import json
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

from plan_generation_ood import (
    EvidenceRef,
    ExperimentPlan,
    ExperimentPlanError,
    ExperimentPlanStatus,
    RecoveryContext,
    RecoveryState,
    RecoveryValueAssessment,
    RecoveryValueDecision,
)


class ExperimentPlanTest(unittest.TestCase):
    def setUp(self):
        self.assessment = RecoveryValueAssessment(
            intent_id="intent-1",
            baseline_plan_id="baseline-1",
            decision=RecoveryValueDecision.START_RECOVERY,
            reason="存在可干预的搜索策略失败",
            evidence_refs=[EvidenceRef("baseline-session", ["step2"])],
        )
        self.context = RecoveryContext(
            intent_id="intent-1",
            state=RecoveryState.EXPERIENCE_EXPLORING,
            recovery_value=self.assessment,
        )
        self.evidence = [EvidenceRef("baseline-session", ["step2"])]
        self.result_evidence = [EvidenceRef("experiment-session", ["step3"])]

    def make_plan(self):
        return ExperimentPlan.create(self.context)

    def add_item(self, plan, hypothesis="Search Scope Too Narrow", **kwargs):
        return plan.add_item(
            hypothesis=hypothesis,
            research_question="调整搜索范围后能否出现目标结果？",
            expected_evidence=["出现目标结果并进入详情页"],
            falsification_conditions=["多种合法搜索范围都没有相关结果"],
            failure_pattern_refs=["pattern-search-1"],
            evidence_refs=self.evidence,
            reason="基线显示重复搜索没有业务进展",
            **kwargs,
        )

    def activate(self, plan, item_id):
        return plan.activate(
            item_id=item_id,
            reason="选择当前信息收益最高的假设",
            experience_version_id="experience-1:version-1",
            experiment_id="experiment-1",
        )

    def test_create_requires_exploring_state_and_start_recovery(self):
        invalid_contexts = [
            replace(self.context, state=RecoveryState.BASELINE_ANALYZED),
            replace(self.context, recovery_value=None),
            replace(
                self.context,
                recovery_value=replace(
                    self.assessment,
                    decision=RecoveryValueDecision.NO_REPAIR_NEEDED,
                ),
            ),
            replace(
                self.context,
                recovery_value=replace(self.assessment, intent_id="intent-2"),
            ),
        ]
        for context in invalid_contexts:
            with self.subTest(context=context), self.assertRaises(ExperimentPlanError):
                ExperimentPlan.create(context)
        self.assertEqual(self.make_plan().intent_id, "intent-1")

    def test_add_item_validates_evidence_and_records_change(self):
        plan = self.make_plan()
        item = self.add_item(plan)

        self.assertEqual(item.status, ExperimentPlanStatus.PENDING)
        self.assertEqual(len(plan.changes), 1)
        self.assertEqual(plan.changes[0].change_type, "ADDED")
        self.assertEqual(plan.changes[0].sequence, 1)
        self.assertEqual(plan.changes[0].to_status, ExperimentPlanStatus.PENDING)
        self.assertEqual(item.hypothesis, "Search Scope Too Narrow")
        json.dumps(plan.to_dict(), ensure_ascii=False)

        with self.assertRaises(ExperimentPlanError):
            plan.add_item(
                hypothesis="缺少证据的假设",
                research_question="是否可验证？",
                expected_evidence=[],
                falsification_conditions=["没有进展"],
                failure_pattern_refs=["pattern-1"],
                evidence_refs=self.evidence,
                reason="验证必填字段",
            )
        with self.assertRaises(ExperimentPlanError):
            plan.add_item(
                hypothesis="缺少证据的假设",
                research_question="是否可验证？",
                expected_evidence=["出现结果"],
                falsification_conditions=["没有进展"],
                failure_pattern_refs=["pattern-1"],
                evidence_refs=[],
                reason="验证必填字段",
            )

    def test_activate_requires_links_and_allows_only_one_active(self):
        plan = self.make_plan()
        first = self.add_item(plan)
        second = self.add_item(plan, hypothesis="功能入口理解错误")

        with self.assertRaises(ExperimentPlanError):
            plan.activate(first.item_id, "缺少关联 ID", "", "experiment-1")
        active = self.activate(plan, first.item_id)
        self.assertEqual(active.status, ExperimentPlanStatus.ACTIVE)
        self.assertEqual(active.experience_version_id, "experience-1:version-1")
        self.assertEqual(active.experiment_id, "experiment-1")
        self.assertEqual(plan.active_item.item_id, first.item_id)
        with self.assertRaises(ExperimentPlanError):
            self.activate(plan, second.item_id)
        self.assertEqual(plan.changes[-1].change_type, "ACTIVATED")
        self.assertEqual(plan.changes[-1].experiment_id, "experiment-1")

    def test_terminal_conclusion_requires_result_evidence_and_is_final(self):
        plan = self.make_plan()
        item = self.add_item(plan)
        self.activate(plan, item.item_id)

        with self.assertRaises(ExperimentPlanError):
            plan.conclude(
                item.item_id,
                ExperimentPlanStatus.SUPPORTED,
                "结果支持假设",
                [],
            )
        with self.assertRaises(ExperimentPlanError):
            plan.conclude(
                item.item_id,
                ExperimentPlanStatus.SUPPORTED,
                "",
                self.result_evidence,
            )
        concluded = plan.conclude(
            item.item_id,
            ExperimentPlanStatus.SUPPORTED,
            "进入目标详情页，结果支持当前假设",
            self.result_evidence,
        )
        self.assertEqual(concluded.status, ExperimentPlanStatus.SUPPORTED)
        self.assertEqual(concluded.result_evidence_refs, self.result_evidence)
        self.assertIsNone(plan.active_item)
        with self.assertRaises(ExperimentPlanError):
            self.activate(plan, item.item_id)
        with self.assertRaises(ExperimentPlanError):
            plan.conclude(
                item.item_id,
                ExperimentPlanStatus.REFUTED,
                "不能覆盖已有结论",
                self.result_evidence,
            )

    def test_inconclusive_cannot_become_supported(self):
        plan = self.make_plan()
        item = self.add_item(plan)
        self.activate(plan, item.item_id)
        concluded = plan.conclude(
            item.item_id,
            ExperimentPlanStatus.INCONCLUSIVE,
            "执行超时，不能判断假设是否成立",
            [EvidenceRef("timeout-session")],
        )

        self.assertEqual(concluded.status, ExperimentPlanStatus.INCONCLUSIVE)
        with self.assertRaises(ExperimentPlanError):
            plan.conclude(
                item.item_id,
                ExperimentPlanStatus.SUPPORTED,
                "不能把不确定改成支持",
                self.result_evidence,
            )
        with self.assertRaises(ExperimentPlanError):
            plan.conclude(
                item.item_id,
                ExperimentPlanStatus.ACTIVE,
                "非法目标状态",
                self.result_evidence,
            )

    def test_refuted_normalized_duplicate_is_rejected(self):
        plan = self.make_plan()
        item = self.add_item(plan, hypothesis="  Search   Scope Too Narrow  ")
        self.activate(plan, item.item_id)
        plan.conclude(
            item.item_id,
            ExperimentPlanStatus.REFUTED,
            "调整范围后仍无任何业务进展",
            self.result_evidence,
        )

        with self.assertRaises(ExperimentPlanError):
            self.add_item(plan, hypothesis="search scope too narrow")
        with self.assertRaises(ExperimentPlanError):
            self.add_item(
                plan,
                hypothesis="SEARCH SCOPE TOO NARROW",
                parent_item_id=item.item_id,
            )

    def test_repeat_of_supported_hypothesis_requires_direct_parent(self):
        plan = self.make_plan()
        item = self.add_item(plan)
        self.activate(plan, item.item_id)
        plan.conclude(
            item.item_id,
            ExperimentPlanStatus.SUPPORTED,
            "首次实验获得支持，仍需重复验证",
            self.result_evidence,
        )

        with self.assertRaises(ExperimentPlanError):
            self.add_item(plan)
        repeated = self.add_item(plan, parent_item_id=item.item_id)
        self.assertEqual(repeated.parent_item_id, item.item_id)
        self.assertEqual(repeated.status, ExperimentPlanStatus.PENDING)

        other = self.make_plan()
        parent = self.add_item(other)
        with self.assertRaises(ExperimentPlanError):
            other.add_item(
                hypothesis="新的后续方向",
                research_question="是否可验证？",
                expected_evidence=["新证据"],
                falsification_conditions=["没有新证据"],
                failure_pattern_refs=["pattern-2"],
                evidence_refs=self.evidence,
                reason="父项目尚未终结",
                parent_item_id=parent.item_id,
            )

    def test_blocked_item_cannot_be_reopened(self):
        plan = self.make_plan()
        item = self.add_item(plan)
        blocked = plan.block(item.item_id, "当前账号未登录")

        self.assertEqual(blocked.status, ExperimentPlanStatus.BLOCKED)
        self.assertEqual(blocked.conclusion_reason, "当前账号未登录")
        self.assertEqual(blocked.result_evidence_refs, [])
        with self.assertRaises(ExperimentPlanError):
            self.activate(plan, item.item_id)
        with self.assertRaises(ExperimentPlanError):
            plan.block(item.item_id, "不能重复阻断")

    def test_items_are_immutable_to_direct_status_writes(self):
        plan = self.make_plan()
        item = self.add_item(plan)
        with self.assertRaises(FrozenInstanceError):
            item.status = ExperimentPlanStatus.SUPPORTED
        self.assertEqual(plan.get_item(item.item_id).status, ExperimentPlanStatus.PENDING)

    def test_save_load_round_trip_preserves_state_and_changes(self):
        plan = self.make_plan()
        concluded = self.add_item(plan)
        self.activate(plan, concluded.item_id)
        plan.conclude(
            concluded.item_id,
            ExperimentPlanStatus.REFUTED,
            "假设已被当前实验否定",
            self.result_evidence,
        )
        pending = self.add_item(plan, hypothesis="完成验证条件不准确")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiment_plan.json"
            plan.save(path)
            loaded = ExperimentPlan.load(path)
            temporary_files = list(path.parent.glob("*.tmp"))

        self.assertEqual(loaded.to_dict(), plan.to_dict())
        self.assertEqual(loaded.get_item(pending.item_id).status, ExperimentPlanStatus.PENDING)
        self.assertEqual(len(loaded.changes), 4)
        self.assertIsNone(loaded.active_item)
        self.assertEqual(temporary_files, [])

    def test_corrupt_file_fails_without_resetting_content(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "experiment_plan.json"
            path.write_text("{not-json", encoding="utf-8")
            with self.assertRaises(ExperimentPlanError):
                ExperimentPlan.load(path)
            self.assertEqual(path.read_text(encoding="utf-8"), "{not-json")

    def test_snapshot_with_multiple_active_items_is_rejected(self):
        plan = self.make_plan()
        first = self.add_item(plan)
        second = self.add_item(plan, hypothesis="另一个待验证假设")
        payload = copy.deepcopy(plan.to_dict())
        for raw_item in payload["items"]:
            raw_item["status"] = "ACTIVE"
            raw_item["experience_version_id"] = "experience:version"
            raw_item["experiment_id"] = f"experiment-{raw_item['item_id']}"

        with self.assertRaises(ExperimentPlanError):
            ExperimentPlan.from_dict(payload)
        self.assertEqual(plan.get_item(first.item_id).status, ExperimentPlanStatus.PENDING)
        self.assertEqual(plan.get_item(second.item_id).status, ExperimentPlanStatus.PENDING)

    def test_snapshot_with_tampered_hypothesis_key_is_rejected(self):
        plan = self.make_plan()
        self.add_item(plan)
        payload = plan.to_dict()
        payload["items"][0]["hypothesis_key"] = "tampered"
        with self.assertRaises(ExperimentPlanError):
            ExperimentPlan.from_dict(payload)


if __name__ == "__main__":
    unittest.main(verbosity=2)
