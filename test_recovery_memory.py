import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from plan_generation_ood import (
    ArtifactConflictError,
    AttemptResult,
    AttemptStatus,
    ExperimentCard,
    ExperimentPlan,
    RecoveryContext,
    RecoveryMemory,
    RecoveryMemoryError,
    RecoveryState,
    StateConflictError,
)
from test_baseline_analysis import make_plan
from test_initial_experience import make_assessment
from test_recovery_workflow import diagnosis_for_plan, initial_for_assessment


def make_experience(plan):
    diagnosis = diagnosis_for_plan(plan, failed=1)
    assessment = make_assessment(diagnosis)
    return replace(
        initial_for_assessment(assessment).experience,
        experience_id="experience-root",
    )


class RecoveryMemoryTest(unittest.TestCase):
    def test_experience_versions_are_immutable_traceable_and_idempotent(self):
        plan = make_plan()
        first = make_experience(plan)
        with tempfile.TemporaryDirectory() as directory:
            memory = RecoveryMemory(directory, plan.intent_id)
            record, created = memory.experiences.register(
                first,
                source="FIXED_INITIAL_GENERATOR",
                source_details={"artifact": "initial_experience.json"},
            )
            duplicate, duplicate_created = memory.experiences.register(
                first,
                source="FIXED_INITIAL_GENERATOR",
                source_details={"artifact": "initial_experience.json"},
            )
            second = replace(
                first,
                experience_id="experience-root__v2",
                version=2,
                parent_experience_id=first.experience_id,
                strategy="在首次策略基础上增加完成状态复核。",
            )
            second_record, second_created = memory.experiences.register(
                second,
                source="PATCH_GENERATOR",
            )

            self.assertTrue(created)
            self.assertFalse(duplicate_created)
            self.assertEqual(record.record_hash, duplicate.record_hash)
            self.assertTrue(second_created)
            self.assertEqual(second_record.experience.parent_experience_id, first.experience_id)
            self.assertEqual(len(memory.experiences.load()), 2)
            self.assertEqual(
                memory.experiences.get("experience-root:version-1").experience,
                first,
            )
            with self.assertRaises(StateConflictError):
                memory.experiences.register(
                    replace(first, strategy="同版本不同内容"),
                    source="FIXED_INITIAL_GENERATOR",
                    source_details={"artifact": "initial_experience.json"},
                )

    def test_later_version_without_registered_direct_parent_is_rejected(self):
        plan = make_plan()
        orphan = replace(
            make_experience(plan),
            experience_id="experience-v2",
            version=2,
            parent_experience_id="missing-parent",
        )
        with tempfile.TemporaryDirectory() as directory:
            memory = RecoveryMemory(directory, plan.intent_id)
            with self.assertRaisesRegex(RecoveryMemoryError, "父版本未注册"):
                memory.experiences.register(orphan, source="PATCH_GENERATOR")

    def test_tampered_experience_registry_is_not_rewritten_or_accepted(self):
        plan = make_plan()
        with tempfile.TemporaryDirectory() as directory:
            memory = RecoveryMemory(directory, plan.intent_id)
            memory.experiences.register(make_experience(plan), source="TEST")
            path = Path(directory) / "experiences.jsonl"
            original = path.read_text(encoding="utf-8")
            record = json.loads(original)
            record["experience"]["strategy"] = "篡改后的策略"
            path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(RecoveryMemoryError, "篡改|校验失败"):
                memory.experiences.load()
            self.assertNotEqual(path.read_text(encoding="utf-8"), original)

    def test_experiment_facts_are_exactly_queryable_and_idempotent(self):
        plan = make_plan()
        experience = make_experience(plan)
        request = replace(plan.to_attempt_requests()[0], experience=experience)
        card = ExperimentCard(
            experiment_id="experiment-1",
            intent_id=plan.intent_id,
            hypothesis=experience.hypothesis,
            baseline_plan_id=plan.plan_id,
            experience=experience,
            instruction_ids=[request.instruction_id],
            attempts_per_instruction=1,
            expected_stage=experience.expected_stage,
            falsification_criteria=["没有业务进展"],
        )
        result = AttemptResult(
            request=request,
            status=AttemptStatus.NOT_DISPATCHED,
            task_completed=None,
            trajectory={},
        )
        with tempfile.TemporaryDirectory() as directory:
            memory = RecoveryMemory(directory, plan.intent_id)
            memory.experiences.register(experience, source="TEST")
            planned, created = memory.experiments.record_plan(card)
            planned_duplicate, duplicate_created = memory.experiments.record_plan(card)
            recorded, result_created = memory.experiments.record_attempt("experiment-1", result)
            result_duplicate, result_duplicate_created = memory.experiments.record_attempt(
                "experiment-1",
                result,
            )

            self.assertTrue(created)
            self.assertFalse(duplicate_created)
            self.assertEqual(planned.event_id, planned_duplicate.event_id)
            self.assertTrue(result_created)
            self.assertFalse(result_duplicate_created)
            self.assertEqual(recorded.event_id, result_duplicate.event_id)
            history = memory.experiments.query(experiment_id="experiment-1")
            self.assertEqual(len(history), 2)
            self.assertEqual(history[0].event_type, "ATTEMPT_RESULT_RECORDED")
            self.assertEqual(
                history[0].payload["result"]["status"],
                AttemptStatus.NOT_DISPATCHED.value,
            )
            self.assertIsNone(history[0].payload["result"]["task_completed"])
            with self.assertRaises(StateConflictError):
                memory.experiments.record_attempt(
                    "experiment-1",
                    replace(result, error="同一幂等键的不同结果"),
                )

    def test_attempt_result_must_match_registered_experiment_card(self):
        plan = make_plan()
        experience = make_experience(plan)
        request = replace(plan.to_attempt_requests()[0], experience=experience)
        card = ExperimentCard(
            experiment_id="experiment-1",
            intent_id=plan.intent_id,
            hypothesis=experience.hypothesis,
            baseline_plan_id=plan.plan_id,
            experience=experience,
            instruction_ids=[request.instruction_id],
            attempts_per_instruction=1,
            expected_stage=experience.expected_stage,
            falsification_criteria=["没有业务进展"],
        )
        with tempfile.TemporaryDirectory() as directory:
            memory = RecoveryMemory(directory, plan.intent_id)
            memory.experiences.register(experience, source="TEST")
            result = AttemptResult(
                request=request,
                status=AttemptStatus.FAILED,
                task_completed=False,
            )
            with self.assertRaisesRegex(RecoveryMemoryError, "先登记"):
                memory.experiments.record_attempt("experiment-1", result)
            memory.experiments.record_plan(card)
            other_experience = replace(experience, strategy="未在实验卡中使用的策略")
            mismatched = AttemptResult(
                request=replace(request, experience=other_experience),
                status=AttemptStatus.FAILED,
                task_completed=False,
            )
            with self.assertRaisesRegex(RecoveryMemoryError, "与 ExperimentCard 不一致"):
                memory.experiments.record_attempt("experiment-1", mismatched)

    def test_plan_snapshot_and_context_survive_process_reconstruction(self):
        plan = make_plan()
        experience = make_experience(plan)
        with tempfile.TemporaryDirectory() as directory:
            memory = RecoveryMemory(directory, plan.intent_id)
            snapshot = memory.initialize(plan, {"max_experiments": 3})
            snapshot.current_experience_id = "experience-root:version-1"
            snapshot.current_hypothesis = experience.hypothesis
            from plan_generation_ood.storage import atomic_write_json
            atomic_write_json(Path(directory) / "state.json", snapshot.to_dict())
            memory.experiences.register(experience, source="TEST")

            reconstructed = RecoveryMemory(directory, plan.intent_id)
            context = reconstructed.build_context()
            self.assertEqual(context.intent_id, plan.intent_id)
            self.assertEqual(context.current_experience, experience)
            self.assertEqual(context.budget, {"max_experiments": 3})
            self.assertEqual(context.metadata["revision"], 0)

    def test_plan_snapshot_allows_append_only_changes_but_not_history_rewrite(self):
        baseline = make_plan()
        diagnosis = diagnosis_for_plan(baseline, failed=1)
        assessment = make_assessment(diagnosis)
        experience = make_experience(baseline)
        context = RecoveryContext(
            intent_id=baseline.intent_id,
            state=RecoveryState.EXPERIENCE_EXPLORING,
            diagnosis=diagnosis,
            recovery_value=assessment,
            current_experience=experience,
        )
        experiment_plan = ExperimentPlan.create(context)
        item = experiment_plan.add_item(
            hypothesis=assessment.primary_hypothesis,
            research_question="候选经验能否推动业务阶段？",
            expected_evidence=["到达完成任务阶段"],
            falsification_conditions=list(assessment.falsification_conditions),
            failure_pattern_refs=[assessment.primary_failure_pattern_id],
            evidence_refs=list(assessment.evidence_refs),
            reason="验证计划快照的追加语义",
        )
        original = ExperimentPlan.from_dict(experiment_plan.to_dict())
        with tempfile.TemporaryDirectory() as directory:
            memory = RecoveryMemory(directory, baseline.intent_id)
            memory.save_plan(experiment_plan)
            experiment_plan.activate(
                item.item_id,
                reason="仅在计划测试中验证关联，不下发实验",
                experience_version_id="experience-root:version-1",
                experiment_id="experiment-1",
            )
            memory.save_plan(experiment_plan)
            loaded = memory.load_plan()
            self.assertEqual(len(loaded.changes), 2)
            self.assertEqual(loaded.active_item.item_id, item.item_id)
            with self.assertRaises(ArtifactConflictError):
                memory.save_plan(original)
            self.assertEqual(len(memory.load_plan().changes), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
