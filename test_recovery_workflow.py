import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from plan_generation_ood import (
    BaselineAnalyzer,
    EvidenceRef,
    ExperienceDraft,
    InitialExperienceError,
    InitialExperienceGenerator,
    InitialExperienceResult,
    RecoveryMemory,
    RecoveryState,
    RecoveryValueAssessor,
    RecoveryWorkflow,
    RecoveryValueDecision,
    StateConflictError,
)
from plan_generation_ood.common.schemas import content_hash
from plan_generation_ood.common.storage import atomic_write_json
from test_baseline_analysis import (
    FakeSDK,
    content_response,
    make_plan,
    make_results,
    progress_payload,
    rubric_payload,
    verdict_payload,
    AttemptStatus,
)
from test_recovery_value import make_diagnosis, value_payload
from test_initial_experience import experience_payload, make_assessment


def diagnosis_for_plan(plan, **kwargs):
    diagnosis = make_diagnosis(**kwargs)
    return replace(
        diagnosis,
        intent_id=plan.intent_id,
        baseline_plan_id=plan.plan_id,
        stage_rubric=replace(diagnosis.stage_rubric, intent_id=plan.intent_id),
    )


def real_model_payloads(diagnosis):
    pattern_id = content_hash({
        "parent": "D",
        "subcategory": "D1",
        "stage_name": "查找目标",
        "blocker_type": "",
    })[:20]
    value = value_payload(diagnosis)
    value["primary_failure_pattern_id"] = pattern_id
    assessment = replace(
        make_assessment(diagnosis),
        primary_failure_pattern_id=pattern_id,
    )
    return value, experience_payload(assessment)


def initial_for_assessment(assessment):
    payload = experience_payload(assessment)
    payload["evidence_refs"] = [
        EvidenceRef(**item) for item in payload["evidence_refs"]
    ]
    return InitialExperienceResult(
        experience=ExperienceDraft(
            experience_id="experience-initial",
            intent_id=assessment.intent_id,
            version=1,
            parent_experience_id=None,
            **payload,
        ),
        source_failure_pattern_id=assessment.primary_failure_pattern_id,
        llm_calls=1,
        prompt_version="initial_experience_v1",
        skill_name="initial_experience",
        skill_version="1.0.0",
        skill_content_hash="skill-hash",
    )


class StaticAnalyzer:
    def __init__(self, diagnosis):
        self.diagnosis = diagnosis
        self.calls = 0

    async def aanalyze(self, output_path, **kwargs):
        self.calls += 1
        atomic_write_json(output_path, self.diagnosis.to_dict())
        return copy.deepcopy(self.diagnosis)


class StaticAssessor:
    def __init__(self, assessment):
        self.assessment = assessment
        self.calls = 0

    async def aassess(self, output_path, **kwargs):
        self.calls += 1
        atomic_write_json(output_path, self.assessment.to_dict())
        return copy.deepcopy(self.assessment)


class StaticGenerator:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = 0

    async def agenerate(self, output_path, **kwargs):
        self.calls += 1
        if self.error is not None:
            raise self.error
        atomic_write_json(output_path, self.result.to_dict())
        return copy.deepcopy(self.result)


class RecoveryWorkflowTest(unittest.IsolatedAsyncioTestCase):
    def real_components(self, sdk):
        return {
            "baseline_analyzer": BaselineAnalyzer(sdk, "test-model"),
            "recovery_value_assessor": RecoveryValueAssessor(sdk, "test-model"),
            "initial_experience_generator": InitialExperienceGenerator(sdk, "test-model"),
        }

    async def test_empty_results_stay_pending_without_model_or_runner(self):
        plan = make_plan()
        analyzer = StaticAnalyzer(diagnosis_for_plan(plan, failed=1))
        with tempfile.TemporaryDirectory() as directory:
            workflow = RecoveryWorkflow(directory, baseline_analyzer=analyzer)
            result = await workflow.arun_fixed_preparation(plan, results=[])
            files = sorted(path.name for path in Path(directory).iterdir())

        self.assertEqual(result.snapshot.state, RecoveryState.BASELINE_PENDING)
        self.assertEqual(result.snapshot.revision, 0)
        self.assertEqual(result.runner_status, "NOT_DISPATCHED")
        self.assertEqual(analyzer.calls, 0)
        self.assertEqual(files, ["state.json"])

    async def test_debug_fixed_preparation_registers_v1_and_pending_plan(self):
        plan = make_plan()
        results = make_results(plan, [AttemptStatus.FAILED])
        diagnosis = diagnosis_for_plan(plan, failed=1)
        value, experience = real_model_payloads(diagnosis)
        sdk = FakeSDK([
            content_response(verdict_payload()),
            content_response(rubric_payload()),
            content_response(progress_payload()),
            content_response(value),
            content_response(experience),
        ])
        with tempfile.TemporaryDirectory() as directory:
            workflow = RecoveryWorkflow(directory, **self.real_components(sdk))
            result = await workflow.arun_fixed_preparation(
                plan,
                results=results,
                budget={"max_experiments": 3, "experiments_used": 0},
            )

            self.assertEqual(result.snapshot.state, RecoveryState.EXPERIENCE_EXPLORING)
            self.assertEqual(result.snapshot.revision, 3)
            self.assertEqual(result.initial_experience.experience.version, 1)
            self.assertEqual(
                result.snapshot.current_experience_id,
                f"{result.initial_experience.experience.experience_id}:version-1",
            )
            self.assertEqual(result.snapshot.allowed_actions, ["AGENT_DECISION_REQUIRED"])
            self.assertEqual(result.runner_status, "NOT_DISPATCHED")
            self.assertEqual(len(sdk.requests), 5)

            memory = RecoveryMemory(directory, plan.intent_id)
            snapshot = memory.recover()
            registered = memory.experiences.load()
            experiment_plan = memory.load_plan()
            journal = memory.journal.load()
            context = memory.build_context(result.diagnosis, result.recovery_value)
            self.assertEqual(len(registered), 1)
            self.assertEqual(registered[0].validation_level, "CANDIDATE")
            self.assertEqual(len(experiment_plan.items), 1)
            self.assertIsNone(experiment_plan.active_item)
            self.assertEqual(experiment_plan.items[0].status.value, "PENDING")
            self.assertEqual(len(journal), 3)
            self.assertEqual(context.current_experience, result.initial_experience.experience)
            self.assertEqual(context.budget["experiments_used"], 0)
            self.assertFalse((Path(directory) / "experiments.jsonl").exists())
            print("\n[s09+s16c 调试状态]", json.dumps(snapshot.to_dict(), ensure_ascii=False, indent=2))
            print("[s09+s16c journal]", [
                f"{item.from_state.value}->{item.to_state.value}" for item in journal
            ])

            resumed = await RecoveryWorkflow(directory).arun_fixed_preparation(plan)
            self.assertEqual(resumed.snapshot.to_dict(), snapshot.to_dict())
            self.assertEqual(len(memory.journal.load()), 3)
            self.assertEqual(len(memory.experiences.load()), 1)
            self.assertEqual(len(sdk.requests), 5)
            self.assertEqual(resumed.reused_artifacts, [])

    async def test_crash_after_journal_resumes_same_transition_without_duplicate(self):
        plan = make_plan()
        results = make_results(plan, [AttemptStatus.FAILED])
        diagnosis = diagnosis_for_plan(plan, failed=1)
        value, experience = real_model_payloads(diagnosis)
        sdk = FakeSDK([
            content_response(verdict_payload()),
            content_response(rubric_payload()),
            content_response(progress_payload()),
            content_response(value),
            content_response(experience),
        ])
        with tempfile.TemporaryDirectory() as directory:
            workflow = RecoveryWorkflow(directory, **self.real_components(sdk))
            with patch(
                "plan_generation_ood.workflow.memory.StateStore.commit",
                side_effect=RuntimeError("模拟 journal 后崩溃"),
            ):
                with self.assertRaisesRegex(RuntimeError, "模拟 journal 后崩溃"):
                    await workflow.arun_fixed_preparation(plan, results=results)

            pending_memory = RecoveryMemory(directory, plan.intent_id)
            self.assertEqual(pending_memory.states.load().state, RecoveryState.BASELINE_PENDING)
            self.assertEqual(len(pending_memory.journal.load()), 1)
            self.assertIsNotNone(pending_memory.pending_transition())

            result = await workflow.arun_fixed_preparation(plan)
            self.assertEqual(result.snapshot.state, RecoveryState.EXPERIENCE_EXPLORING)
            self.assertEqual(len(pending_memory.journal.load()), 3)
            self.assertEqual(len(pending_memory.experiences.load()), 1)
            self.assertEqual(len(sdk.requests), 5)
            self.assertIn("diagnosis.json", result.reused_artifacts)

    async def test_no_repair_needed_is_not_reported_as_validated_success(self):
        plan = make_plan()
        diagnosis = diagnosis_for_plan(plan, completed=1, failed=0)
        assessment = replace(
            make_assessment(diagnosis_for_plan(plan, failed=1)),
            baseline_plan_id=plan.plan_id,
            decision=RecoveryValueDecision.NO_REPAIR_NEEDED,
            primary_failure_pattern_id="",
            primary_hypothesis="",
            expected_stage="",
            falsification_conditions=[],
            evidence_refs=[],
        )
        with tempfile.TemporaryDirectory() as directory:
            result = await RecoveryWorkflow(
                directory,
                baseline_analyzer=StaticAnalyzer(diagnosis),
                recovery_value_assessor=StaticAssessor(assessment),
            ).arun_fixed_preparation(plan, results=make_results(plan, [AttemptStatus.COMPLETED]))
            self.assertEqual(result.snapshot.state, RecoveryState.RECOVERY_VALUE_CHECKED)
            self.assertNotEqual(result.snapshot.state, RecoveryState.SUCCEEDED)
            self.assertEqual(result.snapshot.allowed_actions, [])
            self.assertIsNone(result.initial_experience)
            self.assertFalse((Path(directory) / "initial_experience.json").exists())

    async def test_initial_generation_failure_enters_manual_without_agent_fallback(self):
        plan = make_plan()
        diagnosis = diagnosis_for_plan(plan, failed=1)
        assessment = make_assessment(diagnosis)
        generator = StaticGenerator(error=InitialExperienceError("持续非法输出"))
        with tempfile.TemporaryDirectory() as directory:
            result = await RecoveryWorkflow(
                directory,
                baseline_analyzer=StaticAnalyzer(diagnosis),
                recovery_value_assessor=StaticAssessor(assessment),
                initial_experience_generator=generator,
            ).arun_fixed_preparation(
                plan,
                results=make_results(plan, [AttemptStatus.FAILED]),
            )
            self.assertEqual(result.snapshot.state, RecoveryState.MANUAL_REVIEW)
            self.assertEqual(generator.calls, 1)
            self.assertTrue((Path(directory) / "initial_experience_error.json").is_file())
            self.assertFalse((Path(directory) / "experiences.jsonl").exists())
            self.assertFalse((Path(directory) / "plan.json").exists())

    async def test_pending_manual_exit_journal_resumes_without_regenerating(self):
        plan = make_plan()
        diagnosis = diagnosis_for_plan(plan, failed=1)
        assessment = make_assessment(diagnosis)
        generator = StaticGenerator(error=InitialExperienceError("持续非法输出"))
        with tempfile.TemporaryDirectory() as directory:
            original_commit = RecoveryMemory(directory, plan.intent_id).states.commit

            def crash_on_manual_commit(store, snapshot, **kwargs):
                if snapshot.state is RecoveryState.MANUAL_REVIEW:
                    raise RuntimeError("模拟人工分支 journal 后崩溃")
                return original_commit(snapshot, **kwargs)

            workflow = RecoveryWorkflow(
                directory,
                baseline_analyzer=StaticAnalyzer(diagnosis),
                recovery_value_assessor=StaticAssessor(assessment),
                initial_experience_generator=generator,
            )
            with patch(
                "plan_generation_ood.workflow.memory.StateStore.commit",
                new=crash_on_manual_commit,
            ):
                with self.assertRaisesRegex(RuntimeError, "人工分支"):
                    await workflow.arun_fixed_preparation(
                        plan,
                        results=make_results(plan, [AttemptStatus.FAILED]),
                    )
            memory = RecoveryMemory(directory, plan.intent_id)
            self.assertEqual(memory.states.load().state, RecoveryState.RECOVERY_VALUE_CHECKED)
            self.assertEqual(len(memory.journal.load()), 3)

            result = await RecoveryWorkflow(directory).arun_fixed_preparation(plan)
            self.assertEqual(result.snapshot.state, RecoveryState.MANUAL_REVIEW)
            self.assertEqual(generator.calls, 1)
            self.assertEqual(len(memory.journal.load()), 3)
            self.assertFalse((Path(directory) / "experiences.jsonl").exists())

    async def test_tampered_committed_artifact_is_rejected_on_recovery(self):
        plan = make_plan()
        diagnosis = diagnosis_for_plan(plan, failed=1)
        assessment = replace(
            make_assessment(diagnosis),
            decision=RecoveryValueDecision.STOP_BLOCKED,
        )
        with tempfile.TemporaryDirectory() as directory:
            await RecoveryWorkflow(
                directory,
                baseline_analyzer=StaticAnalyzer(diagnosis),
                recovery_value_assessor=StaticAssessor(assessment),
            ).arun_fixed_preparation(
                plan,
                results=make_results(plan, [AttemptStatus.FAILED]),
            )
            path = Path(directory) / "diagnosis.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["summary"] = "被外部篡改"
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "产物已被修改"):
                RecoveryMemory(directory, plan.intent_id).recover()

    async def test_partial_journal_and_unknown_state_fail_closed(self):
        plan = make_plan()
        with tempfile.TemporaryDirectory() as directory:
            memory = RecoveryMemory(directory, plan.intent_id)
            memory.initialize(plan)
            (Path(directory) / "journal.jsonl").write_text('{"sequence":1', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "部分写入"):
                memory.recover()

        with tempfile.TemporaryDirectory() as directory:
            memory = RecoveryMemory(directory, plan.intent_id)
            memory.initialize(plan)
            path = Path(directory) / "state.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["state"] = "UNKNOWN_FUTURE_STATE"
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "未知状态"):
                memory.recover()

    async def test_persisted_budget_and_baseline_identity_cannot_be_overwritten(self):
        plan = make_plan()
        with tempfile.TemporaryDirectory() as directory:
            memory = RecoveryMemory(directory, plan.intent_id)
            memory.initialize(plan, {"max_experiments": 3})
            with self.assertRaises(StateConflictError):
                memory.initialize(plan, {"max_experiments": 4})
            with self.assertRaises(StateConflictError):
                memory.initialize(replace(plan, plan_id="another-plan"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
