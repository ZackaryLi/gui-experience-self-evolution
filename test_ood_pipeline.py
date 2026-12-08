"""OODPipeline 完整管线回归测试。

FakeSDK + FakeDeviceRunner + Static 分析组件全程离线；
分诊段用真实实现（零 LLM、确定性），价值判断与编排段注入替身。
"""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from plan_generation_ood import OODPipeline, content_hash
from plan_generation_ood.workflow.ood_pipeline import OODPipelineError
from plan_generation_ood.common.storage import atomic_write_json
from test_intent_orchestrator import (
    CANDIDATE_RECORD,
    KEY,
    FakeDeviceRunner,
    agent_decision,
    make_intent_dir,
    patch_payload,
    static_components,
)
from test_intent_orchestrator import content_response as orchestrator_content_response
from test_baseline_analysis import content_response, verdict_payload
from test_initial_experience import make_assessment
from test_patch_generator import FakeSDK
from test_recovery_agent_debug import tool_response
from test_recovery_workflow import diagnosis_for_plan, initial_for_assessment


def make_input_file(root: Path, records=None) -> Path:
    """构造路由管线格式的 OOD 意图轨迹输入（JSON 数组）。"""
    if records is None:
        records = [dict(
            CANDIDATE_RECORD,
            cluster_effectiveness={"is_match": True},
            verdict={
                "completion_status": "failed",
                "task_completed": False,
                # D 类执行规划问题主导，才会通过分诊成为 EXPLORABLE。
                "primary_failure_parent_category": "D",
                "primary_failure_subcategory": "D1",
                "confidence": 0.9,
            },
            step1={"thought": "开始", "action": "打开页面", "manager_action": "", "role": ""},
            step2={"thought": "继续", "action": "点击目标", "manager_action": "", "role": ""},
        )]
    # loader 要求 cluster_effectiveness.is_match=true 才会进入意图分组。
    for record in records:
        record.setdefault("cluster_effectiveness", {"is_match": True})
    input_file = root / "input.json"
    input_file.write_text(
        json.dumps(records, ensure_ascii=False), encoding="utf-8"
    )
    return input_file


class FakeChatLLM:
    """batch_value 段的 LLMAgent 替身：返回可通过 _parse_assessment 的完整决策。"""

    def __init__(self, decision="RUN_BASELINE"):
        self.calls = 0
        self.decision = decision

    async def ainvoke(self, prompt, temperature=None, count_usage=False):
        self.calls += 1
        payload = {
            "decision": self.decision,
            "confidence": 0.9,
            "reason": "存在明确可干预的失败模式",
            "information_value": "HIGH",
            "repair_potential": "MEDIUM",
            "blocker_type": "",
            "evidence_refs": [
                {"sessionid": "source-1", "step_ids": ["step2"]},
            ],
        }
        return json.dumps(payload, ensure_ascii=False)

    async def close(self):
        pass


class PipelineSDK:
    """按 system prompt 内容动态分发的 FakeSDK。

    固定响应序列无法覆盖第二层价值判断：其 primary_failure_pattern_id
    是诊断失败模式的内容哈希（依赖 Verdict 输出），测试无法预知——
    必须从 prompt 输入里解析真实的 pattern_id 与阶段名再回填。
    """

    def __init__(self, baseline_attempts=2):
        self.baseline_attempts = baseline_attempts
        self.requests = []
        self.closed = False
        self.responses = []  # 追加响应（submit/verdict/决策按序消费）
        self._responses_iter = iter(self.responses)
        from types import SimpleNamespace

        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def append(self, response):
        self.responses.append(response)

    async def _create(self, **kwargs):
        import copy

        self.requests.append(copy.deepcopy(kwargs))
        system_prompt = kwargs["messages"][0]["content"]
        user_payload = kwargs["messages"][-1]["content"]
        if "任务完成判定器" in system_prompt:
            # Verdict 一律动态判定：基线 attempt（trajectory 里 sessionid 以
            # "session-" 开头的来自 FakeRunner，且 experience 为空）判 failed，
            # 携带候选经验的实验 attempt 判 completed。
            response = content_response(verdict_payload(status=self._verdict_status(user_payload)))
        elif "阶段定义器" in system_prompt:
            from test_baseline_analysis import rubric_payload

            response = content_response(rubric_payload())
        elif "业务进度分析器" in system_prompt:
            from test_baseline_analysis import progress_payload

            progress = progress_payload(
                stage="完成任务" if self._verdict_status(user_payload) == "completed" else "查找目标"
            )
            progress["first_deviation_step"] = None
            response = content_response(progress)
        elif "价值评估器" in system_prompt or "修复价值" in system_prompt:
            response = self._value_response(user_payload)
        elif "候选经验生成器" in system_prompt:
            response = self._initial_experience_response(user_payload)
        else:
            # Agent 主循环：按追加序列消费（tool_calls / 决策）。
            if not self.responses:
                raise AssertionError("FakeSDK 响应序列耗尽")
            response = self.responses.pop(0)
        from types import SimpleNamespace

        message = SimpleNamespace(
            model_dump=lambda exclude_none: copy.deepcopy(response)
        )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    @staticmethod
    def _verdict_status(user_payload) -> str:
        """按轨迹特征判定 Verdict：无经验基线 → failed；携带经验实验 → completed。

        FakeRunner 注入的 plan_text 非空即为实验 attempt（RunnerAdapter 会把
        经验拼进 plan_text）；基线 attempt 的 plan 为空串。
        """
        from plan_generation_ood.llm import extract_json

        payload = extract_json(user_payload, default=None)
        if isinstance(payload, dict):
            trajectory = payload.get("trajectory") or payload
            if isinstance(trajectory, dict):
                plan = str(trajectory.get("plan", "") or "")
                if plan.strip():
                    return "completed"
        return "failed"

    def _initial_experience_response(self, user_payload):
        """初版经验生成：hypothesis/expected_stage 从第二层结论回填，
        evidence 从 allowed_evidence_refs 白名单取，保证与第二层一致。"""
        from plan_generation_ood.llm import extract_json

        payload = extract_json(user_payload, default=None) or {}
        recovery_value = payload.get("recovery_value") or {}
        hypothesis = recovery_value.get("primary_hypothesis", "失败来自搜索范围过窄。")
        expected_stage = recovery_value.get("expected_stage", "完成任务")
        allowed = payload.get("allowed_evidence_refs") or [
            {"sessionid": "source-1", "step_ids": ["step2"]}
        ]
        evidence = [
            {
                "sessionid": ref["sessionid"],
                "step_ids": sorted(set(ref.get("step_ids") or ["step2"])),
            }
            for ref in allowed
        ]
        body = {
            "hypothesis": hypothesis,
            "applicable_scope": "目标 App 的搜索页和目标结果页",
            "trigger_conditions": ["首次搜索没有出现目标内容"],
            "strategy": "先检查当前搜索范围和入口，再使用一个同义关键词重新搜索。",
            "expected_stage": expected_stage,
            "evidence_refs": evidence,
            "forbidden_behaviors": ["不检查范围就重复相同关键词"],
            "exit_conditions": ["多种合法入口和关键词均无进展时停止当前假设"],
        }
        return content_response(body)

    def _value_response(self, user_payload):
        """从第二层 prompt 的输入里解析诊断 JSON，回填真实 pattern/阶段/sessionid。"""
        from plan_generation_ood.llm import extract_json

        payload = extract_json(user_payload, default=None)
        pattern_id = "pattern-1"
        stage = "完成任务"
        sessionid = "source-1"
        step_ids = ["step2"]
        if isinstance(payload, dict):
            diagnosis = payload.get("diagnosis") or payload
            if isinstance(diagnosis, dict):
                patterns = diagnosis.get("failure_patterns")
                if patterns:
                    pattern_id = patterns[0]["pattern_id"]
                    refs = patterns[0].get("evidence_refs") or []
                    if refs:
                        sessionid = refs[0]["sessionid"]
                        step_ids = list(refs[0].get("step_ids") or ["step2"])
                rubric = diagnosis.get("stage_rubric")
                if isinstance(rubric, dict) and rubric.get("stages"):
                    stage = rubric["stages"][-1]["stage_name"]
        body = {
            "decision": "START_RECOVERY",
            "reason": "失败具有明确的策略可干预性，值得进行一次受控验证。",
            "confidence": 0.9,
            "repair_potential": "MEDIUM",
            "intervention_rationale": "调整搜索范围和路径检查可能改变后续业务进展。",
            "primary_failure_pattern_id": pattern_id,
            "primary_hypothesis": "失败来自搜索范围过窄，而不是目标能力缺失。",
            "expected_stage": stage,
            "falsification_conditions": ["调整搜索范围并检查入口后仍无任何业务进展"],
            "evidence_refs": [{"sessionid": sessionid, "step_ids": step_ids}],
            "blocker_type": "",
        }
        return content_response(body)

    async def close(self):
        self.closed = True


def agent_decision_call():
    return content_response({
        "decision": "ACCEPT_EXPERIENCE",
        "reason": "实验反馈显示经验有效",
        "evidence_refs": [{"sessionid": "session-1", "step_ids": ["step2"]}],
        "conclusion": "SUPPORTED",
        "hypothesis": None,
    })


def build_pipeline(root: Path, agent_llm=None, chat_llm=None, runner=None, **kwargs):
    """构造注入替身的完整管线（model 固定测试值）。"""
    return OODPipeline(
        output_dir=root / "ood_run",
        model=kwargs.pop("model", "test-model"),
        chat_llm=chat_llm or FakeChatLLM(),
        agent_llm=agent_llm,
        runner=runner,
        execution_authorized=runner is not None,
        **kwargs,
    )


def build_agent_llm(intent_key=KEY, baseline_attempts=2):
    """构造 Agent 段的动态 FakeSDK，并预置实验阶段的响应序列。

    固定组件按 system prompt 动态分发（Verdict/Rubric/进度/第二层价值）；
    Agent 主循环的 tool_calls 与最终决策按追加序列消费。
    """
    sdk = PipelineSDK(baseline_attempts=baseline_attempts)
    sdk.append(tool_response("call-1", "submit_experiment", {
        "intent_id": intent_key.intent_id,
        "plan_item_id": "experiment-plan-1",
    }))
    sdk.append(content_response(verdict_payload(status="completed")))
    sdk.append(agent_decision_call())
    return sdk


class FullPipelineTest(unittest.IsolatedAsyncioTestCase):
    async def test_full_pipeline_from_raw_input_to_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_file = make_input_file(root)
            runner = FakeDeviceRunner()
            agent_llm = build_agent_llm()
            pipeline = OODPipeline(
                output_dir=root / "ood_run",
                model="test-model",
                chat_llm=FakeChatLLM(),
                agent_llm=agent_llm,
                runner=runner,
                execution_authorized=True,
            )
            report = await pipeline.arun(input_file)
            # 一个意图：EXPLORABLE → RUN_BASELINE → 编排到 VALIDATING。
            self.assertEqual(report.total_intent_count, 1)
            self.assertEqual(len(report.outcomes), 1)
            outcome = report.outcomes[0]
            self.assertEqual(outcome.status, "OK")
            self.assertEqual(outcome.triage_status, "EXPLORABLE")
            self.assertEqual(outcome.batch_value_decision, "RUN_BASELINE")
            self.assertEqual(outcome.final_state, "VALIDATING")
            # 经验 ID 由框架随机分配（uuid），只断言版本链结构与终态。
            self.assertEqual(len(outcome.experience_versions), 1)
            self.assertTrue(outcome.experience_versions[0].endswith(":version-1"))
            self.assertEqual(len(runner.requests) >= 1, True)
            # 汇总报告已落盘。
            report_path = root / "ood_run" / "pipeline_report.json"
            self.assertTrue(report_path.is_file())
            persisted = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(persisted["final_state_counts"], {"VALIDATING": 1})

    async def test_rerun_reuses_all_artifacts_without_llm_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_file = make_input_file(root)
            runner = FakeDeviceRunner()
            agent_llm = build_agent_llm()
            chat_llm = FakeChatLLM()
            pipeline = OODPipeline(
                output_dir=root / "ood_run",
                model="test-model",
                chat_llm=chat_llm,
                agent_llm=agent_llm,
                runner=runner,
                execution_authorized=True,
            )
            first = await pipeline.arun(input_file)
            self.assertEqual(first.outcomes[0].final_state, "VALIDATING")
            first_chat_calls = chat_llm.calls
            first_agent_calls = len(agent_llm.requests)
            first_dispatched = len(runner.requests)

            # 第二次运行：全部产物已就绪——分诊 summary 复用、价值判断跳过、
            # 编排 state.json 幂等恢复（VALIDATING 不再驱动）。
            fresh_runner = FakeDeviceRunner()
            fresh_chat = FakeChatLLM()
            fresh_agent = FakeSDK([])
            pipeline2 = OODPipeline(
                output_dir=root / "ood_run",
                model="test-model",
                chat_llm=fresh_chat,
                agent_llm=fresh_agent,
                runner=fresh_runner,
                execution_authorized=True,
            )
            second = await pipeline2.arun(input_file)
            self.assertTrue(second.triage_reused)
            self.assertEqual(fresh_chat.calls, 0)
            self.assertEqual(len(fresh_agent.requests), 0)
            self.assertEqual(fresh_runner.requests, [])
            outcome = second.outcomes[0]
            self.assertEqual(outcome.final_state, "VALIDATING")
            self.assertEqual(outcome.rounds_executed, 0)


class SceneExclusionTest(unittest.IsolatedAsyncioTestCase):
    async def test_excluded_category_intent_gets_scene_excluded_and_skipped(self):
        """category 在场景筛选表内的意图：分诊直接标 SCENE_EXCLUDED，
        价值判断与编排全部跳过，不消耗任何 LLM 调用。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # category 为"待分类"（默认排除表内的值）的意图。
            records = [dict(
                CANDIDATE_RECORD,
                sessionid="source-excluded",
                category={"category": "待分类"},
                intent_cluster_name="待分类下的某个意图",
                verdict={
                    "completion_status": "failed",
                    "task_completed": False,
                    "primary_failure_parent_category": "D",
                    "primary_failure_subcategory": "D1",
                    "confidence": 0.9,
                },
                step1={"action": "打开页面"},
            )]
            input_file = make_input_file(root, records)
            chat_llm = FakeChatLLM()
            agent_llm = build_agent_llm()
            runner = FakeDeviceRunner()
            pipeline = OODPipeline(
                output_dir=root / "ood_run",
                model="test-model",
                chat_llm=chat_llm,
                agent_llm=agent_llm,
                runner=runner,
                execution_authorized=True,
            )
            report = await pipeline.arun(input_file)
            outcome = report.outcomes[0]
            self.assertEqual(outcome.triage_status, "SCENE_EXCLUDED")
            self.assertEqual(outcome.status, "SKIPPED")
            # 场景排除的意图零成本：无价值判断 LLM、无 Verdict、无真机。
            self.assertEqual(chat_llm.calls, 0)
            self.assertEqual(len(agent_llm.requests), 0)
            self.assertEqual(runner.requests, [])
            # 分诊产物带上了规则 ID 与理由。
            intent_dir = root / "ood_run" / "triage" / "intents" / outcome.intent_id
            triage = json.loads((intent_dir / "triage.json").read_text(encoding="utf-8"))
            self.assertEqual(triage["rule_id"], "CATEGORY_EXCLUDED_BY_SCENE_FILTER")
            self.assertIn("场景筛选表", triage["reason"])
            self.assertEqual(triage["status"], "SCENE_EXCLUDED")

    async def test_normal_category_intent_still_runs_when_table_has_defaults(self):
        """默认排除表不影响正常 category 意图（对照测试）。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_file = make_input_file(root)  # category="测试类别"，不在排除表
            chat_llm = FakeChatLLM()
            pipeline = OODPipeline(
                output_dir=root / "ood_run",
                model="test-model",
                chat_llm=chat_llm,
                agent_llm=build_agent_llm(),
                runner=FakeDeviceRunner(),
                execution_authorized=True,
            )
            report = await pipeline.arun(input_file)
            self.assertEqual(report.outcomes[0].triage_status, "EXPLORABLE")
            self.assertEqual(report.outcomes[0].status, "OK")

    async def test_custom_exclusion_table_is_respected(self):
        """自定义排除表：把正常 category 也加入排除表则被拦截。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            input_file = make_input_file(root)
            from plan_generation_ood import OODTriageConfig

            pipeline = OODPipeline(
                output_dir=root / "ood_run",
                model="test-model",
                chat_llm=FakeChatLLM(),
                agent_llm=build_agent_llm(),
                runner=FakeDeviceRunner(),
                execution_authorized=True,
                triage_config=OODTriageConfig(excluded_categories=("测试类别",)),
            )
            report = await pipeline.arun(input_file)
            self.assertEqual(report.outcomes[0].triage_status, "SCENE_EXCLUDED")
            self.assertEqual(report.outcomes[0].status, "SKIPPED")


class DebugScriptParityTest(unittest.IsolatedAsyncioTestCase):
    """与真实环境 debug 脚本对齐的行为：健康检查降级、单条失败隔离、
    skip_dispatch、max_intents 限额。"""

    async def test_health_check_failure_skips_dispatch_and_reuses_existing(self):
        """Runner 健康检查失败：不下发、不崩溃，已落盘结果照常进入 Phase B。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            intent_dir = make_intent_dir(root)
            # 产物写入管线真实使用的 recovery 目录。
            recovery = root / "ood_run" / "recovery" / intent_dir.name
            recovery.mkdir(parents=True)
            from test_baseline_analysis import make_results as make_baseline_results

            from plan_generation_ood import AttemptStatus, BaselinePlanner, LoadedTrajectory as LT

            records = [LT(
                record=CANDIDATE_RECORD,
                content_hash=content_hash(CANDIDATE_RECORD),
                line_number=1,
            )]
            plan = BaselinePlanner()._load_and_validate(
                intent_dir / "baseline_plan.json", KEY, records
            )
            for item in make_baseline_results(plan, [AttemptStatus.FAILED] * plan.total_attempts):
                from plan_generation_ood.storage import append_jsonl

                append_jsonl(recovery / "baseline_results.jsonl", item.to_dict())

            class UnhealthyRunner(FakeDeviceRunner):
                async def health_check(self):
                    from plan_generation_ood import RunnerHealth

                    return RunnerHealth(ok=False, devices=[], message="设备掉线")

            sdk = build_agent_llm()
            unhealthy = UnhealthyRunner()
            pipeline = OODPipeline(
                output_dir=root / "ood_run",
                model="test-model",
                chat_llm=FakeChatLLM(),
                agent_llm=sdk,
                runner=unhealthy,
                execution_authorized=True,
            )
            # 直接走意图目录（分诊产物已由 make_intent_dir 建好）。
            report = await pipeline._run_single_intent(intent_dir)
            # 健康检查失败：基线不下发（无 baseline-* 请求），Phase B 照常消费已落盘结果。
            baseline_requests = [
                request for request in unhealthy.requests
                if request.run_id.startswith("baseline-")
            ]
            self.assertEqual(baseline_requests, [])
            # Phase B 依赖的产物照常生成。
            recovery_dir = root / "ood_run" / "recovery" / intent_dir.name
            self.assertTrue((recovery_dir / "diagnosis.json").is_file())

    async def test_skip_dispatch_uses_only_persisted_results(self):
        """skip_dispatch=True：不下发真机，仅消费已落盘基线结果。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            intent_dir = make_intent_dir(root)
            from plan_generation_ood import AttemptStatus, BaselinePlanner, LoadedTrajectory as LT
            from plan_generation_ood.storage import append_jsonl
            from test_baseline_analysis import make_results as make_baseline_results

            records = [LT(
                record=CANDIDATE_RECORD,
                content_hash=content_hash(CANDIDATE_RECORD),
                line_number=1,
            )]
            plan = BaselinePlanner()._load_and_validate(
                intent_dir / "baseline_plan.json", KEY, records
            )
            recovery = root / "ood_run" / "recovery" / intent_dir.name
            recovery.mkdir(parents=True, exist_ok=True)
            for item in make_baseline_results(plan, [AttemptStatus.FAILED] * plan.total_attempts):
                append_jsonl(recovery / "baseline_results.jsonl", item.to_dict())

            runner = FakeDeviceRunner()
            pipeline = OODPipeline(
                output_dir=root / "ood_run",
                model="test-model",
                chat_llm=FakeChatLLM(),
                agent_llm=build_agent_llm(),
                runner=runner,
                execution_authorized=True,
                skip_dispatch=True,
            )
            report = await pipeline._run_single_intent(intent_dir)
            # 基线 attempt 未下发（runner 收到的请求都不是 baseline-*）。
            baseline_requests = [
                request for request in runner.requests
                if request.run_id.startswith("baseline-")
            ]
            self.assertEqual(baseline_requests, [])
            # Phase B 照常消费已落盘结果，Agent 探索实验仍正常下发。
            self.assertTrue((recovery / "diagnosis.json").is_file())
            experiment_requests = [
                request for request in runner.requests
                if not request.run_id.startswith("baseline-")
            ]
            self.assertEqual(len(experiment_requests), 1)

    async def test_max_intents_limits_orchestration_batch(self):
        """max_intents=1：两个意图只编排候选数最多的那一个，另一个标记 SKIPPED。"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 两个不同意图（不同 intent_cluster_name），各一条候选。
            records = [
                dict(
                    CANDIDATE_RECORD,
                    sessionid=f"source-{index}",
                    intent_cluster_name=name,
                    instruction=f"指令-{index}",
                    verdict={
                        "completion_status": "failed",
                        "task_completed": False,
                        "primary_failure_parent_category": "D",
                        "primary_failure_subcategory": "D1",
                        "confidence": 0.9,
                    },
                    step1={"action": "打开页面"},
                )
                for index, name in enumerate(["意图甲", "意图乙"], start=1)
            ]
            input_file = make_input_file(root, records)
            pipeline = OODPipeline(
                output_dir=root / "ood_run",
                model="test-model",
                chat_llm=FakeChatLLM(),
                agent_llm=build_agent_llm(),
                runner=FakeDeviceRunner(),
                execution_authorized=True,
                max_intents=1,
            )
            report = await pipeline.arun(input_file)
            self.assertEqual(report.total_intent_count, 2)
            orchestrated = [o for o in report.outcomes if o.status == "OK"]
            skipped = [o for o in report.outcomes if o.status == "SKIPPED"]
            self.assertEqual(len(orchestrated) + len(skipped), 2)
            # 只有一个意图进入了编排（另一个因限额被跳过）。
            self.assertTrue(
                any("max_intents" in (o.error or "") for o in report.outcomes),
                "被限额跳过的意图应注明原因",
            )


class FailureIsolationTest(unittest.IsolatedAsyncioTestCase):
    async def test_single_intent_error_does_not_stop_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 两个意图：第一个正常，第二个 batch_value 缺失导致编排报错
            # （直接构造 batch_value.json 指向 RUN_BASELINE 但删掉 baseline_plan
            #  无法过编排器校验——通过删除冻结计划制造异常）。
            records_a = [dict(
                CANDIDATE_RECORD,
                verdict={
                    "completion_status": "failed",
                    "task_completed": False,
                    "primary_failure_parent_category": "D",
                    "primary_failure_subcategory": "D1",
                    "confidence": 0.9,
                },
                step1={"action": "打开页面"},
            )]
            records_b = [dict(
                CANDIDATE_RECORD,
                sessionid="source-2",
                category={"category": "测试类别"},
                intent_cluster_name="另一个意图",
                instruction="另一个意图的指令",
                verdict={
                    "completion_status": "failed",
                    "task_completed": False,
                    "primary_failure_parent_category": "D",
                    "primary_failure_subcategory": "D1",
                    "confidence": 0.9,
                },
                step1={"action": "打开页面"},
            )]
            input_file = make_input_file(root, records_a + records_b)
            runner = FakeDeviceRunner()
            agent_llm = build_agent_llm()
            pipeline = OODPipeline(
                output_dir=root / "ood_run",
                model="test-model",
                chat_llm=FakeChatLLM(),
                agent_llm=agent_llm,
                runner=runner,
                execution_authorized=True,
            )
            # 让两个意图都获得 RUN_BASELINE 决策后，破坏第二个意图的冻结计划。
            original_arun = pipeline._run_single_intent

            async def broken_second(intent_dir):
                if intent_dir.name != sorted(p for p in (root / "ood_run" / "triage" / "intents").iterdir())[0].name:
                    raise RuntimeError("模拟编排失败")
                return await original_arun(intent_dir)

            pipeline._run_single_intent = broken_second
            report = await pipeline.arun(input_file)
            states = {item.intent_id: item.status for item in report.outcomes}
            self.assertIn("OK", states.values())
            self.assertIn("ERROR", states.values())
            error_outcome = next(
                item for item in report.outcomes if item.status == "ERROR"
            )
            self.assertIn("模拟编排失败", error_outcome.error)

    async def test_non_explorable_intent_is_skipped_with_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # B 类能力不可达主导：分诊直接 UNSOLVABLE，不进入价值判断/编排。
            records = [dict(
                CANDIDATE_RECORD,
                sessionid=f"source-{index}",
                verdict={
                    "completion_status": "failed",
                    "task_completed": False,
                    # B 类能力不可达主导 → 分诊直接 UNSOLVABLE。
                    "primary_failure_parent_category": "B",
                    "primary_failure_subcategory": "B1",
                    "confidence": 0.9,
                },
                step1={"action": "打开页面"},
            ) for index in range(1, 7)
            ]
            input_file = make_input_file(root, records)
            chat_llm = FakeChatLLM()
            pipeline = OODPipeline(
                output_dir=root / "ood_run",
                model="test-model",
                chat_llm=chat_llm,
                agent_llm=FakeSDK([]),
                runner=None,
                execution_authorized=False,
            )
            report = await pipeline.arun(input_file)
            self.assertEqual(report.total_intent_count, 1)
            outcome = report.outcomes[0]
            self.assertEqual(outcome.status, "SKIPPED")
            self.assertEqual(outcome.triage_status, "UNSOLVABLE")
            # UNSOLVABLE 意图不该消耗价值判断 LLM 调用。
            self.assertEqual(chat_llm.calls, 0)


class ConfigTest(unittest.TestCase):
    def test_missing_llm_config_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(OODPipelineError):
                OODPipeline(output_dir=Path(tmp) / "run", api_key="", base_url="")
            # 注入客户端则不要求配置。
            pipeline = OODPipeline(
                output_dir=Path(tmp) / "run",
                chat_llm=FakeChatLLM(),
                agent_llm=FakeSDK([]),
            )
            self.assertIsNotNone(pipeline.chat_llm)

    def test_missing_input_file_is_rejected(self):
        import asyncio

        pipeline = OODPipeline(
            output_dir=tempfile.mkdtemp(),
            chat_llm=FakeChatLLM(),
            agent_llm=FakeSDK([]),
        )
        with self.assertRaises(OODPipelineError):
            asyncio.run(pipeline.arun(Path("nowhere.jsonl")))


class CliTest(unittest.TestCase):
    def test_parser_defaults(self):
        from plan_generation_ood.pipeline_cli import build_parser

        args = build_parser().parse_args([
            "--input_file", "in.jsonl",
            "--output_dir", "out",
            "--api_key", "k",
            "--base_url", "http://x",
        ])
        self.assertFalse(args.use_local_runner)
        self.assertEqual(args.max_agent_rounds, 12)
        self.assertEqual(args.model, "qwen38-27b-vl")

    def test_runner_built_only_when_requested(self):
        from plan_generation_ood.pipeline_cli import build_parser, _build_runner

        args = build_parser().parse_args([
            "--input_file", "in.jsonl", "--output_dir", "out",
            "--api_key", "k", "--base_url", "http://x",
        ])
        self.assertIsNone(_build_runner(args))
        args.use_local_runner = True
        runner = _build_runner(args)
        self.assertIsNotNone(runner)
        # CLI 构造的 Runner 健康检查在无 scripts 环境下必然失败（不下发）。
        import asyncio

        health = asyncio.run(runner.health_check())
        self.assertFalse(health.ok)


if __name__ == "__main__":
    unittest.main()
