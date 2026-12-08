"""LocalDeviceRunner（Phase 2+4）回归测试。

全部使用注入的 FakeApi / FakeTask，不访问真实 scripts.*、模型或设备。
"""

import asyncio
import json
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path

from plan_generation_ood import (
    AttemptStatus,
    ExecutionStatus,
    ExperienceMode,
    InfrastructureStatus,
    EvidenceRef,
    ExperienceDraft,
    RunRequest,
    RunnerAdapter,
    RunAttemptContext,
)
from plan_generation_ood.runner.local_runner import (
    LocalDeviceRunner,
    LocalRunnerConfigError,
    RunnerClosedError,
    RunnerStore,
    ScriptDeviceTaskApi,
    StepDataTrajectoryAdapter,
    result_from_dict,
    request_from_dict,
)
from plan_generation_ood.runner.runner import RUNNER_SCHEMA_VERSION
from plan_generation_ood.common.schemas import AttemptRequest


class FakeDeviceError(Exception):
    """会被 FakeApi 归类为 device_error 的异常。"""


class FakeTask:
    def __init__(self, api, instruction, device_id, plan_text, script):
        self.api = api
        self.instruction = instruction
        self.device_id = device_id
        self.plan_text = plan_text
        self.script = script
        self.stop_requested = threading.Event()
        api.tasks.append(self)

    def stop(self):
        self.stop_requested.set()

    def execute(self):
        return self.script(self)


class FakeApi:
    """task 工厂替身：记录创建次数、注入执行脚本。"""

    def __init__(self, devices=("device-1",), script=None, data_dir=None):
        self.devices = list(devices)
        self.script = script
        self.data_dir = Path(data_dir) if data_dir else None
        self.tasks = []
        self.created_count = 0
        self.config_calls = 0
        self.create_error = None

    def list_devices(self):
        return list(self.devices)

    def create_task(self, instruction, device_id, plan_text):
        if self.create_error is not None:
            raise self.create_error
        self.created_count += 1
        return FakeTask(self, instruction, device_id, plan_text, self.script)

    def classify_error(self, error):
        if isinstance(error, FakeDeviceError):
            return "device_error"
        return "runner_error"

    def agent_endpoint_configured(self):
        return True

    def ensure_config(self):
        self.config_calls += 1


def make_step_data_script(task, app="设置"):
    """默认脚本：产出一份含非连续 step 的 step_data.json 并返回路径。"""
    task_dir = Path(task.api.data_dir) / f"task-{task.api.created_count}"
    task_dir.mkdir(parents=True, exist_ok=True)
    step_data = {
        "sessionId": "sess-001",
        "instruction": task.instruction,
        "plan": task.plan_text,
        "app": app,
        "step1": {
            "thought": "打开设置应用",
            "action": "",
            "actionSeq": [{"type": "open", "params": {"app_name": "设置"}}],
            "uiSummary": "桌面首页",
        },
        "step3": {
            "thought": "点击蓝牙",
            "action": "click",
            "uiSummary": "设置页",
        },
    }
    path = task_dir / "step_data.json"
    path.write_text(json.dumps(step_data, ensure_ascii=False), encoding="utf-8")
    (task_dir / "1.jpeg").write_bytes(b"fake-image")
    return str(path)


def default_script(task):
    return make_step_data_script(task, app="")


def blocking_script(task):
    """阻塞直到 stop 被请求，然后返回 None。"""
    task.stop_requested.wait()
    return None


def ignoring_stop_script(task):
    """无视 stop 请求，长时间占用线程（模拟线程卡死）。"""
    threading.Event().wait(5.0)
    return None


def make_request(
    idempotency_key="key-1",
    instruction="帮我打开设置",
    app="设置",
    plan_text="",
    attempt_index=1,
    timeout_sec=30,
    experience_mode=ExperienceMode.BASELINE,
    intent_id="intent-1",
    trajectory_context=None,
):
    if trajectory_context is None:
        trajectory_context = {
            "category": {"category": "设置类"},
            "app": app,
            "intent_cluster_name": "打开设置",
        }
    return RunRequest(
        schema_version=RUNNER_SCHEMA_VERSION,
        idempotency_key=idempotency_key,
        run_id="run-1",
        intent_id=intent_id,
        experiment_id="exp-1",
        instruction=instruction,
        app=app,
        attempt_index=attempt_index,
        experience_mode=experience_mode,
        plan_text=plan_text,
        timeout_sec=timeout_sec,
        trajectory_context=trajectory_context,
    )


class LocalRunnerTestBase(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.result_root = self.root / "runner_results"
        self.data_dir = self.root / "data"
        self.api = FakeApi(script=default_script, data_dir=self.data_dir)
        self.runner = LocalDeviceRunner(
            result_root=self.result_root,
            task_api=self.api,
            stop_grace_sec=0.5,
            device_cache_ttl_sec=0.0,
        )

    def assertPersisted(self, key, result):
        """校验结果已落盘且可由新 Runner 实例恢复。"""
        store = RunnerStore(self.result_root)
        self.assertTrue((store.key_dir(key) / "result.json").is_file())
        self.assertTrue(
            not (store.key_dir(key) / "in_progress.json").exists(),
            "定稿后不应残留进行中标记",
        )
        restored = store.load_result(key)
        self.assertIsNotNone(restored)
        self.assertEqual(
            restored.execution_status, result.execution_status
        )
        self.assertEqual(restored.idempotency_key, result.idempotency_key)
        self.assertEqual(restored.injected_plan_text, result.injected_plan_text)


class HappyPathTest(LocalRunnerTestBase):
    async def test_finished_attempt_returns_trajectory_and_artifacts(self):
        request = make_request()
        result = await self.runner.run_attempt(request)
        self.assertIs(result.execution_status, ExecutionStatus.FINISHED)
        self.assertIs(result.infrastructure_status, InfrastructureStatus.OK)
        self.assertEqual(result.instruction, request.instruction)
        self.assertEqual(result.app, request.app)
        self.assertEqual(result.attempt_index, 1)
        self.assertEqual(result.injected_plan_text, "")
        self.assertEqual(result.device_meta.get("device_id"), "device-1")
        self.assertIsNone(result.error)
        self.assertGreater(result.duration_sec, 0.0)
        self.assertTrue(result.started_at and result.finished_at)

        # step1+step3 重编号为连续 step1、step2，observation 补齐。
        trajectory = result.trajectory
        self.assertEqual(trajectory["sessionid"], "sess-001")
        # step_data 的 app 为空 → 回填请求的 app。
        self.assertEqual(trajectory["app"], "设置")
        self.assertEqual(trajectory["category"], {"category": "设置类"})
        self.assertEqual(trajectory["intent_cluster_name"], "打开设置")
        self.assertIn("step1", trajectory)
        self.assertIn("step2", trajectory)
        self.assertNotIn("step3", trajectory)
        self.assertEqual(trajectory["step1"]["thought"], "打开设置应用")
        self.assertEqual(
            trajectory["step1"]["action"],
            json.dumps([{"type": "open", "params": {"app_name": "设置"}}], ensure_ascii=False),
        )
        self.assertEqual(trajectory["step2"]["action"], "click")
        self.assertEqual(trajectory["step1"]["observation"]["text"], "桌面首页")
        self.assertEqual(trajectory["step1"]["manager_action"], "")
        self.assertEqual(trajectory["step1"]["role"], "")

        # 原始产物已复制到 raw/，截图不进入 result.json。
        self.assertTrue(Path(result.raw_ref).is_file())
        raw_dir = Path(result.raw_ref).parent
        self.assertEqual((raw_dir / "1.jpeg").read_bytes(), b"fake-image")
        key_dir = self.result_root / request.idempotency_key
        self.assertTrue((key_dir / "request.json").is_file())
        self.assertTrue((key_dir / "trajectory.json").is_file())
        result_json = json.loads((key_dir / "result.json").read_text(encoding="utf-8"))
        self.assertNotIn("1.jpeg", json.dumps(result_json))
        self.assertPersisted(request.idempotency_key, result)

    async def test_plan_text_is_echoed_into_result_and_trajectory(self):
        plan_text = "先打开设置，再点击蓝牙"
        request = make_request(plan_text=plan_text, experience_mode=ExperienceMode.ACCEPTED)
        result = await self.runner.run_attempt(request)
        self.assertEqual(result.injected_plan_text, plan_text)
        self.assertEqual(result.trajectory["plan"], plan_text)
        self.assertEqual(self.api.tasks[0].plan_text, plan_text)

    async def test_config_is_loaded_once_per_runner(self):
        await self.runner.run_attempt(make_request())
        await self.runner.run_attempt(make_request(idempotency_key="key-2"))
        self.assertEqual(self.api.config_calls, 1)


class IdempotencyTest(LocalRunnerTestBase):
    async def test_same_key_runs_only_once(self):
        request = make_request()
        first = await self.runner.run_attempt(request)
        second = await self.runner.run_attempt(request)
        self.assertEqual(self.api.created_count, 1)
        self.assertEqual(first, second)

    async def test_concurrent_same_key_awaits_single_execution(self):
        request = make_request()
        first, second = await asyncio.gather(
            self.runner.run_attempt(request),
            self.runner.run_attempt(request),
        )
        self.assertEqual(self.api.created_count, 1)
        self.assertEqual(first, second)

    async def test_new_runner_instance_returns_persisted_result(self):
        request = make_request()
        original = await self.runner.run_attempt(request)
        fresh_api = FakeApi(script=default_script, data_dir=self.data_dir)
        fresh_runner = LocalDeviceRunner(
            result_root=self.result_root, task_api=fresh_api
        )
        by_key = await fresh_runner.get_result(request.idempotency_key)
        self.assertEqual(by_key, original)
        replayed = await fresh_runner.run_attempt(request)
        self.assertEqual(replayed, original)
        self.assertEqual(fresh_api.created_count, 0)

    async def test_get_result_unknown_key_returns_none(self):
        self.assertIsNone(await self.runner.get_result("missing"))


class CancelTest(LocalRunnerTestBase):
    async def test_cancel_stops_running_attempt(self):
        self.api.script = blocking_script
        task_holder = {}

        def wrapped(task):
            task_holder["task"] = task
            return blocking_script(task)

        self.api.script = wrapped
        request = make_request()
        attempt_task = asyncio.create_task(self.runner.run_attempt(request))
        await asyncio.sleep(0.2)
        cancel_result = await self.runner.cancel(request.idempotency_key)
        self.assertTrue(cancel_result.cancelled)
        self.assertEqual(cancel_result.reason, "")
        result = await attempt_task
        self.assertIs(result.execution_status, ExecutionStatus.CANCELLED)
        self.assertIs(result.infrastructure_status, InfrastructureStatus.UNKNOWN)
        self.assertEqual(result.error["retryable"], False)
        self.assertIsNone(result.trajectory)
        self.assertTrue(task_holder["task"].stop_requested.is_set())
        self.assertPersisted(request.idempotency_key, result)

        # 设备已释放：下一次 attempt 可复用同一设备。
        self.api.script = default_script
        second = await self.runner.run_attempt(make_request(idempotency_key="key-2"))
        self.assertIs(second.execution_status, ExecutionStatus.FINISHED)
        self.assertEqual(self.api.tasks[1].device_id, "device-1")

    async def test_cancel_after_finish_reports_already_finished(self):
        request = make_request()
        await self.runner.run_attempt(request)
        cancel_result = await self.runner.cancel(request.idempotency_key)
        self.assertFalse(cancel_result.cancelled)
        self.assertEqual(cancel_result.reason, "already_finished")

    async def test_cancel_unknown_key(self):
        cancel_result = await self.runner.cancel("missing")
        self.assertFalse(cancel_result.cancelled)
        self.assertEqual(cancel_result.reason, "unknown_key")


class TimeoutTest(LocalRunnerTestBase):
    async def test_timeout_with_graceful_stop_returns_timeout_and_reuses_device(self):
        self.api.script = blocking_script  # stop 后才返回
        request = make_request(timeout_sec=1)
        result = await self.runner.run_attempt(request)
        self.assertIs(result.execution_status, ExecutionStatus.TIMEOUT)
        self.assertIs(result.infrastructure_status, InfrastructureStatus.TIMEOUT)
        self.assertEqual(result.error["type"], "timeout")
        self.assertEqual(result.error["retryable"], True)
        self.assertPersisted(request.idempotency_key, result)

        # 线程在宽限期内退出，设备可复用。
        self.api.script = default_script
        second = await self.runner.run_attempt(make_request(idempotency_key="key-2", timeout_sec=1))
        self.assertIs(second.execution_status, ExecutionStatus.FINISHED)

    async def test_timeout_without_exit_isolates_device(self):
        self.api.script = ignoring_stop_script  # 无视 stop
        request = make_request(timeout_sec=1)
        result = await self.runner.run_attempt(request)
        self.assertIs(result.execution_status, ExecutionStatus.TIMEOUT)
        self.assertIn("device-1", self.runner._unavailable_devices)
        self.assertPersisted(request.idempotency_key, result)

        # 唯一设备被隔离 → 下一次 attempt 返回 device_error 而不是挂起。
        second = await self.runner.run_attempt(make_request(idempotency_key="key-2", timeout_sec=1))
        self.assertIs(second.execution_status, ExecutionStatus.DEVICE_ERROR)
        self.assertEqual(second.error["type"], "no_idle_device")
        self.assertEqual(second.error["retryable"], True)
        self.assertPersisted("key-2", second)

        health = await self.runner.health_check()
        self.assertFalse(health.ok)
        self.assertIn("device-1", health.message)

    async def test_finish_racing_timeout_returns_finished(self):
        # 脚本在超时临界点完成：execute 返回有效产物，应按 finished 定稿。
        def slow_then_finish(task):
            threading.Event().wait(0.3)
            return make_step_data_script(task, app="设置")

        self.api.script = slow_then_finish
        request = make_request(timeout_sec=5)
        result = await self.runner.run_attempt(request)
        self.assertIs(result.execution_status, ExecutionStatus.FINISHED)


class ErrorMappingTest(LocalRunnerTestBase):
    async def test_hdc_error_maps_to_device_error(self):
        self.api.script = lambda task: (_ for _ in ()).throw(FakeDeviceError("hdc 断连"))
        request = make_request()
        result = await self.runner.run_attempt(request)
        self.assertIs(result.execution_status, ExecutionStatus.DEVICE_ERROR)
        self.assertIs(result.infrastructure_status, InfrastructureStatus.DEVICE_ERROR)
        self.assertEqual(result.error["type"], "FakeDeviceError")
        self.assertEqual(result.error["retryable"], True)
        self.assertIsNone(result.trajectory)
        self.assertPersisted(request.idempotency_key, result)

    async def test_generic_exception_maps_to_runner_error(self):
        self.api.script = lambda task: (_ for _ in ()).throw(ValueError("接口异常"))
        result = await self.runner.run_attempt(make_request())
        self.assertIs(result.execution_status, ExecutionStatus.RUNNER_ERROR)
        self.assertIs(result.infrastructure_status, InfrastructureStatus.RUNNER_ERROR)
        self.assertEqual(result.error["type"], "ValueError")

    async def test_execute_returning_none_maps_to_runner_error(self):
        self.api.script = lambda task: None
        result = await self.runner.run_attempt(make_request())
        self.assertIs(result.execution_status, ExecutionStatus.RUNNER_ERROR)
        self.assertEqual(result.error["type"], "no_step_data")

    async def test_create_task_failure_maps_to_runner_error(self):
        self.api.create_error = RuntimeError("AppInfoCache 初始化失败")
        result = await self.runner.run_attempt(make_request())
        self.assertIs(result.execution_status, ExecutionStatus.RUNNER_ERROR)
        self.assertEqual(result.error["type"], "RuntimeError")

    async def test_no_devices_maps_to_device_error(self):
        self.api.devices = []
        result = await self.runner.run_attempt(make_request())
        self.assertIs(result.execution_status, ExecutionStatus.DEVICE_ERROR)
        self.assertEqual(result.error["type"], "no_idle_device")

    async def test_step_data_missing_steps_are_filled_with_empty_values(self):
        def sparse_script(task):
            task_dir = Path(task.api.data_dir) / "sparse"
            task_dir.mkdir(parents=True, exist_ok=True)
            task_dir.joinpath("step_data.json").write_text(
                json.dumps({"sessionId": "s", "step2": "not-a-dict"}, ensure_ascii=False),
                encoding="utf-8",
            )
            return str(task_dir / "step_data.json")

        self.api.script = sparse_script
        result = await self.runner.run_attempt(make_request())
        self.assertIs(result.execution_status, ExecutionStatus.FINISHED)
        self.assertEqual(result.trajectory["step1"]["thought"], "")
        self.assertEqual(result.trajectory["step1"]["action"], "")
        self.assertEqual(result.trajectory["instruction"], "帮我打开设置")


class RestartRecoveryTest(LocalRunnerTestBase):
    def _simulate_crashed_attempt(self, key="stale-key"):
        request = make_request(idempotency_key=key, instruction="中断的指令")
        store = RunnerStore(self.result_root)
        store.save_request(request)
        store.mark_in_progress(key, request)
        return request

    async def test_stale_in_progress_becomes_retryable_runner_error(self):
        request = self._simulate_crashed_attempt()
        result = await self.runner.get_result(request.idempotency_key)
        self.assertIs(result.execution_status, ExecutionStatus.RUNNER_ERROR)
        self.assertIs(result.infrastructure_status, InfrastructureStatus.RUNNER_ERROR)
        self.assertEqual(result.error["type"], "process_restarted")
        self.assertEqual(result.error["retryable"], True)
        # 身份从落盘 request.json 恢复。
        self.assertEqual(result.instruction, "中断的指令")
        self.assertEqual(result.app, "设置")
        self.assertEqual(result.attempt_index, 1)
        self.assertFalse(RunnerStore(self.result_root).has_in_progress(request.idempotency_key))
        self.assertPersisted(request.idempotency_key, result)

    async def test_run_attempt_with_stale_key_does_not_dispatch_device(self):
        request = self._simulate_crashed_attempt()
        result = await self.runner.run_attempt(request)
        self.assertIs(result.execution_status, ExecutionStatus.RUNNER_ERROR)
        self.assertEqual(result.error["type"], "process_restarted")
        self.assertEqual(self.api.created_count, 0)

    async def test_running_attempt_reports_running_via_get_result(self):
        self.api.script = blocking_script
        request = make_request()
        attempt_task = asyncio.create_task(self.runner.run_attempt(request))
        await asyncio.sleep(0.2)
        running = await self.runner.get_result(request.idempotency_key)
        self.assertIs(running.execution_status, ExecutionStatus.RUNNING)
        await self.runner.cancel(request.idempotency_key)
        result = await attempt_task
        self.assertIs(result.execution_status, ExecutionStatus.CANCELLED)


class ValidationAndLifecycleTest(LocalRunnerTestBase):
    async def test_invalid_requests_are_rejected(self):
        bad_version = replace(make_request(), schema_version="0.9")
        with self.assertRaises(LocalRunnerConfigError):
            await self.runner.run_attempt(bad_version)
        with self.assertRaises(LocalRunnerConfigError):
            await self.runner.run_attempt(make_request(instruction="  "))
        with self.assertRaises(LocalRunnerConfigError):
            await self.runner.run_attempt(make_request(app=""))
        with self.assertRaises(LocalRunnerConfigError):
            await self.runner.run_attempt(make_request(timeout_sec=0))
        self.assertEqual(self.api.created_count, 0)

    async def test_closed_runner_rejects_calls(self):
        await self.runner.close()
        with self.assertRaises(RunnerClosedError):
            await self.runner.run_attempt(make_request())
        with self.assertRaises(RunnerClosedError):
            await self.runner.get_result("any")
        with self.assertRaises(RunnerClosedError):
            await self.runner.cancel("any")

    async def test_health_check_lists_devices_and_endpoint(self):
        health = await self.runner.health_check()
        self.assertTrue(health.ok)
        self.assertEqual(health.devices, ["device-1"])
        self.assertTrue(health.agent_endpoint_ok)

    async def test_health_check_without_devices_fails(self):
        self.api.devices = []
        health = await self.runner.health_check()
        self.assertFalse(health.ok)
        self.assertEqual(health.devices, [])
        self.assertEqual(health.message, "没有可用设备")

    def test_constructor_rejects_invalid_config(self):
        with self.assertRaises(LocalRunnerConfigError):
            LocalDeviceRunner(self.result_root, task_api=self.api, max_concurrency=0)
        with self.assertRaises(LocalRunnerConfigError):
            LocalDeviceRunner(self.result_root, task_api=self.api, stop_grace_sec=0)


class ScriptApiIsolationTest(unittest.TestCase):
    def test_construction_does_not_import_scripts(self):
        # 本仓库没有 scripts 包；构造不应触发 import。
        api = ScriptDeviceTaskApi()
        self.assertEqual(api._modules, {})

    def test_list_devices_raises_informative_import_error(self):
        api = ScriptDeviceTaskApi()
        with self.assertRaises(ImportError) as ctx:
            api.list_devices()
        self.assertIn("scripts", str(ctx.exception))


class PersistenceRoundTripTest(unittest.TestCase):
    def test_result_and_request_dict_round_trip(self):
        result = result_from_dict(
            {
                "schema_version": "1.0",
                "idempotency_key": "k",
                "execution_status": "device_error",
                "infrastructure_status": "device_error",
                "instruction": "i",
                "app": "a",
                "attempt_index": 2,
                "injected_plan_text": "p",
                "raw_ref": None,
                "device_meta": {"device_id": "d"},
                "run_context": {"experience_mode": "baseline"},
                "error": {"type": "t", "message": "m", "retryable": True},
                "started_at": "s",
                "finished_at": "f",
                "duration_sec": 1.5,
                "runner_version": "v",
                "artifacts": {"request": "r.json"},
            }
        )
        self.assertIs(result.execution_status, ExecutionStatus.DEVICE_ERROR)
        self.assertEqual(result.duration_sec, 1.5)
        request = request_from_dict(
            {
                "schema_version": "1.0",
                "idempotency_key": "k",
                "run_id": "r",
                "intent_id": "i",
                "experiment_id": "e",
                "instruction": "instr",
                "app": "app",
                "attempt_index": 1,
                "experience_mode": "candidate",
                "plan_text": "plan",
                "timeout_sec": 30,
            }
        )
        self.assertIs(request.experience_mode, ExperienceMode.CANDIDATE)
        self.assertEqual(request.plan_text, "plan")

    def test_result_from_dict_rejects_unknown_schema(self):
        with self.assertRaises(ValueError):
            result_from_dict({"schema_version": "0.9", "idempotency_key": "k"})


class StepDataTrajectoryAdapterTest(unittest.TestCase):
    def test_string_category_is_wrapped_and_plan_falls_back(self):
        request = make_request(
            trajectory_context={"category": "设置类", "intent_cluster_name": "打开设置"},
            plan_text="回退计划",
        )
        trajectory = StepDataTrajectoryAdapter.step_data_to_trajectory(
            {"sessionId": "s", "app": "设置", "plan": "", "step1": {"thought": "t"}},
            request,
        )
        self.assertEqual(trajectory["category"], {"category": "设置类"})
        self.assertEqual(trajectory["plan"], "回退计划")
        self.assertEqual(trajectory["app"], "设置")

    def test_non_dict_step_data_is_rejected(self):
        request = make_request()
        with self.assertRaises(LocalRunnerConfigError):
            StepDataTrajectoryAdapter.step_data_to_trajectory(["bad"], request)


class RunnerCliTest(LocalRunnerTestBase):
    def _run_cli_main(self, argv):
        from plan_generation_ood import runner_cli

        return runner_cli.main(argv)

    def test_plan_file_overrides_plan_and_forces_accepted_mode(self):
        plan_path = self.root / "plan.txt"
        plan_path.write_text("先打开设置，再点击蓝牙\n", encoding="utf-8")
        request = None
        from plan_generation_ood import runner_cli

        args = runner_cli.build_parser().parse_args(
            [
                "--instruction", "帮我打开设置",
                "--app", "设置",
                "--plan-file", str(plan_path),
                "--task-mode", "accepted",
                "--timeout", "30",
                "--result-root", str(self.result_root),
            ]
        )
        request = runner_cli.build_request(args)
        self.assertEqual(request.plan_text, "先打开设置，再点击蓝牙")
        self.assertIs(request.experience_mode, ExperienceMode.ACCEPTED)

    def test_baseline_with_plan_is_rejected(self):
        from plan_generation_ood import runner_cli

        args = runner_cli.build_parser().parse_args(
            [
                "--instruction", "帮我打开设置",
                "--app", "设置",
                "--plan", "任意经验文本",
                "--result-root", str(self.result_root),
            ]
        )
        with self.assertRaises(SystemExit):
            runner_cli.build_request(args)

    def test_health_failure_exits_without_dispatch(self):
        # 本仓库没有 scripts/ 包，ScriptDeviceTaskApi 的健康检查必然失败；
        # CLI 应在健康检查未通过时直接退出，不下发真机、不抛 traceback。
        exit_code = self._run_cli_main(
            [
                "--instruction", "帮我打开设置",
                "--app", "设置",
                "--result-root", str(self.root / "cli_results"),
            ]
        )
        self.assertEqual(exit_code, 2)


class RunnerAdapterIntegrationTest(LocalRunnerTestBase):
    async def test_baseline_attempt_flows_through_runner_adapter(self):
        adapter = RunnerAdapter()
        attempt_request = AttemptRequest(
            intent_id="intent-1",
            plan_id="plan-1",
            instruction_id="instr-1",
            instruction="帮我打开设置",
            attempt_index=1,
            idempotency_key="key-1",
        )
        context = RunAttemptContext(
            app="设置",
            run_id="run-1",
            experiment_id="exp-1",
            category="设置类",
            intent_name="打开设置",
            timeout_sec=30,
        )
        result = await adapter.arun_attempt(self.runner, attempt_request, context)
        self.assertIs(result.status, AttemptStatus.FINISHED)
        self.assertIsNone(result.task_completed)
        self.assertIsNone(result.error)
        self.assertEqual(result.trajectory["intent_cluster_name"], "打开设置")
        self.assertEqual(result.environment["device_meta"]["device_id"], "device-1")
        self.assertTrue(result.environment["raw_ref"])

    async def test_candidate_attempt_injects_experience_plan_text(self):
        adapter = RunnerAdapter()
        experience = ExperienceDraft(
            experience_id="exp-1",
            intent_id="intent-1",
            version=1,
            hypothesis="先打开设置再点击蓝牙",
            applicable_scope="设置类/打开设置",
            trigger_conditions=["任务涉及打开设置"],
            strategy="直接使用 open 动作",
            expected_stage="已进入设置页",
            evidence_refs=[EvidenceRef(sessionid="sess-001", step_ids=["step1"])],
        )
        attempt_request = AttemptRequest(
            intent_id="intent-1",
            plan_id="plan-1",
            instruction_id="instr-1",
            instruction="帮我打开设置",
            attempt_index=1,
            idempotency_key="key-cand",
            experience=experience,
        )
        context = RunAttemptContext(
            app="设置",
            run_id="run-1",
            experiment_id="exp-1",
            category="设置类",
            intent_name="打开设置",
            timeout_sec=30,
        )
        result = await adapter.arun_attempt(self.runner, attempt_request, context)
        self.assertIs(result.status, AttemptStatus.FINISHED)
        from plan_generation_ood import experience_to_plan_text

        self.assertEqual(
            result.environment["injected_plan_text"],
            experience_to_plan_text(experience),
        )
        self.assertEqual(
            result.trajectory["plan"], experience_to_plan_text(experience)
        )


if __name__ == "__main__":
    unittest.main()
