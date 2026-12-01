import asyncio
import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from plan_generation_ood import (
    AgentRunStatus,
    JsonlAuditHook,
    OODRecoveryAgent,
    OODRecoveryAgentConfig,
    PermissionOutcome,
    RecoveryContext,
    RecoveryState,
    ToolDefinition,
    ToolOperation,
    ToolRegistry,
)


def native_tool_call(name, tool_input, call_id="call-hook-1"):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(tool_input),
            },
        }],
    }


def native_finish():
    return {
        "role": "assistant",
        "content": json.dumps({
            "decision": "REVISE_EXPERIENCE",
            "reason": "工具观察已完成",
            "evidence_refs": [],
        }, ensure_ascii=False),
    }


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


class RecordingHook:
    def __init__(self, order):
        self.order = order
        self.before_events = []
        self.after_events = []

    def before_tool_use(self, event):
        self.order.append("pre")
        self.before_events.append(event)

    async def after_tool_use(self, event):
        self.order.append("post")
        self.after_events.append(event)


class FailingPreHook:
    def before_tool_use(self, event):
        raise RuntimeError("private pre-hook failure")


class FailingPostHook:
    def after_tool_use(self, event):
        raise RuntimeError("private post-hook failure")


class SlowPreHook:
    async def before_tool_use(self, event):
        await asyncio.sleep(1)


class CancelledPreHook:
    def before_tool_use(self, event):
        raise asyncio.CancelledError()


class RecoveryAgentHooksTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.context = RecoveryContext(
            intent_id="intent-1",
            state=RecoveryState.EXPERIENCE_EXPLORING,
        )

    def make_registry(self, handler, operation=ToolOperation.READ_ONLY, timeout=1.0,
                      private_input=False):
        properties = {"intent_id": {"type": "string"}}
        required = ["intent_id"]
        if private_input:
            properties["private_arg"] = {"type": "string"}
            required.append("private_arg")
        return ToolRegistry([ToolDefinition(
            name="controlled_tool",
            description="用于验证 Hook 的受控工具",
            input_schema={
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
            handler=handler,
            timeout_seconds=timeout,
            operation=operation,
            requires_intent_scope=True,
        )])

    async def run_agent(self, registry, responses, hooks=None, config=None):
        llm = FakeSDK(responses)
        result = await OODRecoveryAgent(
            context=self.context,
            llm_agent=llm,
            model="test-model",
            config=config,
            tool_registry=registry,
            tool_hooks=hooks,
        ).arun()
        self.assertTrue(llm.closed)
        return result, llm

    async def test_pre_handler_post_order_and_event_identity(self):
        order = []

        def handler(tool_input):
            order.append("handler")
            return {"status": "OK"}

        hook = RecordingHook(order)
        result, _ = await self.run_agent(
            self.make_registry(handler),
            [
                native_tool_call("controlled_tool", {"intent_id": "intent-1"}),
                native_finish(),
            ],
            hooks=[hook],
        )

        self.assertEqual(result.status, AgentRunStatus.FINISHED)
        self.assertEqual(order, ["pre", "handler", "post"])
        self.assertTrue(result.run_id)
        before = hook.before_events[0]
        after = hook.after_events[0]
        self.assertEqual(before.run_id, result.run_id)
        self.assertEqual(after.run_id, result.run_id)
        self.assertEqual((before.sequence, after.sequence), (1, 2))
        self.assertEqual(before.tool_call_id, after.tool_call_id)
        self.assertEqual(before.permission.outcome, PermissionOutcome.ALLOW)
        self.assertTrue(after.handler_called)
        self.assertGreaterEqual(after.duration_ms, 0)
        self.assertEqual(result.to_dict()["run_id"], result.run_id)

    async def test_handler_exception_reaches_post_hook_and_loop_finishes(self):
        order = []

        def handler(tool_input):
            raise ValueError("controlled handler failure")

        hook = RecordingHook(order)
        result, _ = await self.run_agent(
            self.make_registry(handler),
            [
                native_tool_call("controlled_tool", {"intent_id": "intent-1"}),
                native_finish(),
            ],
            hooks=[hook],
        )

        self.assertEqual(result.status, AgentRunStatus.FINISHED)
        self.assertEqual(result.tool_rounds, 1)
        self.assertEqual(order, ["pre", "post"])
        observation = hook.after_events[0].observation
        self.assertFalse(observation.success)
        self.assertTrue(observation.error.startswith("TOOL_EXECUTION_FAILED:"))

    async def test_handler_timeout_reaches_post_hook(self):
        order = []

        async def handler(tool_input):
            await asyncio.sleep(1)

        hook = RecordingHook(order)
        result, _ = await self.run_agent(
            self.make_registry(handler, timeout=0.001),
            [
                native_tool_call("controlled_tool", {"intent_id": "intent-1"}),
                native_finish(),
            ],
            hooks=[hook],
        )

        self.assertEqual(result.status, AgentRunStatus.FINISHED)
        self.assertFalse(hook.after_events[0].observation.success)
        self.assertTrue(
            hook.after_events[0].observation.error.startswith("TOOL_TIMEOUT:")
        )

    async def test_pre_hook_failure_stops_before_handler(self):
        calls = []
        registry = self.make_registry(lambda tool_input: calls.append(tool_input) or {})
        result, llm = await self.run_agent(
            registry,
            [native_tool_call("controlled_tool", {"intent_id": "intent-1"})],
            hooks=[FailingPreHook()],
        )

        self.assertEqual(result.status, AgentRunStatus.MANUAL_REVIEW_REQUIRED)
        self.assertEqual(calls, [])
        self.assertEqual(result.tool_rounds, 0)
        self.assertEqual(result.invalid_responses, 0)
        self.assertEqual(len(llm.requests), 1)
        self.assertTrue(result.steps[0].hook_error.startswith("PRE_TOOL_HOOK_FAILED:"))
        self.assertFalse(result.steps[0].observation.data["hook"]["handler_called"])
        self.assertNotIn("private pre-hook failure", result.reason)
        json.dumps(result.to_dict(), ensure_ascii=False)

    async def test_post_hook_failure_preserves_real_observation(self):
        calls = []

        def handler(tool_input):
            calls.append(tool_input)
            return {"status": "OK"}

        result, llm = await self.run_agent(
            self.make_registry(handler),
            [native_tool_call("controlled_tool", {"intent_id": "intent-1"})],
            hooks=[FailingPostHook()],
        )

        self.assertEqual(result.status, AgentRunStatus.MANUAL_REVIEW_REQUIRED)
        self.assertEqual(len(calls), 1)
        self.assertEqual(result.tool_rounds, 1)
        self.assertEqual(result.invalid_responses, 0)
        self.assertTrue(result.steps[0].observation.success)
        self.assertTrue(result.steps[0].hook_error.startswith("POST_TOOL_HOOK_FAILED:"))
        self.assertEqual(len(llm.requests), 1)

    async def test_permission_denial_never_enters_tool_hooks(self):
        order = []
        calls = []
        hook = RecordingHook(order)
        registry = self.make_registry(
            lambda tool_input: calls.append(tool_input) or {},
            operation=ToolOperation.SENSITIVE,
        )
        result, _ = await self.run_agent(
            registry,
            [native_tool_call("controlled_tool", {"intent_id": "intent-1"})],
            hooks=[hook],
        )

        self.assertEqual(result.status, AgentRunStatus.PERMISSION_DENIED)
        self.assertEqual(order, [])
        self.assertEqual(calls, [])
        self.assertEqual(result.tool_rounds, 0)

    async def test_jsonl_audit_is_ordered_and_excludes_payloads(self):
        tool_input = {
            "intent_id": "intent-1",
            "private_arg": "private-argument-value",
        }

        def handler(tool_input):
            return {
                "status": "OK",
                "private_result": "private-result-value",
            }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            result, _ = await self.run_agent(
                self.make_registry(handler, private_input=True),
                [native_tool_call("controlled_tool", tool_input), native_finish()],
                hooks=[JsonlAuditHook(path)],
            )
            raw = path.read_text(encoding="utf-8")
            events = [json.loads(line) for line in raw.splitlines()]

        self.assertEqual(result.status, AgentRunStatus.FINISHED)
        self.assertEqual([event["event_type"] for event in events], [
            "tool.started",
            "tool.finished",
        ])
        self.assertEqual([event["sequence"] for event in events], [1, 2])
        self.assertEqual({event["run_id"] for event in events}, {result.run_id})
        self.assertTrue(events[1]["handler_called"])
        self.assertTrue(events[1]["success"])
        self.assertNotIn("private-argument-value", raw)
        self.assertNotIn("private-result-value", raw)
        self.assertNotIn("raw_response", raw)
        self.assertNotIn("messages", raw)

    async def test_jsonl_audit_records_handler_error_code(self):
        def handler(tool_input):
            raise ValueError("controlled failure")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            result, _ = await self.run_agent(
                self.make_registry(handler),
                [
                    native_tool_call("controlled_tool", {"intent_id": "intent-1"}),
                    native_finish(),
                ],
                hooks=[JsonlAuditHook(path)],
            )
            events = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(result.status, AgentRunStatus.FINISHED)
        self.assertFalse(events[-1]["success"])
        self.assertEqual(events[-1]["error_code"], "TOOL_EXECUTION_FAILED")

    async def test_hook_timeout_fails_before_handler(self):
        calls = []
        result, _ = await self.run_agent(
            self.make_registry(lambda tool_input: calls.append(tool_input) or {}),
            [native_tool_call("controlled_tool", {"intent_id": "intent-1"})],
            hooks=[SlowPreHook()],
            config=OODRecoveryAgentConfig(hook_timeout_seconds=0.001),
        )

        self.assertEqual(result.status, AgentRunStatus.MANUAL_REVIEW_REQUIRED)
        self.assertEqual(calls, [])
        self.assertEqual(result.steps[0].observation.data["hook"]["error_type"], "TimeoutError")

    async def test_hook_cancellation_propagates_and_closes_client(self):
        calls = []
        llm = FakeSDK([
            native_tool_call("controlled_tool", {"intent_id": "intent-1"})
        ])
        agent = OODRecoveryAgent(
            context=self.context,
            llm_agent=llm,
            model="test-model",
            tool_registry=self.make_registry(
                lambda tool_input: calls.append(tool_input) or {}
            ),
            tool_hooks=[CancelledPreHook()],
        )

        with self.assertRaises(asyncio.CancelledError):
            await agent.arun()
        self.assertTrue(llm.closed)
        self.assertEqual(calls, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
