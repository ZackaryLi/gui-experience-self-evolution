import copy
import json
import unittest
from types import SimpleNamespace

from plan_generation_ood import (
    AgentRunStatus,
    DefaultPermissionPolicy,
    OODRecoveryAgent,
    PermissionDecision,
    PermissionOutcome,
    RecoveryContext,
    RecoveryState,
    ToolCall,
    ToolDefinition,
    ToolOperation,
    ToolRegistry,
)


def native_tool_call(name, tool_input):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": "call-permission-1",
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
            "reason": "工具结果已读取",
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


class BrokenPolicy:
    def evaluate(self, context, definition, call):
        raise RuntimeError("controlled policy failure")


class AllowPolicy:
    def evaluate(self, context, definition, call):
        return PermissionDecision(
            outcome=PermissionOutcome.ALLOW,
            reason_code="CUSTOM_POLICY_ALLOW",
            reason="测试自定义策略放行",
            tool=definition.name,
            intent_id=context.intent_id,
        )


class RecoveryAgentSafetyTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.context = RecoveryContext(
            intent_id="intent-1",
            state=RecoveryState.EXPERIENCE_EXPLORING,
        )

    async def run_agent(self, registry, responses, permission_policy=None):
        llm = FakeSDK(responses)
        result = await OODRecoveryAgent(
            context=self.context,
            llm_agent=llm,
            model="test-model",
            tool_registry=registry,
            permission_policy=permission_policy,
        ).arun()
        self.assertTrue(llm.closed)
        return result, llm

    def make_registry(self, operation, calls, requires_intent_scope=True):
        def handler(tool_input):
            calls.append(tool_input)
            return {"status": "OK"}

        definition = ToolDefinition(
            name="controlled_tool",
            description="用于验证权限边界的受控工具",
            input_schema={
                "type": "object",
                "properties": {"intent_id": {"type": "string"}},
                "additionalProperties": False,
            },
            handler=handler,
            operation=operation,
            requires_intent_scope=requires_intent_scope,
        )
        return ToolRegistry([definition])

    async def test_read_only_within_intent_is_allowed(self):
        calls = []
        registry = self.make_registry(ToolOperation.READ_ONLY, calls)
        result, llm = await self.run_agent(registry, [
            native_tool_call("controlled_tool", {"intent_id": "intent-1"}),
            native_finish(),
        ])

        self.assertEqual(result.status, AgentRunStatus.FINISHED)
        self.assertEqual(result.tool_rounds, 1)
        self.assertEqual(result.invalid_responses, 0)
        self.assertEqual(calls, [{"intent_id": "intent-1"}])
        self.assertEqual(
            result.steps[0].permission.outcome,
            PermissionOutcome.ALLOW,
        )
        self.assertEqual(llm.requests[1]["messages"][-1]["role"], "tool")

    async def test_cross_intent_read_is_denied_before_handler(self):
        calls = []
        registry = self.make_registry(ToolOperation.READ_ONLY, calls)
        result, llm = await self.run_agent(registry, [
            native_tool_call("controlled_tool", {"intent_id": "intent-2"}),
        ])

        self.assertEqual(result.status, AgentRunStatus.PERMISSION_DENIED)
        self.assertEqual(result.steps[0].permission.reason_code, "INTENT_SCOPE_VIOLATION")
        self.assertEqual(result.tool_rounds, 0)
        self.assertEqual(result.invalid_responses, 0)
        self.assertEqual(calls, [])
        self.assertEqual(len(llm.requests), 1)
        self.assertFalse(result.steps[0].observation.success)
        json.dumps(result.to_dict(), ensure_ascii=False)

    async def test_unknown_operation_requires_manual_review(self):
        calls = []
        registry = self.make_registry(ToolOperation.UNKNOWN, calls)
        result, _ = await self.run_agent(registry, [
            native_tool_call("controlled_tool", {"intent_id": "intent-1"}),
        ])

        self.assertEqual(result.status, AgentRunStatus.MANUAL_REVIEW_REQUIRED)
        self.assertEqual(result.steps[0].permission.reason_code, "UNKNOWN_TOOL_OPERATION")
        self.assertEqual(result.tool_rounds, 0)
        self.assertEqual(calls, [])

    async def test_experiment_is_not_authorized_by_default(self):
        calls = []
        registry = self.make_registry(ToolOperation.EXPERIMENT, calls)
        result, _ = await self.run_agent(registry, [
            native_tool_call("controlled_tool", {"intent_id": "intent-1"}),
        ])

        self.assertEqual(result.status, AgentRunStatus.MANUAL_REVIEW_REQUIRED)
        self.assertEqual(result.steps[0].permission.reason_code, "EXPERIMENT_NOT_AUTHORIZED")
        self.assertEqual(calls, [])

    async def test_sensitive_operation_is_denied(self):
        calls = []
        registry = self.make_registry(ToolOperation.SENSITIVE, calls)
        result, _ = await self.run_agent(registry, [
            native_tool_call("controlled_tool", {"intent_id": "intent-1"}),
        ])

        self.assertEqual(result.status, AgentRunStatus.PERMISSION_DENIED)
        self.assertEqual(result.steps[0].permission.reason_code, "SENSITIVE_OPERATION")
        self.assertEqual(calls, [])

    async def test_policy_error_fails_closed(self):
        calls = []
        registry = self.make_registry(ToolOperation.READ_ONLY, calls)
        result, _ = await self.run_agent(
            registry,
            [native_tool_call("controlled_tool", {"intent_id": "intent-1"})],
            permission_policy=BrokenPolicy(),
        )

        self.assertEqual(result.status, AgentRunStatus.MANUAL_REVIEW_REQUIRED)
        self.assertEqual(result.steps[0].permission.reason_code, "PERMISSION_POLICY_ERROR")
        self.assertEqual(
            result.steps[0].permission.details["error_type"],
            "RuntimeError",
        )
        self.assertEqual(calls, [])

    async def test_custom_policy_can_replace_default_rules(self):
        calls = []
        registry = self.make_registry(ToolOperation.UNKNOWN, calls)
        result, _ = await self.run_agent(
            registry,
            [
                native_tool_call("controlled_tool", {"intent_id": "intent-1"}),
                native_finish(),
            ],
            permission_policy=AllowPolicy(),
        )

        self.assertEqual(result.status, AgentRunStatus.FINISHED)
        self.assertEqual(result.steps[0].permission.reason_code, "CUSTOM_POLICY_ALLOW")
        self.assertEqual(calls, [{"intent_id": "intent-1"}])

    def test_default_policy_requires_intent_when_scope_is_declared(self):
        definition = ToolDefinition(
            name="scoped_read",
            description="scoped read",
            input_schema={"type": "object"},
            handler=lambda tool_input: {},
            operation=ToolOperation.READ_ONLY,
            requires_intent_scope=True,
        )
        decision = DefaultPermissionPolicy().evaluate(
            self.context,
            definition,
            ToolCall(tool="scoped_read", input={}),
        )
        self.assertEqual(decision.outcome, PermissionOutcome.DENY)
        self.assertEqual(decision.reason_code, "INTENT_SCOPE_REQUIRED")

    def test_default_tools_declare_read_only_scope(self):
        from plan_generation_ood import build_default_tool_registry

        registry = build_default_tool_registry(self.context)
        for definition in registry.describe():
            self.assertEqual(definition["operation"], "READ_ONLY")
            self.assertTrue(definition["requires_intent_scope"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
