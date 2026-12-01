import copy
import json
import unittest
from types import SimpleNamespace

from plan_generation_ood import (
    AgentRunStatus,
    DiagnosisReport,
    EvidenceRef,
    ExperienceDraft,
    OODRecoveryAgent,
    OODRecoveryAgentConfig,
    RecoveryContext,
    RecoveryDecision,
    RecoveryState,
)


def tool_response(call_id, tool, tool_input):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": call_id,
            "type": "function",
            "function": {
                "name": tool,
                "arguments": json.dumps(tool_input, ensure_ascii=False),
            },
        }],
    }


class ScriptedLLM:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.message_history = []
        self.tools_history = []
        self.tool_choices = []
        self.models = []
        self.closed = False
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self.create)
        )

    async def create(self, model, messages, tools, tool_choice, temperature=0.1):
        # 断点建议：这里模拟 AsyncOpenAI.chat.completions.create。
        self.models.append(model)
        self.message_history.append(copy.deepcopy(messages))
        self.tools_history.append(copy.deepcopy(tools))
        self.tool_choices.append(tool_choice)
        response = next(self.responses)
        print(f"\n[LLM 第 {len(self.message_history)} 次调用]")
        print("消息角色：", [message["role"] for message in messages])
        print(json.dumps(response, ensure_ascii=False, indent=2))
        message = SimpleNamespace(
            model_dump=lambda exclude_none: copy.deepcopy(response)
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)]
        )

    async def close(self):
        self.closed = True


class RecoveryAgentDebugTest(unittest.IsolatedAsyncioTestCase):
    async def test_observe_four_tools_then_finish(self):
        context = RecoveryContext(
            intent_id="intent-debug-1",
            state=RecoveryState.EXPERIENCE_EXPLORING,
            diagnosis=DiagnosisReport(
                intent_id="intent-debug-1",
                baseline_plan_id="baseline-debug-1",
                attempt_results=[],
                progress_by_attempt={},
                failure_patterns=[],
                summary="两次尝试都在搜索结果页重复点击无结果条目。",
            ),
            current_experience=ExperienceDraft(
                experience_id="experience-v1",
                intent_id="intent-debug-1",
                version=1,
                hypothesis="重复点击来自搜索范围过窄。",
                applicable_scope="目标 App 的搜索结果页",
                trigger_conditions=["首次搜索没有目标结果"],
                strategy="检查搜索范围后，更换一个同义关键词。",
                expected_stage="进入目标详情页",
                evidence_refs=[EvidenceRef("session-1", ["step2"])],
            ),
            evidence_refs=[EvidenceRef("session-1", ["step1", "step2"])],
            history=[
                {
                    "intent_id": "intent-debug-1",
                    "experiment_id": "experiment-1",
                    "experience_id": "experience-v1",
                    "summary": "首次尝试没有取得业务进展。",
                }
            ],
        )
        responses = [
            tool_response(
                "call-1",
                "get_recovery_context",
                {"intent_id": "intent-debug-1"},
            ),
            tool_response(
                "call-2",
                "get_diagnosis_report",
                {"intent_id": "intent-debug-1"},
            ),
            tool_response(
                "call-3",
                "query_experiment_history",
                {
                    "intent_id": "intent-debug-1",
                    "experiment_id": "experiment-1",
                    "limit": 1,
                },
            ),
            tool_response(
                "call-4",
                "get_experience_version",
                {
                    "intent_id": "intent-debug-1",
                    "experience_id": "experience-v1",
                },
            ),
            {
                "role": "assistant",
                "content": json.dumps({
                    "decision": "REVISE_EXPERIENCE",
                    "reason": "已有诊断和历史证据，建议修订搜索策略经验。",
                    "evidence_refs": [
                        {"sessionid": "session-1", "step_ids": ["step2"]}
                    ],
                }, ensure_ascii=False),
            },
        ]
        llm = ScriptedLLM(responses)
        agent = OODRecoveryAgent(
            context=context,
            llm_agent=llm,
            model="test-model",
            config=OODRecoveryAgentConfig(
                max_tool_rounds=4,
                max_invalid_responses=2,
            ),
        )

        # 断点建议：进入 arun()，观察原生 tool_call 解析和 tool 消息回写。
        result = await agent.arun()

        print("\n[逐步执行记录]")
        for step in result.steps:
            action = step.action
            action_name = action.action.value if action else "invalid"
            observation = step.observation.to_dict() if step.observation else None
            print(json.dumps({
                "step_id": step.step_id,
                "action": action_name,
                "tool": action.tool_call.tool if action and action.tool_call else None,
                "observation": observation,
                "validation_error": step.validation_error,
            }, ensure_ascii=False, indent=2))

        self.assertEqual(result.status, AgentRunStatus.FINISHED)
        self.assertEqual(result.decision, RecoveryDecision.REVISE_EXPERIENCE)
        self.assertEqual(result.llm_calls, 5)
        self.assertEqual(result.tool_rounds, 4)
        self.assertEqual(result.invalid_responses, 0)
        self.assertEqual(len(result.steps), 5)
        self.assertTrue(llm.closed)
        self.assertTrue(all(model == "test-model" for model in llm.models))
        self.assertEqual(
            [step.observation.tool for step in result.steps[:-1]],
            [
                "get_recovery_context",
                "get_diagnosis_report",
                "query_experiment_history",
                "get_experience_version",
            ],
        )

        first_messages = llm.message_history[0]
        self.assertEqual([message["role"] for message in first_messages], ["system", "user"])
        self.assertNotIn("已有动作和工具结果", first_messages[0]["content"])
        self.assertNotIn("get_recovery_context", first_messages[0]["content"])
        self.assertEqual(
            [tool["function"]["name"] for tool in llm.tools_history[0]],
            [
                "get_recovery_context",
                "get_diagnosis_report",
                "query_experiment_history",
                "get_experience_version",
            ],
        )
        self.assertTrue(all(choice == "auto" for choice in llm.tool_choices))

        for index, messages in enumerate(llm.message_history):
            self.assertEqual(len(messages), 2 + index * 2)
            self.assertEqual(messages[0]["role"], "system")
        second_messages = llm.message_history[1]
        self.assertEqual(second_messages[-2]["role"], "assistant")
        self.assertEqual(second_messages[-2]["tool_calls"][0]["id"], "call-1")
        self.assertEqual(second_messages[-1]["role"], "tool")
        self.assertEqual(second_messages[-1]["tool_call_id"], "call-1")
        self.assertEqual(context.state, RecoveryState.EXPERIENCE_EXPLORING)
        self.assertEqual(context.current_experience.version, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
