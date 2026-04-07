"""S06 函式呼叫情境：驗證模型能正確使用 tool calling 功能。"""

from __future__ import annotations

import time

from llm_lab.client import ChatResponse, OllamaClient
from llm_lab.scenarios.base import BaseScenario, ScenarioResult, ValidationItem

_FUNCTION_CALLING_PROMPT = "What is the current weather in Taipei?"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name",
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit",
                    },
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_news",
            "description": "Get latest news for a topic",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "News topic",
                    },
                },
                "required": ["topic"],
            },
        },
    },
]


class FunctionCallingScenario(BaseScenario):
    """函式呼叫情境，驗證模型的 tool calling 能力。"""

    scenario_id: str = "S06"
    name: str = "Function Calling"
    description: str = "驗證模型能正確使用 tool calling 功能"

    def build_messages(self) -> list[dict]:
        """建構函式呼叫的 messages。"""
        return [{"role": "user", "content": _FUNCTION_CALLING_PROMPT}]

    def validate_response(self, response: ChatResponse) -> list[ValidationItem]:
        """驗證回應包含正確的 tool call。"""
        has_tool_calls = bool(response.tool_calls)

        # 檢查第一個 tool call 的函式名稱
        first_name_ok = False
        args_has_city = False
        if response.tool_calls and len(response.tool_calls) > 0:
            first_call = response.tool_calls[0]
            func = first_call.get("function", {})
            first_name_ok = func.get("name") == "get_weather"
            args = func.get("arguments", {})
            args_has_city = "city" in args

        # 檢查 city 參數值是否包含 "taipei"（不區分大小寫）
        city_value_ok = False
        if response.tool_calls and len(response.tool_calls) > 0:
            first_call = response.tool_calls[0]
            func = first_call.get("function", {})
            args = func.get("arguments", {})
            city_val = str(args.get("city", "")).lower()
            city_value_ok = "taipei" in city_val

        return [
            ValidationItem(
                label="回應包含 tool_calls",
                passed=has_tool_calls,
            ),
            ValidationItem(
                label="第一個 tool call 為 get_weather",
                passed=first_name_ok,
            ),
            ValidationItem(
                label="參數包含 city",
                passed=args_has_city,
            ),
            ValidationItem(
                label="city 參數值正確",
                passed=city_value_ok,
            ),
        ]

    def run(self, client: OllamaClient) -> ScenarioResult:
        """執行情境：使用 chat_with_tools 呼叫 API。若模型不支援 tool calling 則標記 SKIP。"""
        messages = self.build_messages()
        prompt_preview = messages[-1].get("content", "")[:200]

        start = time.perf_counter()
        try:
            response = client.chat_with_tools(messages, tools=TOOLS)
        except RuntimeError:
            # Ollama 對該模型不支援 tool calling，回傳 SKIP 結果
            elapsed = time.perf_counter() - start
            from llm_lab.client import ChatResponse

            skip_response = ChatResponse(content="[SKIP] 模型不支援 tool calling")
            return ScenarioResult(
                scenario_id=self.scenario_id,
                scenario_name=self.name,
                success=False,
                response=skip_response,
                validations=[
                    ValidationItem(label="模型支援 tool calling", passed=False),
                ],
                execution_time_s=round(elapsed, 2),
                prompt_preview=prompt_preview,
            )
        elapsed = time.perf_counter() - start

        validations = self.validate_response(response)
        all_passed = all(v.passed for v in validations)

        return ScenarioResult(
            scenario_id=self.scenario_id,
            scenario_name=self.name,
            success=all_passed,
            response=response,
            validations=validations,
            execution_time_s=round(elapsed, 2),
            prompt_preview=prompt_preview,
        )
