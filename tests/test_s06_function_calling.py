"""S06 函式呼叫情境測試。"""

from __future__ import annotations

from conftest import make_response
from llm_lab.scenarios.s06_function_calling import FunctionCallingScenario


class TestBuildMessages:
    """測試 build_messages 方法。"""

    def test_returns_correct_format(self):
        # Arrange
        scenario = FunctionCallingScenario()

        # Act
        messages = scenario.build_messages()

        # Assert
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        assert "weather" in messages[0]["content"].lower()
        assert "Taipei" in messages[0]["content"]


class TestValidateResponse:
    """測試 validate_response 方法。"""

    def test_passing_response(self):
        # Arrange
        scenario = FunctionCallingScenario()
        tool_calls = [
            {
                "function": {
                    "name": "get_weather",
                    "arguments": {"city": "Taipei"},
                },
            }
        ]
        response = make_response(content="", tool_calls=tool_calls)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert len(validations) == 4
        assert all(v.passed for v in validations)

    def test_failing_response_no_tool_calls(self):
        # Arrange
        scenario = FunctionCallingScenario()
        response = make_response(
            content="The weather in Taipei is sunny.", tool_calls=None
        )

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert not validations[0].passed   # 無 tool_calls
        assert not validations[1].passed   # 非 get_weather
        assert not validations[2].passed   # 無 city 參數

    def test_failing_response_wrong_function(self):
        # Arrange
        scenario = FunctionCallingScenario()
        tool_calls = [
            {
                "function": {
                    "name": "get_news",
                    "arguments": {"topic": "weather"},
                },
            }
        ]
        response = make_response(content="", tool_calls=tool_calls)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[0].passed       # 有 tool_calls
        assert not validations[1].passed   # 非 get_weather
        assert not validations[2].passed   # 無 city 參數

    def test_failing_response_wrong_city_value(self):
        # Arrange — 函式正確但 city 參數值錯誤
        scenario = FunctionCallingScenario()
        tool_calls = [
            {
                "function": {
                    "name": "get_weather",
                    "arguments": {"city": "Tokyo"},
                },
            }
        ]
        response = make_response(content="", tool_calls=tool_calls)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[0].passed       # 有 tool_calls
        assert validations[1].passed       # 為 get_weather
        assert validations[2].passed       # 有 city 參數
        assert not validations[3].passed   # city 值不正確
