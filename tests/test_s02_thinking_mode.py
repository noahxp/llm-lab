"""S02 約束排程情境測試。"""

from __future__ import annotations

from conftest import make_response
from llm_lab.scenarios.s02_thinking_mode import ThinkingModeScenario


class TestBuildMessages:
    def test_returns_correct_format(self):
        scenario = ThinkingModeScenario()
        messages = scenario.build_messages()
        assert len(messages) == 1
        assert "Math" in messages[0]["content"]
        assert "constraint" in messages[0]["content"].lower()


class TestValidateResponse:
    def test_passing_response(self):
        scenario = ThinkingModeScenario()
        content = (
            "Let me work through this systematically by considering the constraints.\n\n"
            "Case A: Math = Monday AM\n"
            "  Schedule 1: Monday-AM: Math, Monday-PM: English, Tuesday-AM: Science, "
            "Tuesday-PM: History — all constraints satisfied.\n"
            "  Schedule 2: Monday-AM: Math, Monday-PM: Science, Tuesday-AM: History, "
            "Tuesday-PM: English — all constraints satisfied.\n\n"
            "Case B: Math = Monday PM\n"
            "  Schedule 3: Monday-AM: Science, Monday-PM: Math, Tuesday-AM: History, "
            "Tuesday-PM: English — all constraints satisfied.\n\n"
            "Therefore there are 3 valid schedules in total."
        )
        response = make_response(content=content)
        validations = scenario.validate_response(response)
        assert len(validations) == 5
        assert all(v.passed for v in validations)

    def test_failing_wrong_count(self):
        scenario = ThinkingModeScenario()
        content = (
            "Let me analyze the constraints step by step.\n\n"
            "After checking all cases, I found that there are 4 valid schedules:\n"
            "Monday-AM: Math, Monday-PM: English, Tuesday-AM: Science, Tuesday-PM: History\n"
            "Monday-AM: Math, Monday-PM: Science, Tuesday-AM: History, Tuesday-PM: English\n"
            "Monday-AM: Science, Monday-PM: Math, Tuesday-AM: History, Tuesday-PM: English\n"
            "Monday-AM: Math, Monday-PM: History, Tuesday-AM: Science, Tuesday-PM: English\n"
            "Therefore 4 possible schedules exist."
        )
        response = make_response(content=content)
        validations = scenario.validate_response(response)
        assert validations[0].passed       # 非空
        assert validations[1].passed       # 有步驟
        assert validations[2].passed       # 長度夠
        assert not validations[3].passed   # 數量錯誤（4 不是 3）

    def test_failing_response_short(self):
        scenario = ThinkingModeScenario()
        response = make_response(content="There are 3 valid schedules.")
        validations = scenario.validate_response(response)
        assert not validations[2].passed   # 長度不夠

    def test_failing_response_empty(self):
        scenario = ThinkingModeScenario()
        response = make_response(content="")
        validations = scenario.validate_response(response)
        assert not validations[0].passed
