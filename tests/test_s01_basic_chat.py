"""S01 博弈推理情境測試。"""

from __future__ import annotations

from conftest import make_response
from llm_lab.scenarios.s01_basic_chat import BasicChatScenario


class TestBuildMessages:
    def test_returns_correct_format(self):
        scenario = BasicChatScenario()
        messages = scenario.build_messages()
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        assert "23 stones" in messages[0]["content"]


class TestValidateResponse:
    def test_passing_response(self):
        scenario = BasicChatScenario()
        content = (
            "Alice wins with optimal play. The key insight is that positions that are "
            "multiples of 3 are losing positions (P-positions). Since 23 mod 3 = 2, "
            "Alice should take 2 stones on her first move, leaving 21 (a multiple of 3) "
            "for Bob. From there, whatever Bob takes (1, 2, or 4), Alice can always "
            "respond to return the pile to a multiple of 3. Eventually Bob faces 3 stones, "
            "and no matter what he takes, Alice wins."
        )
        response = make_response(content=content)
        validations = scenario.validate_response(response)
        assert len(validations) == 4
        assert all(v.passed for v in validations)

    def test_failing_bob_wins(self):
        scenario = BasicChatScenario()
        content = (
            "Bob wins this game. The strategy involves taking stones in groups of 3. "
            "Bob should mirror Alice's moves to maintain control of the pile."
        )
        response = make_response(content=content)
        validations = scenario.validate_response(response)
        assert validations[0].passed
        assert not validations[1].passed

    def test_failing_wrong_first_move(self):
        scenario = BasicChatScenario()
        content = (
            "Alice wins. She should take 4 stones first, leaving 19. "
            "This gives her a strategic advantage based on multiples of 3."
        )
        response = make_response(content=content)
        validations = scenario.validate_response(response)
        assert validations[1].passed
        assert not validations[2].passed

    def test_failing_no_insight(self):
        scenario = BasicChatScenario()
        content = "Alice wins by taking 2 stones first and then playing carefully."
        response = make_response(content=content)
        validations = scenario.validate_response(response)
        assert validations[1].passed
        assert validations[2].passed
        assert not validations[3].passed

    def test_failing_empty(self):
        scenario = BasicChatScenario()
        response = make_response(content="")
        validations = scenario.validate_response(response)
        assert not validations[0].passed
