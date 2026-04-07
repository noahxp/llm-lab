"""S10 創意寫作情境測試。"""

from __future__ import annotations

from llm_lab.scenarios.s10_creative_writing import CreativeWritingScenario
from tests.conftest import make_response


class TestCreativeWritingScenario:
    """測試創意寫作情境的訊息建構與回應驗證。"""

    def test_build_messages_returns_correct_format(self):
        """驗證 build_messages 回傳包含對話寫作指令的正確格式。"""
        # Arrange
        scenario = CreativeWritingScenario()

        # Act
        messages = scenario.build_messages()

        # Assert
        assert isinstance(messages, list)
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        assert "NOVA" in messages[0]["content"]
        assert "ECHO" in messages[0]["content"]

    def test_validate_response_passing(self):
        """驗證符合所有限制條件的對話能通過所有驗證。"""
        # Arrange
        scenario = CreativeWritingScenario()
        content = (
            "NOVA: Creativity is about producing novel combinations, "
            "and AI systems like DALL-E do exactly that every day.\n"
            "ECHO: Producing novel combinations isn't creativity — "
            "it's sophisticated pattern matching without understanding.\n"
            "NOVA: But human creativity also builds on patterns learned "
            "from experience; we just romanticize the process.\n"
            "ECHO: There's a key difference — humans feel the urge to "
            "create, while AI only executes when prompted.\n"
            "NOVA: Motivation doesn't define creativity; the output does. "
            "A painting's beauty doesn't diminish if painted without passion.\n"
            "ECHO: You say output matters most, but that's exactly my point — "
            "AI output lacks the intentional meaning that makes art resonate.\n"
            "NOVA: If meaning comes from the audience's interpretation, then "
            "AI art is as meaningful as any human work.\n"
            "ECHO: Perhaps we're both wrong to draw a hard line — maybe "
            "creativity exists on a spectrum, and AI occupies a new region of it.\n"
            "NOVA: I can agree with that. The real question isn't whether AI "
            "is creative, but what kind of creativity it represents.\n"
            "ECHO: On that, we finally agree — it's a new category entirely, "
            "neither human nor mechanical."
        )
        response = make_response(content=content)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert len(validations) == 4
        assert all(v.passed for v in validations)

    def test_validate_response_failing_missing_speaker(self):
        """驗證缺少其中一位說話者的回應無法通過驗證。"""
        # Arrange
        scenario = CreativeWritingScenario()
        content = (
            "NOVA: AI is truly creative because it generates novel outputs.\n"
            "NOVA: Consider how DALL-E creates images never seen before.\n"
            "NOVA: Human creativity also relies on learned patterns.\n"
            "NOVA: The output is what matters, not the process.\n"
            "NOVA: Art is defined by the audience's experience.\n"
            "NOVA: Creativity exists on a spectrum.\n"
            "NOVA: We should embrace AI as a new form of creator.\n"
            "NOVA: The future of creativity includes artificial minds."
        )
        response = make_response(content=content)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[0].passed is False  # 缺少 ECHO
        assert validations[2].passed is False  # 未交替發言

    def test_validate_response_failing_no_alternation(self):
        """驗證未交替發言的回應無法通過驗證。"""
        # Arrange
        scenario = CreativeWritingScenario()
        content = (
            "NOVA: AI can be creative through novel generation.\n"
            "NOVA: Just look at what DALL-E can produce.\n"
            "ECHO: But that's not real creativity.\n"
            "ECHO: It's just pattern matching.\n"
            "NOVA: I disagree — output defines creativity.\n"
            "ECHO: We might both be partly right.\n"
            "NOVA: Agreed, creativity is a spectrum.\n"
            "ECHO: Yes, a new kind of creativity."
        )
        response = make_response(content=content)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[2].passed is False  # 未交替發言

    def test_validate_response_failing_too_short(self):
        """驗證過短的回應無法通過長度檢查。"""
        # Arrange
        scenario = CreativeWritingScenario()
        content = (
            "NOVA: AI is creative.\n"
            "ECHO: No it isn't.\n"
            "NOVA: Yes.\n"
            "ECHO: No.\n"
            "NOVA: Maybe.\n"
            "ECHO: Fine."
        )
        response = make_response(content=content)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[3].passed is False  # 長度不足
