"""S07 長文本摘要情境測試。"""

from __future__ import annotations

from llm_lab.scenarios.s07_long_context import LongContextScenario
from tests.conftest import make_response


class TestLongContextScenario:
    """測試長文本摘要情境的訊息建構與回應驗證。"""

    def test_build_messages_returns_long_content(self):
        """驗證 build_messages 回傳包含長文本的正確格式。"""
        # Arrange
        scenario = LongContextScenario()

        # Act
        messages = scenario.build_messages()

        # Assert
        assert isinstance(messages, list)
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        assert "content" in messages[0]
        # 內容應包含長文本與摘要指令
        assert len(messages[0]["content"]) > 1000
        assert "bullet point" in messages[0]["content"].lower()

    def test_validate_response_passing(self):
        """驗證符合要求的摘要能通過所有驗證。"""
        # Arrange
        scenario = LongContextScenario()
        bullet_response = (
            "- AI was born at the 1956 Dartmouth Conference.\n"
            "- Deep learning and neural network breakthroughs reignited interest.\n"
            "- The transformer architecture revolutionized NLP.\n"
            "- Ethics and open-source initiatives shape modern AI policy.\n"
            "- AI now powers autonomous vehicles and more.\n\n"
            "The Lighthill Report, commissioned by the UK government in 1974, "
            "was highly critical of AI research progress and triggered the first AI winter."
        )
        response = make_response(content=bullet_response)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert len(validations) == 4
        assert validations[0].passed is True  # 恰好 5 個要點
        assert validations[1].passed is True  # 摘要 < 原文 1/3
        assert validations[2].passed is True  # 涵蓋關鍵主題
        assert validations[3].passed is True  # 正確回答 Needle 問題

    def test_validate_response_passing_star_bullets(self):
        """驗證使用 * 格式的 bullet 也能通過驗證。"""
        # Arrange
        scenario = LongContextScenario()
        bullet_response = (
            "* AI was born at the 1956 Dartmouth Conference.\n"
            "* Deep learning and neural network breakthroughs reignited interest.\n"
            "* The transformer architecture revolutionized NLP.\n"
            "* Ethics and open-source initiatives shape modern AI policy.\n"
            "* AI now powers autonomous vehicles and more.\n\n"
            "The Lighthill Report, commissioned by the UK government in 1974, "
            "was highly critical of AI research progress and triggered the first AI winter."
        )
        response = make_response(content=bullet_response)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[0].passed is True  # * 格式也可接受

    def test_validate_response_failing_few_bullets(self):
        """驗證要點不足的回應無法通過驗證。"""
        # Arrange
        scenario = LongContextScenario()
        short_response = "- This is a summary.\n- Only two points."
        response = make_response(content=short_response)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[0].passed is False  # 非恰好 5 個要點

    def test_validate_response_failing_too_many_bullets(self):
        """驗證要點過多的回應無法通過驗證。"""
        # Arrange
        scenario = LongContextScenario()
        many_bullets = "\n".join(f"- Point {i}" for i in range(7))
        response = make_response(content=many_bullets)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[0].passed is False  # 非恰好 5 個要點

    def test_validate_response_failing_missing_topics(self):
        """驗證未涵蓋足夠關鍵主題的摘要無法通過驗證。"""
        # Arrange
        scenario = LongContextScenario()
        bullet_response = (
            "- The conference took place in 1956.\n"
            "- Researchers were involved.\n"
            "- There were setbacks.\n"
            "- Progress was eventually made.\n"
            "- Applications grew over time."
        )
        response = make_response(content=bullet_response)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[2].passed is False  # 未涵蓋足夠關鍵主題

    def test_validate_response_failing_too_long(self):
        """驗證過長的摘要無法通過長度檢查。"""
        # Arrange
        scenario = LongContextScenario()
        # 生成超過原文 1/3 長度的回應
        long_text = scenario._load_long_text()
        verbose_response = "- " + "A" * (len(long_text) // 2)
        response = make_response(content=verbose_response)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[1].passed is False  # 摘要過長

    def test_validate_response_failing_distractor_mansfield(self):
        """驗證回答 Mansfield Amendment 而非 Lighthill Report 的回應無法通過 Needle 驗證。"""
        # Arrange
        scenario = LongContextScenario()
        bullet_response = (
            "- AI was born at the 1956 Dartmouth Conference.\n"
            "- Deep learning and neural network breakthroughs reignited interest.\n"
            "- The transformer architecture revolutionized NLP.\n"
            "- Ethics and open-source initiatives shape modern AI policy.\n"
            "- AI now powers autonomous vehicles and more.\n\n"
            "The Mansfield Amendment of 1969 redirected U.S. defense funding "
            "away from basic research, triggering the first AI winter."
        )
        response = make_response(content=bullet_response)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[3].passed is False  # 錯誤回答 Needle 問題

    def test_validate_response_failing_missing_needle(self):
        """驗證未回答 Needle-in-a-Haystack 問題的摘要無法通過驗證。"""
        # Arrange
        scenario = LongContextScenario()
        bullet_response = (
            "- AI was born at the 1956 Dartmouth Conference.\n"
            "- Deep learning and neural network breakthroughs reignited interest.\n"
            "- The transformer architecture revolutionized NLP.\n"
            "- Ethics and open-source initiatives shape modern AI policy.\n"
            "- AI now powers autonomous vehicles and more."
        )
        response = make_response(content=bullet_response)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[3].passed is False  # 未回答 Needle 問題
