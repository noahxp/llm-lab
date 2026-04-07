"""S09 數列推理情境測試。"""

from __future__ import annotations

from llm_lab.scenarios.s09_math_reasoning import MathReasoningScenario
from tests.conftest import make_response


class TestMathReasoningScenario:
    """測試數列推理情境的訊息建構與回應驗證。"""

    def test_build_messages_returns_correct_format(self):
        scenario = MathReasoningScenario()
        messages = scenario.build_messages()
        assert isinstance(messages, list)
        assert len(messages) == 1
        assert "a₁ = 2" in messages[0]["content"]

    def test_validate_response_passing(self):
        scenario = MathReasoningScenario()
        content = (
            "Step 1: Compute the first few terms using aₙ = 2·aₙ₋₁ - aₙ₋₂ + 1:\n"
            "a₃ = 2(5) - 2 + 1 = 9\n"
            "a₄ = 2(9) - 5 + 1 = 14\n"
            "a₅ = 2(14) - 9 + 1 = 20\n"
            "a₆ = 2(20) - 14 + 1 = 27\n\n"
            "Step 2: The second differences are constant (=1), so this is quadratic.\n"
            "Let aₙ = An² + Bn + C. Substituting a₁=2, a₂=5, a₃=9:\n"
            "A + B + C = 2\n4A + 2B + C = 5\n9A + 3B + C = 9\n"
            "Solving: A=1/2, B=3/2, C=0.\n"
            "Therefore aₙ = n(n+3)/2.\n\n"
            "Step 3: a₁₀ = 10(13)/2 = 65."
        )
        response = make_response(content=content)
        validations = scenario.validate_response(response)
        assert len(validations) == 5
        assert all(v.passed for v in validations)

    def test_failing_wrong_intermediate(self):
        scenario = MathReasoningScenario()
        content = (
            "Step 1: Compute terms:\n"
            "a₃ = 9\na₄ = 15\na₅ = 22\na₆ = 30\n\n"
            "Step 2: Formula is n(n+4)/2.\n"
            "Step 3: a₁₀ = 10(14)/2 = 70."
        )
        response = make_response(content=content)
        validations = scenario.validate_response(response)
        assert validations[1].passed is False  # a₄=15 非 14，命中不足 3 個

    def test_failing_wrong_formula(self):
        scenario = MathReasoningScenario()
        content = (
            "Step 1: Compute terms:\n"
            "a_3 = 9\na_4 = 14\na_5 = 20\na_6 = 27\n\n"
            "Step 2: The formula is aₙ = n² + 1.\n"
            "Step 3: a₁₀ = 101."
        )
        response = make_response(content=content)
        validations = scenario.validate_response(response)
        assert validations[1].passed is True   # 中間值正確
        assert validations[2].passed is False  # 公式錯誤
        assert validations[3].passed is False  # a₁₀ 錯誤

    def test_failing_too_short(self):
        scenario = MathReasoningScenario()
        content = "a₃=9, a₄=14, a₅=20, a₆=27. Formula: n(n+3)/2. a₁₀=65."
        response = make_response(content=content)
        validations = scenario.validate_response(response)
        assert validations[0].passed is False  # 長度不足
