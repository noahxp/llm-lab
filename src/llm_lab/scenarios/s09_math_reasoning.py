"""S09 數列推理情境：驗證模型能推導自訂遞迴數列的封閉公式。"""

from __future__ import annotations

import re

from llm_lab.client import ChatResponse
from llm_lab.scenarios.base import BaseScenario, ValidationItem

_MATH_PROMPT = (
    "Solve this step by step:\n\n"
    "Define a sequence where a₁ = 2, a₂ = 5, and for n ≥ 3:\n"
    "    aₙ = 2·aₙ₋₁ - aₙ₋₂ + 1\n\n"
    "1. Compute a₃, a₄, a₅, and a₆.\n"
    "2. Find a closed-form formula for aₙ (express in terms of n only).\n"
    "3. Use your formula to compute a₁₀.\n\n"
    "Show all your work for each part."
)

# 正確值：a₁=2, a₂=5, a₃=9, a₄=14, a₅=20, a₆=27, ..., a₁₀=65
# 封閉公式：aₙ = n(n+3)/2

# 用於偵測推理步驟的關鍵詞
_STEP_INDICATORS = ("step", "first", "then", "therefore", "formula", "compute", "substitut")


class MathReasoningScenario(BaseScenario):
    """數列推理情境，驗證模型能推導自訂遞迴數列的封閉公式。"""

    scenario_id: str = "S09"
    name: str = "Math Reasoning"
    description: str = "驗證模型對自訂遞迴數列的精確計算與封閉公式推導"

    def build_messages(self) -> list[dict]:
        """建構數列推理問題的 messages。"""
        return [{"role": "user", "content": _MATH_PROMPT}]

    def validate_response(self, response: ChatResponse) -> list[ValidationItem]:
        """驗證回應包含正確的中間值、封閉公式與最終答案。"""
        content = response.content
        lower = content.lower()

        # 驗證中間計算值（至少命中 a₃=9, a₄=14, a₅=20, a₆=27 中的 3 個）
        # 找同一行中出現 a₃/a_3/a(3) 且行尾結果為目標值的情況
        def _line_has(marker: str, value: str) -> bool:
            """檢查某行是否同時含有 marker 與以 value 結尾的等式。"""
            for line in content.split("\n"):
                if marker in line and re.search(rf"=\s*{value}\b", line):
                    return True
            return False

        intermediate_checks = [
            _line_has("₃", "9") or _line_has("_3", "9") or _line_has("a3", "9"),
            _line_has("₄", "14") or _line_has("_4", "14") or _line_has("a4", "14"),
            _line_has("₅", "20") or _line_has("_5", "20") or _line_has("a5", "20"),
            _line_has("₆", "27") or _line_has("_6", "27") or _line_has("a6", "27"),
        ]
        intermediate_ok = sum(intermediate_checks) >= 3

        # 驗證 a₁₀ = 65
        a10_ok = bool(re.search(r"a.{0,4}10\s*=\s*65\b|\b65\b", content))

        # 驗證封閉公式（多種等價表達）
        formula_ok = bool(re.search(
            r"n\s*\(\s*n\s*\+\s*3\s*\)\s*/\s*2"        # n(n+3)/2
            r"|n\s*²\s*/\s*2\s*\+\s*3\s*n\s*/\s*2"     # n²/2 + 3n/2
            r"|n\^2\s*/\s*2\s*\+\s*3\s*n\s*/\s*2"       # n^2/2 + 3n/2
            r"|\\frac\{n\(n\+3\)\}\{2\}"                 # LaTeX
            r"|\\frac\{n\^2\s*\+\s*3n\}\{2\}",          # LaTeX alt
            content,
        ))

        return [
            ValidationItem(
                label="回應長度 > 200（展示推理過程）",
                passed=len(content) > 200,
            ),
            ValidationItem(
                label="中間值正確（至少 3/4）",
                passed=intermediate_ok,
            ),
            ValidationItem(
                label="封閉公式正確 n(n+3)/2",
                passed=formula_ok,
            ),
            ValidationItem(
                label="a₁₀ = 65",
                passed=a10_ok,
            ),
            ValidationItem(
                label="包含推理步驟指標詞",
                passed=any(kw in lower for kw in _STEP_INDICATORS),
            ),
        ]
