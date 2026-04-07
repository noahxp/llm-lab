"""S01 博弈推理情境：驗證模型能分析自訂規則的組合博弈。"""

from __future__ import annotations

import re

from llm_lab.client import ChatResponse
from llm_lab.scenarios.base import BaseScenario, ValidationItem

_PROMPT = (
    "Alice and Bob play a game with a pile of 23 stones. Players alternate turns, "
    "with Alice going first. On each turn, a player must remove exactly 1, 2, or 4 "
    "stones from the pile (removing 3 stones is NOT allowed). The player who takes "
    "the last stone wins.\n\n"
    "If both players play optimally, who wins? How many stones should the first "
    "player take on their opening move? Explain the winning strategy step by step."
)


class BasicChatScenario(BaseScenario):
    """博弈推理情境，驗證模型能分析自訂規則的 Nim 博弈。"""

    scenario_id: str = "S01"
    name: str = "Game Theory Reasoning"
    description: str = "驗證模型能分析自訂規則 Nim 博弈的必勝策略"

    def build_messages(self) -> list[dict]:
        """建構博弈推理問題的 messages。"""
        return [{"role": "user", "content": _PROMPT}]

    def validate_response(self, response: ChatResponse) -> list[ValidationItem]:
        """驗證回應包含正確勝者、首步與策略洞察。"""
        content = response.content
        lower = content.lower()

        # Alice 獲勝
        alice_wins = bool(re.search(r"alice\s+(wins|win|will win|would win)", lower))

        # 首步取 2 顆石頭
        first_move_2 = bool(re.search(
            r"(take|remove|pick)\w*\s+(2|two)\b"
            r"|\b(2|two)\s+stone"
            r"|first\s+move.{0,20}(2|two)"
            r"|opening.{0,20}(2|two)",
            lower,
        ))

        # 策略核心洞察：3 的倍數是關鍵
        has_strategy_insight = bool(re.search(
            r"multiple.{0,10}(of\s+)?3"
            r"|divisible\s+by\s+3"
            r"|mod(ulo)?\s+3"
            r"|every\s+3"
            r"|groups?\s+of\s+3",
            lower,
        ))

        return [
            ValidationItem(label="回應非空", passed=len(content.strip()) > 0),
            ValidationItem(label="正確判斷 Alice 獲勝", passed=alice_wins),
            ValidationItem(label="首步正確取 2 顆", passed=first_move_2),
            ValidationItem(label="包含策略核心洞察（3 的倍數）", passed=has_strategy_insight),
        ]
