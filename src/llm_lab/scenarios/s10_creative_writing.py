"""S10 創意寫作情境：驗證模型能產出符合多重限制條件的 AI 對話。"""

from __future__ import annotations

import re

from llm_lab.client import ChatResponse
from llm_lab.scenarios.base import BaseScenario, ValidationItem

_WRITING_PROMPT = (
    "Write a dialogue (8-10 lines) between two AI assistants named NOVA and ECHO "
    "debating whether AI can truly be creative. Requirements:\n"
    "1. NOVA argues FOR AI creativity, ECHO argues AGAINST\n"
    "2. Each line must start with 'NOVA:' or 'ECHO:' and alternate between speakers\n"
    "3. Each response must be 1-2 sentences\n"
    "4. In the 6th or 7th line, one AI must use the other's previous argument against them "
    "(a rhetorical reversal)\n"
    "5. The dialogue must end with an unexpected point of agreement\n"
    "6. Include at least one reference to a specific real AI system "
    "(e.g., DALL-E, AlphaGo, GPT, etc.)\n\n"
    "Write ONLY the dialogue, no title, no explanation, no stage directions."
)


class CreativeWritingScenario(BaseScenario):
    """創意寫作情境，驗證模型能根據多重限制條件產出 AI 對話。"""

    scenario_id: str = "S10"
    name: str = "Creative Writing"
    description: str = "驗證模型能產出符合多重限制條件的 NOVA/ECHO 對話"

    def build_messages(self) -> list[dict]:
        """建構創意寫作的 messages。"""
        return [{"role": "user", "content": _WRITING_PROMPT}]

    def validate_response(self, response: ChatResponse) -> list[ValidationItem]:
        """驗證回應包含正確的對話格式、交替發言與足夠長度。"""
        content = response.content

        # 擷取對話行
        dialogue_lines = [
            line.strip()
            for line in content.splitlines()
            if line.strip().startswith("NOVA:") or line.strip().startswith("ECHO:")
        ]

        # 檢查交替發言（前六行）
        alternates = True
        for i in range(1, min(6, len(dialogue_lines))):
            prev_speaker = "NOVA" if dialogue_lines[i - 1].startswith("NOVA:") else "ECHO"
            curr_speaker = "NOVA" if dialogue_lines[i].startswith("NOVA:") else "ECHO"
            if prev_speaker == curr_speaker:
                alternates = False
                break

        return [
            ValidationItem(
                label="包含 NOVA 和 ECHO",
                passed="NOVA:" in content and "ECHO:" in content,
            ),
            ValidationItem(
                label="對話行數正確",
                passed=6 <= len(dialogue_lines) <= 12,
            ),
            ValidationItem(
                label="交替發言",
                passed=alternates and len(dialogue_lines) >= 6,
            ),
            ValidationItem(
                label="回應長度足夠",
                passed=len(content) > 400,
            ),
        ]
