"""S07 長文本摘要情境：驗證模型能處理長文本並產生結構化摘要。"""

from __future__ import annotations

import re
from pathlib import Path

from llm_lab.client import ChatResponse
from llm_lab.scenarios.base import BaseScenario, ValidationItem

# 合成段落，用於在找不到外部檔案時自動生成長文本
_SYNTHETIC_PARAGRAPH = (
    "Artificial intelligence has a long and storied history dating back to the mid-20th century. "
    "In 1956, the Dartmouth Conference marked the birth of AI as an academic discipline. "
    "Early pioneers like Alan Turing, John McCarthy, and Marvin Minsky laid the groundwork "
    "for decades of research. Over the years, AI has gone through cycles of enthusiasm and "
    "disappointment known as AI winters. However, breakthroughs in machine learning, "
    "particularly deep learning, have reignited interest in the field since the 2010s. "
    "Today, AI powers applications ranging from natural language processing to autonomous "
    "vehicles, and its impact on society continues to grow at an unprecedented pace. "
    "Researchers around the world are working on making AI systems more capable, safe, "
    "and aligned with human values.\n\n"
)

_DATA_FILE = Path(__file__).resolve().parent.parent.parent.parent / "data" / "long_text_sample.txt"


class LongContextScenario(BaseScenario):
    """長文本摘要情境，驗證模型能摘要大量文字並產出結構化要點。"""

    scenario_id: str = "S07"
    name: str = "Long Context Summarization"
    description: str = "驗證模型能處理長文本並以 5 個要點摘要"

    def build_messages(self) -> list[dict]:
        """建構包含長文本的 messages，要求模型產生 5 點摘要。"""
        long_text = self._load_long_text()
        prompt = (
            long_text
            + "\n\nPlease summarize the above text in exactly 5 bullet points."
            "\n\nAfter the summary, answer this specific question: According to the text, "
            "what specific government report DIRECTLY triggered the first AI winter, "
            "what country commissioned it, and what was its primary criticism? "
            "Do not confuse this with other funding amendments or programmes mentioned in the text."
        )
        return [{"role": "user", "content": prompt}]

    # 摘要應涵蓋的關鍵主題（不區分大小寫）
    _TOPIC_KEYWORDS: list[list[str]] = [
        ["ai", "artificial intelligence"],
        ["transformer"],
        ["deep learning"],
        ["neural network"],
        ["ethics", "ethical"],
        ["open-source", "open source"],
    ]

    def validate_response(self, response: ChatResponse) -> list[ValidationItem]:
        """驗證摘要包含正確數量的要點、長度遠短於原文，且涵蓋關鍵主題。"""
        content = response.content
        lower = content.lower()
        # 接受多種 bullet 格式：- / * / 數字編號
        bullet_count = sum(
            1
            for line in content.splitlines()
            if re.match(r"\s*(-|\*|\d+[.)]) ", line)
        )
        input_length = len(self._load_long_text())

        # 計算摘要涵蓋的關鍵主題數量
        topic_hits = sum(
            1
            for synonyms in self._TOPIC_KEYWORDS
            if any(kw in lower for kw in synonyms)
        )

        # 驗證回應是否正確回答 Needle-in-a-Haystack 問題
        has_lighthill = bool(re.search(r"lighthill", lower))
        has_year = bool(re.search(r"1974", content))
        has_country = bool(
            re.search(r"uk|united kingdom|british", lower)
        )
        needle_passed = has_lighthill and has_year and has_country

        return [
            ValidationItem(
                label="恰好包含 5 個要點",
                passed=bullet_count == 5,
            ),
            ValidationItem(
                label="摘要長度小於原文的 1/3",
                passed=len(content) < input_length / 3,
            ),
            ValidationItem(
                label="摘要涵蓋原文關鍵主題",
                passed=topic_hits >= 3,
            ),
            ValidationItem(
                label="正確回答 Needle 問題",
                passed=needle_passed,
            ),
        ]

    def _load_long_text(self) -> str:
        """載入長文本；若檔案不存在則生成合成文本。"""
        if _DATA_FILE.exists():
            return _DATA_FILE.read_text(encoding="utf-8")
        # 重複段落約 50 次以達到 ~8000 字
        return _SYNTHETIC_PARAGRAPH * 50
