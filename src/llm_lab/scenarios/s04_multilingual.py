"""S04 多語言情境：驗證模型能以中文、日文、韓文正確翻譯技術文本。"""

from __future__ import annotations

import re

from llm_lab.client import ChatResponse
from llm_lab.scenarios.base import BaseScenario, ValidationItem

_TRANSLATION_PROMPT = (
    "Translate the following paragraph into three languages. "
    "Use natural, culturally appropriate expressions — not word-by-word translation. "
    "Each translation must preserve all technical terms accurately.\n\n"
    "Paragraph: 'Every seasoned developer knows the ritual: you spend hours hunting a bug, "
    "only to discover it was a missing semicolon—or worse, an off-by-one error lurking in "
    "a loop boundary. The stack trace points you to line 42, but the real culprit hides "
    "three function calls away. You add strategic print statements, fire up the debugger, "
    "and finally isolate the faulty API response that started the whole cascade.'\n\n"
    "1. 繁體中文\n"
    "2. 日本語\n"
    "3. 한국어\n\n"
    "Label each translation with its language name."
)

# Unicode 範圍常數
_CJK_RANGE = re.compile(r"[\u4e00-\u9fff]")
_KANA_RANGE = re.compile(r"[\u3040-\u30ff]")
_HANGUL_RANGE = re.compile(r"[\uac00-\ud7af]")

# 技術術語對照
_TECH_TERMS = [
    ["debug", "除錯", "偵錯", "調試", "デバッグ", "디버깅", "디버그"],
    ["stack trace", "堆疊追蹤", "スタックトレース", "스택 트레이스", "스택 추적"],
    ["api", "API"],
]


class MultilingualScenario(BaseScenario):
    """多語言情境，驗證模型在不同語言下的翻譯品質。"""

    scenario_id: str = "S04"
    name: str = "Multilingual"
    description: str = "驗證模型能以中文、日文、韓文正確翻譯技術文本"

    def build_messages(self) -> list[dict]:
        """建構技術翻譯的 messages。"""
        return [{"role": "user", "content": _TRANSLATION_PROMPT}]

    def validate_response(self, response: ChatResponse) -> list[ValidationItem]:
        """驗證回應包含三種語言的翻譯且保留技術術語。"""
        content = response.content

        # 檢查回應總長度是否足夠（三段翻譯至少 200 字元）
        length_ok = len(content) > 200

        # 檢查技術術語：至少命中 2 組術語
        lower_content = content.lower()
        term_hits = sum(
            1
            for term_group in _TECH_TERMS
            if any(term.lower() in lower_content for term in term_group)
        )

        # 檢查各語言是否正確翻譯核心概念「debugging」
        core_ok = (
            bool(re.search(r"除錯|偵錯|調試", content))        # 繁體中文
            and bool(re.search(r"デバッグ", content))            # 日本語
            and bool(re.search(r"디버깅|디버그", content))       # 한국어
        )

        return [
            ValidationItem(
                label="回應包含 CJK 字元",
                passed=bool(_CJK_RANGE.search(content)),
            ),
            ValidationItem(
                label="回應包含平假名或片假名",
                passed=bool(_KANA_RANGE.search(content)),
            ),
            ValidationItem(
                label="回應包含韓文字元",
                passed=bool(_HANGUL_RANGE.search(content)),
            ),
            ValidationItem(
                label="各語言回應長度足夠",
                passed=length_ok,
            ),
            ValidationItem(
                label="包含技術術語",
                passed=term_hits >= 2,
            ),
            ValidationItem(
                label="各語言正確翻譯核心概念",
                passed=core_ok,
            ),
        ]
