"""S02 約束排程情境：驗證模型能系統枚舉所有合法排程。"""

from __future__ import annotations

import re

from llm_lab.client import ChatResponse
from llm_lab.scenarios.base import BaseScenario, ValidationItem

_PROMPT = (
    "A teacher must schedule 4 exams (Math, English, Science, History) over 2 days "
    "(Monday and Tuesday), with 2 exams per day (morning and afternoon slots). "
    "The constraints are:\n\n"
    "1. Math must be on Monday.\n"
    "2. English cannot be in a morning slot.\n"
    "3. Science must be scheduled before History (earlier day takes priority; "
    "if same day, morning is before afternoon).\n"
    "4. English and Science cannot be on the same day.\n\n"
    "Find ALL valid schedules. For each one, list the assignment as "
    "Day-Slot: Subject. How many valid schedules are there in total?"
)

# 三組正確排程（任一順序皆可）
_VALID_SCHEDULES = [
    # Schedule 1: Mon-AM: Math, Mon-PM: English, Tue-AM: Science, Tue-PM: History
    {"math": "mon.*am", "english": "mon.*pm", "science": "tue.*am", "history": "tue.*pm"},
    # Schedule 2: Mon-AM: Math, Mon-PM: Science, Tue-AM: History, Tue-PM: English
    {"math": "mon.*am", "science": "mon.*pm", "history": "tue.*am", "english": "tue.*pm"},
    # Schedule 3: Mon-AM: Science, Mon-PM: Math, Tue-AM: History, Tue-PM: English
    {"science": "mon.*am", "math": "mon.*pm", "history": "tue.*am", "english": "tue.*pm"},
]


class ThinkingModeScenario(BaseScenario):
    """約束排程情境，驗證模型的系統枚舉與約束推理能力。"""

    scenario_id: str = "S02"
    name: str = "Constraint Scheduling"
    description: str = "驗證模型能系統枚舉符合四項約束的所有合法排程"

    def build_messages(self) -> list[dict]:
        return [{"role": "user", "content": _PROMPT}]

    def validate_response(self, response: ChatResponse) -> list[ValidationItem]:
        content = response.content
        lower = content.lower()

        has_steps = bool(re.search(
            r"step|constraint|case|therefore|because|since|let's", lower,
        ))

        # 核心驗證：總數為 3
        has_three = bool(re.search(
            r"\b3\b\s*(valid|possible|total|schedule)"
            r"|three\s*(valid|possible|total|schedule)"
            r"|(total|are|found|exist)\w*\s*(3|three)\b"
            r"|schedule.{0,30}\b(3|three)\b",
            lower,
        ))

        # 進階驗證：至少列出 2 組正確排程
        schedules_found = 0
        for sched in _VALID_SCHEDULES:
            match_count = 0
            for subject, pattern in sched.items():
                if re.search(rf"{subject}.{{0,20}}{pattern}", lower):
                    match_count += 1
                elif re.search(rf"{pattern.split('.*')[0]}.{{0,20}}{subject}", lower):
                    match_count += 1
            if match_count >= 3:
                schedules_found += 1

        return [
            ValidationItem(label="回應非空", passed=len(content.strip()) > 0),
            ValidationItem(label="包含推理步驟", passed=has_steps),
            ValidationItem(label="回應長度超過 300 字元", passed=len(content) > 300),
            ValidationItem(label="正確判斷共 3 種排程", passed=has_three),
            ValidationItem(
                label="至少列出 2 組正確排程",
                passed=schedules_found >= 2,
            ),
        ]
