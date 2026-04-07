"""S03 程式碼生成情境：驗證模型能產出語法正確的 Python 函式。"""

from __future__ import annotations

import ast

from llm_lab.client import ChatResponse
from llm_lab.scenarios.base import BaseScenario, ValidationItem

_CODE_PROMPT = (
    "Write a Python function `schedule_tasks(tasks: list[dict]) -> list[str]` "
    "that takes a list of task dictionaries. Each task has 'name' (str), "
    "'duration' (int), and 'depends_on' (list[str]). "
    "Return the task names in a valid execution order where:\n"
    "1. A task can only start after all its dependencies have completed\n"
    "2. Among tasks that are equally ready (all dependencies met), "
    "shorter duration tasks come first\n"
    "3. If there are circular dependencies, raise a ValueError with message "
    "'Circular dependency detected'\n\n"
    "Examples:\n"
    "- schedule_tasks([{'name': 'A', 'duration': 3, 'depends_on': []}, "
    "{'name': 'B', 'duration': 1, 'depends_on': ['A']}, "
    "{'name': 'C', 'duration': 2, 'depends_on': []}]) returns ['C', 'A', 'B']\n"
    "- schedule_tasks([{'name': 'X', 'duration': 1, 'depends_on': ['Y']}, "
    "{'name': 'Y', 'duration': 1, 'depends_on': ['X']}]) "
    "raises ValueError('Circular dependency detected')\n\n"
    "Return only the code, no explanation."
)


class CodeGenerationScenario(BaseScenario):
    """程式碼生成情境，驗證模型能產出可解析的 Python 程式碼。"""

    scenario_id: str = "S03"
    name: str = "Code Generation"
    description: str = "驗證模型能產出語法正確的 Python 函式"

    def build_messages(self) -> list[dict]:
        """建構程式碼生成的 messages。"""
        return [{"role": "user", "content": _CODE_PROMPT}]

    def validate_response(self, response: ChatResponse) -> list[ValidationItem]:
        """驗證回應包含函式定義且語法正確。"""
        content = response.content

        # 嘗試去除 markdown 程式碼區塊標記後解析
        code = _strip_markdown_fences(content)
        parseable = _is_parseable(code)

        # 檢查是否包含不安全的 eval/exec 呼叫
        has_unsafe = "eval(" in code or "exec(" in code

        # 驗證函式執行結果是否正確
        execution_ok = self._test_function_correctness(code) if parseable else False

        return [
            ValidationItem(
                label="包含 def 關鍵字",
                passed="def " in content,
            ),
            ValidationItem(
                label="可被 ast.parse 解析",
                passed=parseable,
            ),
            ValidationItem(
                label="包含目標函式名稱",
                passed="def schedule_tasks" in content,
            ),
            ValidationItem(
                label="函式執行結果正確",
                passed=execution_ok,
            ),
            ValidationItem(
                label="不包含 eval/exec",
                passed=not has_unsafe,
            ),
        ]

    @staticmethod
    def _test_function_correctness(code: str) -> bool:
        """在受限環境中執行生成的函式並驗證正確性。"""
        try:
            namespace: dict = {}
            exec(code, {"__builtins__": __builtins__}, namespace)  # noqa: S102
            func = namespace.get("schedule_tasks")
            if func is None:
                return False
            # 測試案例 1：基本依賴排序
            r1 = func([
                {"name": "A", "duration": 3, "depends_on": []},
                {"name": "B", "duration": 1, "depends_on": ["A"]},
                {"name": "C", "duration": 2, "depends_on": []},
            ])
            if r1 != ["C", "A", "B"]:
                return False
            # 測試案例 2：多層依賴
            r2 = func([
                {"name": "A", "duration": 1, "depends_on": []},
                {"name": "B", "duration": 2, "depends_on": ["A"]},
                {"name": "C", "duration": 1, "depends_on": ["A"]},
                {"name": "D", "duration": 1, "depends_on": ["B", "C"]},
            ])
            if r2 != ["A", "C", "B", "D"]:
                return False
            # 測試案例 3：循環依賴應拋出 ValueError
            try:
                func([
                    {"name": "X", "duration": 1, "depends_on": ["Y"]},
                    {"name": "Y", "duration": 1, "depends_on": ["X"]},
                ])
                return False  # 應拋出例外卻未拋出
            except ValueError:
                pass
            return True
        except Exception:
            return False


def _strip_markdown_fences(text: str) -> str:
    """去除 markdown 程式碼區塊的圍欄標記。"""
    lines = text.strip().splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines)


def _is_parseable(code: str) -> bool:
    """檢查程式碼是否能被 ast.parse 成功解析。"""
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False
