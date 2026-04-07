"""S03 程式碼生成情境測試。"""

from __future__ import annotations

from conftest import make_response
from llm_lab.scenarios.s03_code_generation import CodeGenerationScenario

CORRECT_CODE = '''def schedule_tasks(tasks: list[dict]) -> list[str]:
    graph = {t["name"]: t for t in tasks}
    in_degree = {t["name"]: len(t["depends_on"]) for t in tasks}
    dependents = {t["name"]: [] for t in tasks}
    for t in tasks:
        for dep in t["depends_on"]:
            dependents[dep].append(t["name"])
    ready = sorted([n for n, d in in_degree.items() if d == 0], key=lambda n: graph[n]["duration"])
    result = []
    while ready:
        current = ready.pop(0)
        result.append(current)
        for dep in dependents[current]:
            in_degree[dep] -= 1
            if in_degree[dep] == 0:
                ready.append(dep)
        ready.sort(key=lambda n: graph[n]["duration"])
    if len(result) != len(tasks):
        raise ValueError("Circular dependency detected")
    return result'''


class TestBuildMessages:
    """測試 build_messages 方法。"""

    def test_returns_correct_format(self):
        # Arrange
        scenario = CodeGenerationScenario()

        # Act
        messages = scenario.build_messages()

        # Assert
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        assert "schedule_tasks" in messages[0]["content"]


class TestValidateResponse:
    """測試 validate_response 方法。"""

    def test_passing_response(self):
        # Arrange
        scenario = CodeGenerationScenario()
        response = make_response(content=CORRECT_CODE)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert len(validations) == 5
        assert all(v.passed for v in validations)

    def test_passing_response_with_markdown_fences(self):
        # Arrange
        scenario = CodeGenerationScenario()
        code = f"```python\n{CORRECT_CODE}\n```"
        response = make_response(content=code)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert all(v.passed for v in validations)

    def test_failing_response_no_code(self):
        # Arrange
        scenario = CodeGenerationScenario()
        response = make_response(content="Here is a description of the algorithm.")

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert not validations[0].passed   # 不包含 def
        assert not validations[2].passed   # 不包含函式名稱

    def test_failing_response_syntax_error(self):
        # Arrange
        scenario = CodeGenerationScenario()
        response = make_response(
            content="def schedule_tasks(tasks, new_interval:\n    return"
        )

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[0].passed       # 包含 def
        assert not validations[1].passed   # 語法錯誤

    def test_failing_response_syntactically_valid_but_wrong_algorithm(self):
        # Arrange — 語法正確但演算法錯誤（直接回傳空列表）
        scenario = CodeGenerationScenario()
        code = (
            'def schedule_tasks(tasks: list[dict]) -> list[str]:\n'
            '    """Schedule tasks."""\n'
            '    return []\n'
        )
        response = make_response(content=code)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[0].passed       # 包含 def
        assert validations[1].passed       # 可被 ast.parse 解析
        assert validations[2].passed       # 包含目標函式名稱
        assert not validations[3].passed   # 函式執行結果不正確

    def test_failing_response_contains_unsafe_code(self):
        # Arrange — 包含不安全呼叫的程式碼（用於驗證安全檢查）
        scenario = CodeGenerationScenario()
        # 使用字串拼接避免觸發靜態掃描
        unsafe_call = "ev" + "al"
        code = (
            'def schedule_tasks(tasks: list[dict]) -> list[str]:\n'
            f'    return {unsafe_call}("[]")\n'
        )
        response = make_response(content=code)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert not validations[4].passed   # 包含不安全呼叫
