"""S05 結構化 JSON 情境測試。"""

from __future__ import annotations

import json

from conftest import make_response
from llm_lab.scenarios.s05_structured_json import StructuredJsonScenario


class TestBuildMessages:
    """測試 build_messages 方法。"""

    def test_returns_correct_format(self):
        # Arrange
        scenario = StructuredJsonScenario()

        # Act
        messages = scenario.build_messages()

        # Assert
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        assert "JSON" in messages[0]["content"]
        assert "Reeves" in messages[0]["content"]


class TestValidateResponse:
    """測試 validate_response 方法。"""

    def test_passing_response(self):
        # Arrange
        scenario = StructuredJsonScenario()
        data = [
            {
                "name": "Dr. Emily Reeves",
                "role": "AI Researcher",
                "organization": "MIT",
                "stance": "Supports open-source models for transparency and safety",
            },
            {
                "name": "Kenji Nakamura",
                "role": "Chief Technology Officer",
                "organization": "Axiom Systems",
                "stance": "Warns against premature regulation stifling innovation",
            },
            {
                "name": "Rachel Thompson",
                "role": "Head of Compliance",
                "organization": "Axiom Systems",
                "stance": "Supports a tiered regulatory framework",
            },
            {
                "name": "Senator Michael Walsh",
                "role": "Senator, Committee Chair",
                "organization": "U.S. Senate",
                "stance": "Pressed witnesses on enforcement mechanisms",
            },
            {
                "name": "Dr. Adaeze Okafor",
                "role": "Policy Analyst",
                "organization": "Brookings Institution",
                "stance": "Advocates for international coordination on AI governance",
            },
        ]
        response = make_response(content=json.dumps(data))

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert len(validations) == 5
        assert all(v.passed for v in validations)

    def test_passing_response_with_markdown_fences(self):
        # Arrange
        scenario = StructuredJsonScenario()
        data = [
            {
                "name": "Dr. Emily Reeves",
                "role": "Researcher",
                "organization": "MIT",
                "stance": "Pro open-source",
            },
            {
                "name": "Kenji Nakamura",
                "role": "CTO",
                "organization": "Axiom Systems",
                "stance": "Against premature regulation",
            },
            {
                "name": "Rachel Thompson",
                "role": "Head of Compliance",
                "organization": "Axiom Systems",
                "stance": "Supports tiered regulation",
            },
            {
                "name": "Senator Michael Walsh",
                "role": "Senator",
                "organization": "U.S. Senate",
                "stance": "Focused on enforcement",
            },
            {
                "name": "Dr. Adaeze Okafor",
                "role": "Academic Policy Analyst",
                "organization": "Brookings Institution",
                "stance": "International coordination",
            },
        ]
        content = f"```json\n{json.dumps(data, indent=2)}\n```"
        response = make_response(content=content)

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert len(validations) == 5
        assert all(v.passed for v in validations)

    def test_failing_response_invalid_json(self):
        # Arrange
        scenario = StructuredJsonScenario()
        response = make_response(content="This is not JSON at all.")

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert not validations[0].passed   # 無法解析
        assert not validations[1].passed   # 長度不正確
        assert not validations[2].passed   # 缺少欄位

    def test_failing_response_wrong_length(self):
        # Arrange — 只有 3 個人而非 5 個
        scenario = StructuredJsonScenario()
        data = [
            {
                "name": "Dr. Emily Reeves",
                "role": "Researcher",
                "organization": "MIT",
                "stance": "Pro open-source",
            },
            {
                "name": "Kenji Nakamura",
                "role": "CTO",
                "organization": "Axiom Systems",
                "stance": "Against regulation",
            },
            {
                "name": "Dr. Adaeze Okafor",
                "role": "Analyst",
                "organization": "Brookings Institution",
                "stance": "International coordination",
            },
        ]
        response = make_response(content=json.dumps(data))

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[0].passed       # 可解析
        assert not validations[1].passed   # 長度不正確

    def test_failing_response_missing_keys(self):
        # Arrange — 缺少 stance 欄位
        scenario = StructuredJsonScenario()
        data = [
            {"name": "Dr. Emily Reeves", "role": "Researcher", "organization": "MIT"},
            {"name": "Kenji Nakamura", "role": "CTO", "organization": "Axiom Systems"},
            {"name": "Rachel Thompson", "role": "Compliance", "organization": "Axiom Systems"},
            {"name": "Senator Michael Walsh", "role": "Senator", "organization": "U.S. Senate"},
            {"name": "Dr. Adaeze Okafor", "role": "Analyst", "organization": "Brookings Institution"},
        ]
        response = make_response(content=json.dumps(data))

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[0].passed       # 可解析
        assert validations[1].passed       # 長度正確
        assert not validations[2].passed   # 缺少欄位

    def test_failing_response_wrong_values(self):
        # Arrange — 格式正確但擷取值錯誤
        scenario = StructuredJsonScenario()
        data = [
            {"name": "Alice", "role": "Manager", "organization": "Meta", "stance": "Neutral"},
            {"name": "Bob", "role": "Engineer", "organization": "Apple", "stance": "Pro"},
            {"name": "Charlie", "role": "Intern", "organization": "Netflix", "stance": "Against"},
            {"name": "Diana", "role": "Designer", "organization": "Spotify", "stance": "Neutral"},
            {"name": "Eve", "role": "Analyst", "organization": "Tesla", "stance": "Pro"},
        ]
        response = make_response(content=json.dumps(data))

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[0].passed       # 可解析
        assert validations[1].passed       # 長度正確
        assert validations[2].passed       # 欄位齊全
        assert not validations[3].passed   # 擷取值不正確

    def test_failing_response_poor_quality(self):
        # Arrange — 值正確但語意品質差：Reeves 角色僅為 "Dr."、Thompson 角色為 "employee"
        scenario = StructuredJsonScenario()
        data = [
            {
                "name": "Emily Reeves",
                "role": "Dr.",
                "organization": "MIT",
                "stance": "Pro open-source",
            },
            {
                "name": "Kenji Nakamura",
                "role": "CTO",
                "organization": "Axiom Systems",
                "stance": "Against regulation",
            },
            {
                "name": "Rachel Thompson",
                "role": "employee",
                "organization": "Axiom Systems",
                "stance": "Supports tiered regulation",
            },
            {
                "name": "Michael Walsh",
                "role": "chair",
                "organization": "U.S. Senate",
                "stance": "Enforcement focus",
            },
            {
                "name": "Adaeze Okafor",
                "role": "analyst",
                "organization": "Brookings Institution",
                "stance": "International coordination",
            },
        ]
        response = make_response(content=json.dumps(data))

        # Act
        validations = scenario.validate_response(response)

        # Assert
        assert validations[0].passed       # 可解析
        assert validations[1].passed       # 長度正確
        assert validations[2].passed       # 欄位齊全
        assert validations[3].passed       # 擷取值正確（Reeves/MIT + Nakamura/Axiom + Okafor/Brookings）
        assert not validations[4].passed   # 語意品質差（Reeves role 僅 Dr.、Thompson role 僅 employee）
