"""S05 結構化 JSON 情境：驗證模型能輸出符合格式要求的 JSON 陣列。"""

from __future__ import annotations

import json
import re

from llm_lab.client import ChatResponse
from llm_lab.scenarios.base import BaseScenario, ValidationItem

_JSON_PROMPT = (
    "Extract information about EACH person mentioned as a JSON array. "
    "Each object must have: name (string), role (string), organization (string), "
    "stance (string — their position on the topic being discussed).\n\n"
    "Text: 'At a Senate hearing on AI regulation, five key figures presented testimony. "
    "Dr. Emily Reeves, a leading AI researcher from MIT, argued that open-source models "
    "promote transparency and safety. Kenji Nakamura, Chief Technology Officer at Axiom "
    "Systems, warned that premature regulation could stifle innovation and push development "
    "overseas. Rachel Thompson, Axiom's Head of Compliance, countered her own colleague by "
    "supporting a tiered regulatory framework. Senator Michael Walsh, the committee chair, "
    "pressed all witnesses on enforcement mechanisms. Dr. Adaeze Okafor, a policy analyst "
    "at the Brookings Institution, advocated for international coordination on AI governance.'\n\n"
    "Return ONLY the JSON array, no explanation."
)

_REQUIRED_KEYS = {"name", "role", "organization", "stance"}


class StructuredJsonScenario(BaseScenario):
    """結構化 JSON 情境，驗證模型的 JSON 陣列輸出能力。"""

    scenario_id: str = "S05"
    name: str = "Structured JSON"
    description: str = "驗證模型能輸出符合格式要求的 JSON 陣列"

    def build_messages(self) -> list[dict]:
        """建構 JSON 擷取的 messages。"""
        return [{"role": "user", "content": _JSON_PROMPT}]

    def validate_response(self, response: ChatResponse) -> list[ValidationItem]:
        """驗證回應為合法 JSON 陣列且包含所需欄位與正確擷取值。"""
        content = _strip_markdown_fences(response.content)
        parsed = _try_parse_json_array(content)

        # 檢查陣列長度是否為 5
        length_ok = isinstance(parsed, list) and len(parsed) == 5

        # 檢查每個物件是否都包含所有必要欄位
        has_all_keys = (
            isinstance(parsed, list)
            and all(
                isinstance(obj, dict) and _REQUIRED_KEYS.issubset(obj.keys())
                for obj in parsed
            )
        )

        # 檢查擷取值是否正確
        values_ok = False
        if isinstance(parsed, list):
            names_data = {
                str(obj.get("name", "")).lower(): obj
                for obj in parsed
                if isinstance(obj, dict)
            }
            has_reeves = any(
                "reeves" in name and "mit" in str(obj.get("organization", "")).lower()
                for name, obj in names_data.items()
            )
            has_nakamura = any(
                "nakamura" in name and "axiom" in str(obj.get("organization", "")).lower()
                for name, obj in names_data.items()
            )
            has_okafor = any(
                "okafor" in name and "brookings" in str(obj.get("organization", "")).lower()
                for name, obj in names_data.items()
            )
            values_ok = has_reeves and has_nakamura and has_okafor

        # 檢查語意擷取品質
        quality_ok = False
        if isinstance(parsed, list):
            reeves_role_ok = False
            thompson_role_ok = False
            walsh_role_ok = False
            for obj in parsed:
                if not isinstance(obj, dict):
                    continue
                name_lower = str(obj.get("name", "")).lower()
                role_lower = str(obj.get("role", "")).lower()
                if "reeves" in name_lower:
                    reeves_role_ok = any(
                        r in role_lower
                        for r in ("researcher", "scientist", "professor", "academic")
                    )
                if "thompson" in name_lower:
                    thompson_role_ok = any(
                        r in role_lower
                        for r in ("compliance", "regulator")
                    )
                if "walsh" in name_lower:
                    walsh_role_ok = any(
                        r in role_lower
                        for r in ("senator", "politician")
                    )
            quality_ok = reeves_role_ok and thompson_role_ok and walsh_role_ok

        return [
            ValidationItem(
                label="可被 json.loads 解析",
                passed=parsed is not None,
            ),
            ValidationItem(
                label="陣列長度正確",
                passed=length_ok,
            ),
            ValidationItem(
                label="每個物件含所有必要欄位",
                passed=has_all_keys,
            ),
            ValidationItem(
                label="擷取值正確",
                passed=values_ok,
            ),
            ValidationItem(
                label="語意擷取品質",
                passed=quality_ok,
            ),
        ]


def _strip_markdown_fences(text: str) -> str:
    """去除 markdown 程式碼區塊的圍欄標記。"""
    stripped = text.strip()
    # 移除 ```json ... ``` 包裝
    stripped = re.sub(r"^```(?:json)?\s*\n?", "", stripped)
    stripped = re.sub(r"\n?```\s*$", "", stripped)
    return stripped.strip()


def _try_parse_json_array(text: str) -> list | None:
    """嘗試解析 JSON 陣列字串，失敗時回傳 None。"""
    try:
        result = json.loads(text)
        return result if isinstance(result, list) else None
    except (json.JSONDecodeError, TypeError):
        return None
