"""情境基底類別與結果資料模型。"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod

from pydantic import BaseModel

from llm_lab.client import ChatResponse, OllamaClient


class ValidationItem(BaseModel):
    """單一驗證項目結果。"""

    label: str
    passed: bool


class ScenarioResult(BaseModel):
    """情境執行結果。"""

    scenario_id: str
    scenario_name: str
    success: bool
    response: ChatResponse
    validations: list[ValidationItem]
    execution_time_s: float
    prompt_preview: str


class BaseScenario(ABC):
    """所有測試情境的抽象基底類別。"""

    scenario_id: str
    name: str
    description: str

    @abstractmethod
    def build_messages(self) -> list[dict]:
        """建構送給模型的 messages 列表。"""
        ...

    @abstractmethod
    def validate_response(self, response: ChatResponse) -> list[ValidationItem]:
        """驗證回應是否符合預期，回傳各驗證項目結果。"""
        ...

    def run(self, client: OllamaClient) -> ScenarioResult:
        """執行情境：建構 prompt → 呼叫 API → 驗證 → 回傳結果。"""
        messages = self.build_messages()
        prompt_preview = messages[-1].get("content", "")[:200]

        start = time.perf_counter()
        response = client.chat(messages)
        elapsed = time.perf_counter() - start

        validations = self.validate_response(response)
        all_passed = all(v.passed for v in validations)

        return ScenarioResult(
            scenario_id=self.scenario_id,
            scenario_name=self.name,
            success=all_passed,
            response=response,
            validations=validations,
            execution_time_s=round(elapsed, 2),
            prompt_preview=prompt_preview,
        )
