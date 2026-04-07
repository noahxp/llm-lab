"""Ollama API 封裝，提供統一的 chat 介面。"""

from __future__ import annotations

import json

import requests
from pydantic import BaseModel

from llm_lab.config import Settings


class ChatResponse(BaseModel):
    """Ollama chat 回應資料模型。"""

    content: str
    model: str = ""
    total_duration: int | None = None
    eval_count: int | None = None
    tool_calls: list[dict] | None = None

    @classmethod
    def from_ollama(cls, data: dict) -> ChatResponse:
        """從 Ollama 原始 JSON 回應建構 ChatResponse。"""
        message = data.get("message", {})
        return cls(
            content=message.get("content", "").strip(),
            model=data.get("model", ""),
            total_duration=data.get("total_duration"),
            eval_count=data.get("eval_count"),
            tool_calls=message.get("tool_calls"),
        )


class OllamaClient:
    """Ollama API 客戶端。"""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def chat(
        self,
        messages: list[dict],
        *,
        temperature: float | None = None,
        timeout: int | None = None,
    ) -> ChatResponse:
        """送出 chat 請求並回傳解析後的回應。"""
        payload: dict = {
            "model": self._settings.model_name,
            "messages": messages,
            "stream": False,
        }
        if temperature is not None:
            payload["options"] = {"temperature": temperature}

        return self._post(payload, timeout=timeout)

    def chat_with_tools(
        self,
        messages: list[dict],
        *,
        tools: list[dict],
        temperature: float | None = None,
        timeout: int | None = None,
    ) -> ChatResponse:
        """送出含 tools 定義的 chat 請求。"""
        payload: dict = {
            "model": self._settings.model_name,
            "messages": messages,
            "tools": tools,
            "stream": False,
        }
        if temperature is not None:
            payload["options"] = {"temperature": temperature}

        return self._post(payload, timeout=timeout)

    def is_available(self) -> bool:
        """檢查 Ollama 服務是否可用。"""
        try:
            resp = requests.get(self._settings.tags_endpoint, timeout=10)
            resp.raise_for_status()
            return True
        except (requests.RequestException, Exception):
            return False

    def _post(self, payload: dict, *, timeout: int | None = None) -> ChatResponse:
        """發送 POST 請求並解析回應。"""
        effective_timeout = timeout or self._settings.request_timeout
        try:
            resp = requests.post(
                self._settings.chat_endpoint,
                json=payload,
                timeout=effective_timeout,
                verify=True,
            )
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"Ollama request failed: {exc}") from exc

        data = resp.json()
        if "message" not in data or "content" not in data.get("message", {}):
            # 允許 tool_calls 回應中 content 為空
            if "message" in data and data["message"].get("tool_calls"):
                pass
            else:
                raise RuntimeError(
                    f"Unexpected Ollama response: {json.dumps(data, ensure_ascii=False)}"
                )

        return ChatResponse.from_ollama(data)
