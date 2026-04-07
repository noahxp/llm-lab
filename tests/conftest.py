"""共用測試 fixtures。"""

import pytest

from llm_lab.client import ChatResponse, OllamaClient
from llm_lab.config import Settings


@pytest.fixture
def mock_settings(monkeypatch):
    """建立測試用 Settings（不讀取 .env 檔案）。"""
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://test.example.com")
    monkeypatch.setenv("MODEL_NAME", "gemma4:31b")
    return Settings(_env_file=None)


@pytest.fixture
def mock_client(mock_settings, mocker):
    """建立 mock OllamaClient，chat() 回傳可自訂的 ChatResponse。"""
    client = OllamaClient(mock_settings)
    mocker.patch.object(client, "chat")
    mocker.patch.object(client, "chat_with_tools")
    return client


def make_response(content: str = "", tool_calls: list | None = None) -> ChatResponse:
    """工廠函式：快速建立 ChatResponse。"""
    return ChatResponse(
        content=content,
        model="gemma4:31b",
        total_duration=1000000000,
        eval_count=10,
        tool_calls=tool_calls,
    )
