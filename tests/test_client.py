"""OllamaClient 測試 — 使用 mock 模擬 HTTP 請求。"""

import pytest
import requests

from llm_lab.client import ChatResponse, OllamaClient
from llm_lab.config import Settings


@pytest.fixture
def settings(monkeypatch):
    """建立測試用 Settings。"""
    monkeypatch.setenv("OLLAMA_BASE_URL", "https://test.example.com")
    monkeypatch.setenv("MODEL_NAME", "gemma4:31b")
    return Settings(_env_file=None)


@pytest.fixture
def client(settings):
    """建立測試用 OllamaClient。"""
    return OllamaClient(settings)


class TestChatResponse:
    """測試 ChatResponse 資料模型。"""

    def test_parse_from_ollama_response(self):
        """驗證可從 Ollama 原始回應解析出 ChatResponse。"""
        # Arrange
        raw = {
            "model": "gemma4:31b",
            "message": {"role": "assistant", "content": "Hello!"},
            "done": True,
            "total_duration": 5000000000,
            "eval_count": 10,
        }

        # Act
        response = ChatResponse.from_ollama(raw)

        # Assert
        assert response.content == "Hello!"
        assert response.model == "gemma4:31b"
        assert response.total_duration == 5000000000
        assert response.eval_count == 10

    def test_parse_with_tool_calls(self):
        """驗證含 tool_calls 的回應可正確解析。"""
        # Arrange
        raw = {
            "model": "gemma4:31b",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "get_weather",
                            "arguments": {"city": "Taipei"},
                        }
                    }
                ],
            },
            "done": True,
        }

        # Act
        response = ChatResponse.from_ollama(raw)

        # Assert
        assert response.tool_calls is not None
        assert len(response.tool_calls) == 1
        assert response.tool_calls[0]["function"]["name"] == "get_weather"


class TestOllamaClient:
    """測試 OllamaClient 方法。"""

    def test_chat_sends_correct_payload(self, client, mocker):
        """驗證 chat() 發送正確的 JSON payload。"""
        # Arrange
        mock_resp = mocker.Mock()
        mock_resp.json.return_value = {
            "model": "gemma4:31b",
            "message": {"role": "assistant", "content": "Paris"},
            "done": True,
            "total_duration": 1000000000,
            "eval_count": 5,
        }
        mock_resp.raise_for_status = mocker.Mock()
        mock_post = mocker.patch("requests.post", return_value=mock_resp)

        messages = [{"role": "user", "content": "What is the capital of France?"}]

        # Act
        response = client.chat(messages)

        # Assert
        mock_post.assert_called_once()
        call_kwargs = mock_post.call_args
        payload = call_kwargs.kwargs["json"]
        assert payload["model"] == "gemma4:31b"
        assert payload["messages"] == messages
        assert payload["stream"] is False
        assert response.content == "Paris"

    def test_chat_with_options(self, client, mocker):
        """驗證可傳入自訂 options（如 temperature）。"""
        # Arrange
        mock_resp = mocker.Mock()
        mock_resp.json.return_value = {
            "model": "gemma4:31b",
            "message": {"role": "assistant", "content": "ok"},
            "done": True,
        }
        mock_resp.raise_for_status = mocker.Mock()
        mock_post = mocker.patch("requests.post", return_value=mock_resp)

        # Act
        client.chat([{"role": "user", "content": "hi"}], temperature=0.3)

        # Assert
        payload = mock_post.call_args.kwargs["json"]
        assert payload["options"]["temperature"] == 0.3

    def test_chat_with_tools(self, client, mocker):
        """驗證 chat_with_tools 發送 tools 陣列。"""
        # Arrange
        mock_resp = mocker.Mock()
        mock_resp.json.return_value = {
            "model": "gemma4:31b",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"function": {"name": "get_weather", "arguments": {"city": "Taipei"}}}
                ],
            },
            "done": True,
        }
        mock_resp.raise_for_status = mocker.Mock()
        mock_post = mocker.patch("requests.post", return_value=mock_resp)

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }
        ]

        # Act
        response = client.chat_with_tools(
            [{"role": "user", "content": "台北天氣？"}], tools=tools
        )

        # Assert
        payload = mock_post.call_args.kwargs["json"]
        assert "tools" in payload
        assert response.tool_calls is not None

    def test_chat_raises_on_http_error(self, client, mocker):
        """驗證 HTTP 錯誤時拋出 RuntimeError。"""
        # Arrange
        mock_resp = mocker.Mock()
        mock_resp.raise_for_status.side_effect = requests.HTTPError("500")
        mocker.patch("requests.post", return_value=mock_resp)

        # Act & Assert
        with pytest.raises(RuntimeError, match="Ollama request failed"):
            client.chat([{"role": "user", "content": "hi"}])

    def test_chat_raises_on_unexpected_response(self, client, mocker):
        """驗證回應格式異常時拋出 RuntimeError。"""
        # Arrange
        mock_resp = mocker.Mock()
        mock_resp.json.return_value = {"error": "model not found"}
        mock_resp.raise_for_status = mocker.Mock()
        mocker.patch("requests.post", return_value=mock_resp)

        # Act & Assert
        with pytest.raises(RuntimeError, match="Unexpected Ollama response"):
            client.chat([{"role": "user", "content": "hi"}])

    def test_is_available_returns_true(self, client, mocker):
        """驗證 Ollama 可用時回傳 True。"""
        # Arrange
        mock_resp = mocker.Mock()
        mock_resp.raise_for_status = mocker.Mock()
        mocker.patch("requests.get", return_value=mock_resp)

        # Act & Assert
        assert client.is_available() is True

    def test_is_available_returns_false_on_error(self, client, mocker):
        """驗證 Ollama 不可用時回傳 False。"""
        # Arrange
        mocker.patch("requests.get", side_effect=requests.ConnectionError())

        # Act & Assert
        assert client.is_available() is False
