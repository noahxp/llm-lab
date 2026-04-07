"""Settings 設定模組測試。"""

import os

import pytest

from llm_lab.config import Settings


class TestSettings:
    """測試 Settings 載入行為。"""

    def test_default_values(self, monkeypatch):
        """驗證未設定環境變數時的預設值。"""
        # Arrange — 清除可能存在的環境變數
        for key in ("OLLAMA_BASE_URL", "MODEL_NAME", "DEFAULT_TEMPERATURE", "REQUEST_TIMEOUT"):
            monkeypatch.delenv(key, raising=False)

        # Act
        settings = Settings(_env_file=None)

        # Assert
        assert settings.ollama_base_url == "http://localhost:11434"
        assert settings.model_name == "gemma4:31b"
        assert settings.default_temperature == 0.7
        assert settings.request_timeout == 120

    def test_override_from_env(self, monkeypatch):
        """驗證環境變數可覆蓋預設值。"""
        # Arrange
        monkeypatch.setenv("OLLAMA_BASE_URL", "http://custom:11434")
        monkeypatch.setenv("MODEL_NAME", "gemma4:2b")
        monkeypatch.setenv("DEFAULT_TEMPERATURE", "0.3")
        monkeypatch.setenv("REQUEST_TIMEOUT", "60")

        # Act
        settings = Settings(_env_file=None)

        # Assert
        assert settings.ollama_base_url == "http://custom:11434"
        assert settings.model_name == "gemma4:2b"
        assert settings.default_temperature == 0.3
        assert settings.request_timeout == 60

    def test_chat_endpoint_property(self, monkeypatch):
        """驗證 chat_endpoint 屬性組合正確。"""
        # Arrange
        monkeypatch.setenv("OLLAMA_BASE_URL", "https://example.com")

        # Act
        settings = Settings(_env_file=None)

        # Assert
        assert settings.chat_endpoint == "https://example.com/api/chat"

    def test_tags_endpoint_property(self, monkeypatch):
        """驗證 tags_endpoint 屬性組合正確。"""
        # Arrange
        monkeypatch.setenv("OLLAMA_BASE_URL", "https://example.com")

        # Act
        settings = Settings(_env_file=None)

        # Assert
        assert settings.tags_endpoint == "https://example.com/api/tags"
