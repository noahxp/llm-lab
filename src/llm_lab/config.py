"""應用程式設定管理，透過 pydantic-settings 載入 .env。"""

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Ollama API 連線與模型設定。"""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    ollama_base_url: str = "http://localhost:11434"
    model_name: str = "gemma4:31b"
    default_temperature: float = 0.7
    request_timeout: int = 120

    @property
    def chat_endpoint(self) -> str:
        """POST /api/chat 完整 URL。"""
        return f"{self.ollama_base_url}/api/chat"

    @property
    def tags_endpoint(self) -> str:
        """GET /api/tags 健康檢查 URL。"""
        return f"{self.ollama_base_url}/api/tags"
