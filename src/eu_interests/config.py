"""Application configuration powered by pydantic-settings."""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

TARGET_COUNTRIES: tuple[str, ...] = ("FR", "IE", "BE", "AT", "EE")
EU_AGGREGATE: str = "EU27_2020"
EXTERNAL_BENCHMARKS: tuple[str, ...] = ("USA", "CHN", "RUS")


class AppSettings(BaseSettings):
    """Typed pipeline configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_root: Path = Path(__file__).resolve().parents[2]
    embedding_model: str = "microsoft/harrier-oss-v1-0.6b"
    embedding_backend: Literal["sentence-transformers", "ollama"] = "sentence-transformers"
    embedding_device: Literal["cuda", "cpu", "mps"] = "cuda"
    require_cuda: bool = True

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"
    llm_provider: Literal["openrouter", "ollama"] = "openrouter"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "qwen/qwen3-8b"
    openrouter_api_key: str = ""

    random_seed: int = 42

    @property
    def data_raw_dir(self) -> Path:
        return self.project_root / "data" / "raw"

    @property
    def data_processed_dir(self) -> Path:
        return self.project_root / "data" / "processed"

    @property
    def outputs_dir(self) -> Path:
        return self.project_root / "outputs"

    @property
    def tables_dir(self) -> Path:
        return self.outputs_dir / "tables"

    @property
    def figures_dir(self) -> Path:
        return self.outputs_dir / "figures"


def get_settings() -> AppSettings:
    """Return an initialized AppSettings instance."""
    return AppSettings()
