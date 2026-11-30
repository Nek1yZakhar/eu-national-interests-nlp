"""Application configuration powered by pydantic-settings."""

from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

TARGET_COUNTRIES: tuple[str, ...] = ("FR", "IE", "BE", "AT", "EE")
EU_AGGREGATE: str = "EU27_2020"
EXTERNAL_BENCHMARKS: tuple[str, ...] = ("USA", "CHN", "RUS")
EU27_COUNTRIES: tuple[str, ...] = (
    "AT",
    "BE",
    "BG",
    "CY",
    "CZ",
    "DE",
    "DK",
    "EE",
    "ES",
    "FI",
    "FR",
    "GR",
    "HR",
    "HU",
    "IE",
    "IT",
    "LT",
    "LU",
    "LV",
    "MT",
    "NL",
    "PL",
    "PT",
    "RO",
    "SE",
    "SI",
    "SK",
)
EUROSTAT_GEO_MAP: dict[str, str] = {
    "EL": "GR",
    "US": "USA",
    "CN_X_HK": "CHN",
}
WORLDBANK_TO_GEO: dict[str, str] = {
    "FRA": "FR",
    "IRL": "IE",
    "BEL": "BE",
    "AUT": "AT",
    "EST": "EE",
    "EUU": "EU27_2020",
    "USA": "USA",
    "CHN": "CHN",
    "RUS": "RUS",
}


class AppSettings(BaseSettings):
    """Typed pipeline configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=(_PROJECT_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_root: Path = _PROJECT_ROOT
    embedding_model: str = "microsoft/harrier-oss-v1-0.6b"
    embedding_backend: Literal["sentence-transformers", "ollama"] = "sentence-transformers"
    embedding_device: Literal["cuda", "cpu", "mps"] = "cuda"
    require_cuda: bool = True

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen3:8b"
    llm_provider: Literal["openrouter", "ollama"] = "openrouter"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "nvidia/nemotron-3.5-super-vl:free"
    openrouter_fallback_models: tuple[str, ...] = (
        "particle-ai/particle-1:free",
        "baidu/ernie-5.5-flash-preview:free",
    )
    openrouter_api_key: str = ""

    random_seed: int = 42

    @field_validator("embedding_backend", mode="before")
    @classmethod
    def _normalize_embedding_backend(cls, value: object) -> object:
        if isinstance(value, str) and value == "sentence_transformers":
            return "sentence-transformers"
        return value

    @property
    def data_raw_dir(self) -> Path:
        return self.project_root / "data" / "raw"

    @property
    def europescope_raw_dir(self) -> Path:
        return self.data_raw_dir / "europescope"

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
