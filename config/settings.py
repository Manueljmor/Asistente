import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values


BASE_DIR = Path("/opt/asistente")
ENV_FILE = BASE_DIR / ".env"


@dataclass(frozen=True)
class Settings:
    nvidia_api_key: str

    base_dir: Path = BASE_DIR
    database_path: Path = BASE_DIR / "data" / "memory.db"
    logs_dir: Path = BASE_DIR / "logs"
    backups_dir: Path = BASE_DIR / "backups"

    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"

    models: tuple[str, ...] = (
        "nvidia/nemotron-3-ultra-550b-a55b",
        "nvidia/nemotron-3.5-super-vl-120b-a12b",
        "qwen/qwen4-35b-a3b",
        "nvidia/nemotron-3.5-lightning-30b-a3b",
    )

    max_tokens: int = 2048
    temperature: float = 0.7


def load_settings() -> Settings:
    env_values = dotenv_values(ENV_FILE)

    api_key = (env_values.get("NVIDIA_API_KEY") or "").strip()

    if not api_key:
        raise RuntimeError(
            "Falta NVIDIA_API_KEY en /opt/asistente/.env"
        )

    return Settings(nvidia_api_key=api_key)
