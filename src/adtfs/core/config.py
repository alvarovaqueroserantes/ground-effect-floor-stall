"""Runtime configuration resolved from environment variables (prefix ``ADTFS_``)."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_data_root() -> Path:
    return Path.home() / "adtfs-data"


class Settings(BaseSettings):
    """Process-wide settings.

    ``ADTFS_DATA_ROOT`` holds raw data, CFD fields, checkpoints and media. It must live outside the git repository.
    """

    model_config = SettingsConfigDict(env_prefix="ADTFS_", extra="ignore")

    data_root: Path = Field(default_factory=_default_data_root)
    gpu_poll_seconds: float = 30.0
    gpu_max_temperature_c: float = 87.0
    benchmark_logical_processor: int = 2

    @property
    def gpu_lock_path(self) -> Path:
        """Exclusive lock file that serializes GPU jobs."""
        return self.data_root / ".gpu.lock"

    @property
    def raw_dir(self) -> Path:
        return self.data_root / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_root / "processed"

    @property
    def checkpoints_dir(self) -> Path:
        return self.data_root / "checkpoints"


def get_settings() -> Settings:
    """Return settings resolved from the current environment."""
    return Settings()
