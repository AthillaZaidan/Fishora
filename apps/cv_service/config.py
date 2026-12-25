from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class CVSettings(BaseSettings):
    """Runtime values for the CV inference service.

    Env vars use the FISHORA_CV_* family (consistent with FISHORA_CV_EXPORT_DIR).
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    export_dir: Path = Field(validation_alias=AliasChoices("FISHORA_CV_EXPORT_DIR", "export_dir"))
    model_version: str = Field(validation_alias=AliasChoices("FISHORA_CV_MODEL_VERSION", "model_version"))
    device: str | None = Field(default=None, validation_alias=AliasChoices("FISHORA_CV_DEVICE", "device"))
    max_image_bytes: int = Field(default=10 * 1024 * 1024, validation_alias=AliasChoices("FISHORA_CV_MAX_IMAGE_BYTES", "max_image_bytes"))
    # Set to 0 to skip loading the model on startup (saves RAM until first /predict).
    warmup: bool = Field(default=True, validation_alias=AliasChoices("FISHORA_CV_WARMUP", "warmup"))
    # When > 0, run inference in an isolated child worker process that exits after
    # this many idle seconds so the OS reclaims 100% of torch/timm/model RSS.
    idle_worker_seconds: float = Field(default=0.0, validation_alias=AliasChoices("FISHORA_CV_IDLE_WORKER_SECONDS", "idle_worker_seconds"))
    # Maximum seconds to wait for worker startup + single prediction.
    worker_timeout_seconds: float = Field(default=25.0, validation_alias=AliasChoices("FISHORA_CV_WORKER_TIMEOUT_SECONDS", "worker_timeout_seconds"))