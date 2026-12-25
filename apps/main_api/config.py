from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


# Both spellings, since tools disagree on which they resolve.
DEFAULT_CORS_ALLOW_ORIGINS = (
    "http://localhost:3000,http://127.0.0.1:3000,"
    "http://localhost:3111,http://127.0.0.1:3111"
)


def parse_origins(value: str) -> list[str]:
    """Split a comma-separated origin list. Blank denies every origin."""
    return [origin.strip() for origin in value.split(",") if origin.strip()]


class MainSettings(BaseSettings):
    """Application settings.

    Secrets are typed as SecretStr and only exposed via get_secret_value(),
    so repr()/serialization never leaks them. The OpenCode API key is blank by
    default; it is required only when the production OpenCode client is
    constructed (a later task), not for settings construction or unit tests.
    """

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = Field(validation_alias=AliasChoices("FISHORA_DATABASE_URL", "database_url"))
    cv_service_url: str = Field(default="http://localhost:8001", validation_alias=AliasChoices("FISHORA_CV_SERVICE_URL", "cv_service_url"))
    cv_timeout_seconds: float = Field(default=30.0, validation_alias=AliasChoices("FISHORA_CV_TIMEOUT_SECONDS", "cv_timeout_seconds"))
    cv_max_image_bytes: int = Field(default=10 * 1024 * 1024, validation_alias=AliasChoices("FISHORA_CV_MAX_IMAGE_BYTES", "cv_max_image_bytes"))
    image_storage_dir: Path = Field(default=Path("data/images"), validation_alias=AliasChoices("FISHORA_IMAGE_STORAGE_DIR", "image_storage_dir"))
    embedding_model_name: str = Field(default="intfloat/multilingual-e5-base", validation_alias=AliasChoices("FISHORA_EMBEDDING_MODEL_NAME", "embedding_model_name"))
    embedding_dimension: int = Field(default=768, validation_alias=AliasChoices("FISHORA_EMBEDDING_DIMENSION", "embedding_dimension"))
    embedding_device: str = Field(default="cpu", validation_alias=AliasChoices("FISHORA_EMBEDDING_DEVICE", "embedding_device"))
    # "torch" (default, sentence-transformers) or "onnx" (ONNX Runtime INT8, smaller model/runtime, no torch required).
    embedding_backend: str = Field(default="torch", validation_alias=AliasChoices("FISHORA_EMBEDDING_BACKEND", "embedding_backend"))
    # Directory containing model_int8.onnx (or model_quantized.onnx / model.onnx) and tokenizer.json.
    embedding_onnx_dir: Path | None = Field(default=None, validation_alias=AliasChoices("FISHORA_EMBEDDING_ONNX_DIR", "embedding_onnx_dir"))
    # Disable in memory-constrained deployments (0) to keep startup idle RAM minimal.
    embedding_warmup: bool = Field(default=True, validation_alias=AliasChoices("FISHORA_EMBEDDING_WARMUP", "embedding_warmup"))
    # When > 0, release the loaded embedding model after this many idle seconds.
    embedding_idle_unload_seconds: float = Field(default=0.0, validation_alias=AliasChoices("FISHORA_EMBEDDING_IDLE_UNLOAD_SECONDS", "embedding_idle_unload_seconds"))
    # Which gateway serves the card LLM: "openrouter" (default) or "opencode_go".
    # Timeout and reasoning effort below apply to both.
    llm_provider: str = Field(default="openrouter", validation_alias=AliasChoices("FISHORA_LLM_PROVIDER", "llm_provider"))
    openrouter_base_url: str = Field(default="https://openrouter.ai/api/v1", validation_alias=AliasChoices("FISHORA_OPENROUTER_BASE_URL", "openrouter_base_url"))
    openrouter_api_key: SecretStr = Field(default=SecretStr(""), validation_alias=AliasChoices("OPENROUTER_API_KEY", "openrouter_api_key"))
    openrouter_model: str = Field(default="openai/gpt-6-luna", validation_alias=AliasChoices("FISHORA_OPENROUTER_MODEL", "openrouter_model"))
    # Search the web for the fields a card leaves empty (OpenRouter only). The
    # findings are shown to the operator as unverified leads, never to buyers.
    web_research_enabled: bool = Field(default=True, validation_alias=AliasChoices("FISHORA_WEB_RESEARCH", "web_research_enabled"))
    opencode_go_base_url: str = Field(default="https://opencode.ai/zen/go/v1", validation_alias=AliasChoices("FISHORA_OPENCODE_GO_BASE_URL", "opencode_go_base_url"))
    # Blank key allowed; the production OpenCode client constructor enforces it.
    opencode_go_api_key: SecretStr = Field(default=SecretStr(""), validation_alias=AliasChoices("OPENCODE_GO_API_KEY", "opencode_go_api_key"))
    opencode_go_model: str = Field(default="gpt-6-luna", validation_alias=AliasChoices("FISHORA_OPENCODE_GO_MODEL", "opencode_go_model"))
    opencode_go_timeout_seconds: float = Field(default=60.0, validation_alias=AliasChoices("FISHORA_OPENCODE_GO_TIMEOUT_SECONDS", "opencode_go_timeout_seconds"))
    # Responses-API reasoning effort for every card LLM call (none|low|medium|high|xhigh|max);
    # "low" had the best fact coverage per dollar in the 11-species sweep (evals/results/iteration-3).
    opencode_go_reasoning_effort: str | None = Field(default="low", validation_alias=AliasChoices("FISHORA_OPENCODE_GO_REASONING_EFFORT", "opencode_go_reasoning_effort"))
    # A plain string: pydantic-settings would JSON-parse a list[str] field.
    cors_allow_origins: str = Field(
        default=DEFAULT_CORS_ALLOW_ORIGINS,
        validation_alias=AliasChoices("FISHORA_CORS_ALLOW_ORIGINS", "cors_allow_origins"),
    )
    # Blank means a random secret per process (services/session.py): sessions
    # then die on every restart and differ between workers, but nobody can
    # forge one from a value published in the repository.
    session_secret: SecretStr = Field(default=SecretStr(""), validation_alias=AliasChoices("FISHORA_SESSION_SECRET", "session_secret"))
    # Off by default because local development is plain http, where a Secure
    # cookie is never sent back. Turn it on behind https.
    session_cookie_secure: bool = Field(default=False, validation_alias=AliasChoices("FISHORA_SESSION_COOKIE_SECURE", "session_cookie_secure"))

    @property
    def llm_api_key(self) -> str:
        """The API key of the active LLM provider (blank when unset)."""
        key = self.openrouter_api_key if self.llm_provider == "openrouter" else self.opencode_go_api_key
        return key.get_secret_value().strip()

    @property
    def cors_origins(self) -> list[str]:
        return parse_origins(self.cors_allow_origins)
