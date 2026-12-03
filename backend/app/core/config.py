"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import URL

ROOT_DIR = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    """Typed application settings backed by environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=(ROOT_DIR / ".env", Path(".env")),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "FreshGuard AI"
    app_env: str = "development"
    debug: bool = True
    api_v1_prefix: str = "/api/v1"

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "freshguard"
    postgres_user: str = "freshguard_user"
    postgres_password: str = "change_me_local_password"
    database_url: str | None = None

    # Phase 2 Computer Vision Inspection settings
    cv_model_dir: str = "ml/artifacts/mobilenet_v3_large_v2"
    cv_confidence_threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    cv_max_image_size_mb: int = Field(default=10, ge=1, le=50)
    cv_min_image_dimension: int = Field(default=64, ge=16, le=512)
    cv_max_aspect_ratio: float = Field(default=4.0, ge=1.0, le=20.0)

    # Phase 3 CORS settings (comma-separated explicit origins; never wildcard in production)
    cors_allowed_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @computed_field
    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins cleanly without allowing empty entries."""
        return [origin.strip() for origin in self.cors_allowed_origins.split(",") if origin.strip()]

    @computed_field
    @property
    def resolved_cv_model_dir(self) -> Path:
        """Resolve relative CV_MODEL_DIR paths against the repository root."""
        candidate = Path(self.cv_model_dir)
        return candidate if candidate.is_absolute() else ROOT_DIR / candidate

    @computed_field
    @property
    def sqlalchemy_database_uri(self) -> str:
        """Return explicit DATABASE_URL or build a PostgreSQL psycopg URI safely."""
        if self.database_url:
            if self.database_url.startswith("postgres://"):
                return self.database_url.replace("postgres://", "postgresql+psycopg://", 1)
            if self.database_url.startswith("postgresql://"):
                return self.database_url.replace("postgresql://", "postgresql+psycopg://", 1)
            return self.database_url
        return URL.create(
            drivername="postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password,
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        ).render_as_string(hide_password=False)


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
