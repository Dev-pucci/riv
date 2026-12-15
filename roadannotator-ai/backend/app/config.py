"""Application settings. Every value can be overridden with an RA_* environment variable."""
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RA_", env_file=".env", extra="ignore")

    data_dir: Path = REPO_ROOT / "data"
    # Optional passphrase for encrypting stored secrets. If unset, a key file is created in data_dir.
    secret_key: str | None = None
    session_ttl_hours: int = 12
    # Set RA_COOKIE_SECURE=true when serving over HTTPS.
    cookie_secure: bool = False
    max_upload_mb: int = 25
    max_concurrent_jobs: int = 2
    login_max_failures: int = 5
    login_lock_minutes: int = 15
    frontend_dist: Path = REPO_ROOT / "frontend" / "dist"
    spec_seed_path: Path = REPO_ROOT / "spec" / "ANNOTATION_SCHEMA.json"
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    app_version: str = "0.1.0"
    enable_api_docs: bool = False
    max_manifest_mb: int = 100
    # Hosts (suffix match) that sensor assets may be fetched from. HTTPS only, redirects not followed.
    asset_hosts: list[str] = ["amazonaws.com", "segments.ai"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
