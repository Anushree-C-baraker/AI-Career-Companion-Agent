import os
from pathlib import Path
from typing import List
from dotenv import load_dotenv
from pydantic_settings import BaseSettings

_BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(_BACKEND_DIR / ".env")
load_dotenv(".env")

_DEV_DEFAULT_SECRET_KEY = "InfosysAIInternship_2026_SecureKey_8392"


class Settings(BaseSettings):
    ENVIRONMENT: str = "development"
    DATABASE_URL: str = "sqlite:///./test.db"
    GROQ_API_KEY: str = ""
    SECRET_KEY: str = _DEV_DEFAULT_SECRET_KEY
    FRONTEND_URL: str = "http://127.0.0.1:5173"
    CORS_ORIGINS: str = ""
    UPLOAD_DIR: str = ""
    MAX_UPLOAD_MB: int = 10

    def get_upload_dir(self, subdir: str = "") -> str:
        """Resolve a persistent, directory-safe absolute upload path."""
        base = Path(self.UPLOAD_DIR) if self.UPLOAD_DIR.strip() else (_BACKEND_DIR / "uploads")
        target = base / subdir if subdir else base
        os.makedirs(target, exist_ok=True)
        return str(target)

    def get_cors_origins(self) -> List[str]:
        """Build explicit CORS origin allowlist from environment configuration."""
        origins = [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8001",
            "http://127.0.0.1:8001",
        ]
        if self.FRONTEND_URL and self.FRONTEND_URL.strip():
            origins.append(self.FRONTEND_URL.strip().rstrip("/"))
        if self.CORS_ORIGINS and self.CORS_ORIGINS.strip():
            for item in self.CORS_ORIGINS.split(","):
                cleaned = item.strip().rstrip("/")
                if cleaned and cleaned != "*":
                    origins.append(cleaned)
        # Preserve order without duplicates
        return list(dict.fromkeys(origins))

    class Config:
        env_file = (".env", "backend/.env", "../.env")
        extra = "ignore"


settings = Settings()

if settings.ENVIRONMENT.lower() == "production" and (
    not settings.SECRET_KEY or settings.SECRET_KEY == _DEV_DEFAULT_SECRET_KEY or len(settings.SECRET_KEY) < 24
):
    raise RuntimeError(
        "Production startup blocked: set a strong, unique SECRET_KEY (>= 24 chars) via environment variables."
    )
