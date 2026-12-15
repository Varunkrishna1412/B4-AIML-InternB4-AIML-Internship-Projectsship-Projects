"""Application Configuration."""
from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    PROJECT_NAME: str = "InsureClaim Vision Platform"
    VERSION: str = "1.0.0"
    API_PREFIX: str = "/api"
    DATABASE_URL: str = "sqlite:///./insureclaim.db"
    CORS_ORIGINS: List[str] = ["*"]
    
    # Model defaults
    MODEL_DIR: str = "backend/models"
    DEFAULT_VEHICLE_TYPE: str = "Sedan"
    SALVAGE_THRESHOLD: float = 0.75
    
    class Config:
        env_file = ".env"
        extra = "allow"


settings = Settings()
