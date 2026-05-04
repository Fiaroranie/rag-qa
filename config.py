import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    API_KEY: str = os.environ.get("ANTHROPIC_API_KEY", "")
    MODEL: str = os.environ.get("ANTHROPIC_MODEL", "claude-opus-4-7")
    CHUNK_SIZE: int = int(os.environ.get("CHUNK_SIZE", "500"))
    CHUNK_OVERLAP: int = int(os.environ.get("CHUNK_OVERLAP", "50"))
    TOP_K: int = int(os.environ.get("TOP_K", "5"))
    DB_DIR: str = os.environ.get("DB_DIR", "vector_db")

    @classmethod
    def validate(cls) -> None:
        if not cls.API_KEY:
            raise EnvironmentError(
                "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and fill in your key."
            )
