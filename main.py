"""Entry point — re-exports the FastAPI app for uvicorn and tests."""
import logging
from api.app import app

logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpx2").setLevel(logging.WARNING)

__all__ = ["app"]
