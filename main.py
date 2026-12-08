"""Entry point — re-exports the FastAPI app for uvicorn and tests."""
import logging

logging.basicConfig(level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpx2").setLevel(logging.WARNING)

from api.app import app  # noqa: E402

__all__ = ["app"]

__all__ = ["app"]
