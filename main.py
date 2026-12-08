"""Entry point — re-exports the FastAPI app for uvicorn and tests."""
import logging

logging.basicConfig(level=logging.INFO)

from api.app import app  # noqa: E402

__all__ = ["app"]
