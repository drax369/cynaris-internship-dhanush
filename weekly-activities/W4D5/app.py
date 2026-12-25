"""Root ASGI entrypoint supporting `uvicorn app:app --reload` from weekly-activities/W4D5/."""

from src.app import app, create_app

__all__ = ["app", "create_app"]
