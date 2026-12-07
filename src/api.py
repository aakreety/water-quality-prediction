"""uvicorn src.api:app --reload"""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .agent import build_agent
from .data import FEATURE_SHORT_NAMES
from .model import load

MODEL_PATH = Path("models/water_quality_row_models.joblib")


class AskRequest(BaseModel):
    question: str = Field(min_length=3)
    location: int | None = None
    features: list[float] | None = Field(default=None, description=f"11 values: {', '.join(FEATURE_SHORT_NAMES)}")


def create_app(models=None, scalers=None, assistant=None):
    if models is None and MODEL_PATH.exists():
        models, scalers = load(MODEL_PATH)
    agent = build_agent(assistant, models, scalers)
    app = FastAPI(title="Water Quality Assistant")

    @app.get("/health")
    def health():
        return {"status": "ok", "models_loaded": models is not None}

    @app.post("/ask")
    def ask(req: AskRequest):
        if req.features is not None:
            if len(req.features) != len(FEATURE_SHORT_NAMES):
                raise HTTPException(422, f"expected {len(FEATURE_SHORT_NAMES)} feature values")
            if models is None:
                raise HTTPException(503, "no trained models found, run python -m src.train first")
            if req.location is None or not 0 <= req.location < len(models):
                raise HTTPException(422, f"location must be between 0 and {len(models) - 1}")
        return agent.invoke(req.model_dump(exclude_none=True))

    return app


app = create_app()
