"""Same model as 02, the request body is now checked by Pydantic.

Trần Quang Minh – Meloncheo
"""

import json
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, APIRouter
from pydantic import BaseModel, ConfigDict, Field

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model.pkl"
META_PATH = BASE_DIR / "model_meta.json"

ml_state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists() or not META_PATH.exists():
        raise RuntimeError(
            f"Model or metadata file not found. Run `python train_model.py` first."
        )
    with open(MODEL_PATH, "rb") as f:
        ml_state["model"] = pickle.load(f)
    ml_state["meta"] = json.loads(META_PATH.read_text(encoding="utf-8"))
    print("[startup] model loaded once and ready.")
    yield
    # shutdown
    ml_state.clear()
    print("[shutdown] model released.")


app = FastAPI(
    title="Serve a Pretrained Model - Iris Logistic Regression",
    version="1.0.0",
    lifespan=lifespan,
)

router = APIRouter(tags=["Prediction"])


class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., gt=0, le=20, description="Sepal Length (cm)")
    sepal_width: float = Field(..., gt=0, le=20, description="Sepal Width (cm)")
    petal_length: float = Field(..., gt=0, le=20, description="Petal Length (cm)")
    petal_width: float = Field(..., gt=0, le=20, description="Petal Width (cm)")

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "sepal_length": 5.1,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2,
                }
            ]
        }
    )

    def to_vector(self) -> list[float]:
        return [
            self.sepal_length,
            self.sepal_width,
            self.petal_length,
            self.petal_width,
        ]


@router.post("/predict", summary="Predict the Iris species (with input validation)")
def predict(payload: IrisFeatures) -> dict:
    model = ml_state["model"]
    x = np.asarray(payload.to_vector(), dtype=float).reshape(1, -1)

    prediction = int(model.predict(x)[0])
    probabilities = model.predict_proba(x)[0]
    target_names = ml_state["meta"]["target_names"]

    return {
        "prediction": prediction,
        "label": target_names[prediction],
        "probabilities": {
            name: round(float(p), 4)
            for name, p in zip(target_names, probabilities)
        },
    }


@app.get("/info", summary="Model information")
def info():
    return {
        "model": "LogisticRegression",
        "dataset": "iris",
        "feature_names": ml_state["meta"]["feature_names"],
        "target_names": ml_state["meta"]["target_names"],
    }


app.include_router(router)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8001, reload=True)
