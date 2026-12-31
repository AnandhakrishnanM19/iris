from contextlib import asynccontextmanager
import os
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/model.joblib")
CLASS_NAMES = ["setosa", "versicolor", "virginica"]

model = None


def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(title="iris_app", lifespan=lifespan)


class Iris(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@app.get("/healthcheck")
def healthcheck():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict")
def predict(features: Iris):
    if model is None:
        raise HTTPException(status_code=503, detail="No model")
    data = [[
        features.sepal_length,
        features.sepal_width,
        features.petal_length,
        features.petal_width,
    ]]
    pred_idx = int(model.predict(data)[0])
    return {
        "class_id": pred_idx,
        "species": CLASS_NAMES[pred_idx],
    }
