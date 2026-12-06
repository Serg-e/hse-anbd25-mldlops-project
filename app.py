import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, FiniteFloat


class ListingInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    latitude: FiniteFloat
    longitude: FiniteFloat
    accommodates: FiniteFloat
    bathrooms: FiniteFloat | None = None
    bedrooms: FiniteFloat | None = None
    beds: FiniteFloat | None = None
    minimum_nights: FiniteFloat | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


class PricePrediction(BaseModel):
    prediction: FiniteFloat


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.getenv("MODEL_PATH", "model.pkl"))
    with model_path.open("rb") as file:
        app.state.pipeline = pickle.load(file)
    yield


app = FastAPI(title="Airbnb Price API", lifespan=lifespan)


@app.post("/predict", response_model=PricePrediction)
def predict(data: ListingInput, request: Request) -> PricePrediction:
    listing = pd.DataFrame([data.model_dump()])
    prediction = request.app.state.pipeline.predict(listing)[0]
    return PricePrediction(prediction=float(prediction))
