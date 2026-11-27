import pickle
import pandas as pd

from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel


# загрузка модели
@asynccontextmanager
async def lifespan(app: FastAPI):
    with open('artifacts/model.pkl', 'rb') as file:
        app.state.model = pickle.load(file)
    yield


app = FastAPI(lifespan=lifespan)


# входные данные
class AirbnbInput(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float | None
    bedrooms: float | None
    beds: float | None
    minimum_nights: float | None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


# проверка работы api
@app.get('/health')
def health():
    return {'status': 'ok'}


# получение предсказания
@app.post('/predict')
def predict(data: AirbnbInput):
    df = pd.DataFrame([data.model_dump()])
    prediction = app.state.model.predict(df)[0]

    return {'predicted_price': float(prediction)}