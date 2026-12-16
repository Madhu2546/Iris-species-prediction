from fastapi import FastAPI
from pydantic import BaseModel, Field
import numpy as np
import joblib

app = FastAPI(
    title="Iris flower prediction"
)

# Load .pkl model - same as trained_model.py saves
model = joblib.load("iris_model.pkl")
target_names = ["setosa", "versicolor", "virginica"]

class IrisInput(BaseModel):
    sepal_length: float = Field(gt=0)
    sepal_width: float = Field(gt=0)
    petal_length: float = Field(gt=0)
    petal_width: float = Field(gt=0)

@app.get("/")
def home():
    return {"message": "Welcome to iris prediction API"}

@app.post("/predict")
def predict_species(data: IrisInput):
    features = np.array([[
        data.sepal_length,
        data.sepal_width,
        data.petal_length,
        data.petal_width
    ]])
    prediction = model.predict(features)[0]
    return {
        "predicted_class": int(prediction),
        "species": target_names[prediction]
    }