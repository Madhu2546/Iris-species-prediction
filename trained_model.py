from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

import joblib

# loading the dataset
iris = load_iris()
X = iris.data
y = iris.target

# splitting the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=23
)

# building the pipeline
pipe = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression())])

# training the model
pipe.fit(X_train, y_train)

# evaluating accuracy
y_pred = pipe.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

# saving the trained pipeline
joblib.dump(pipe, "iris_model.pkl")
print("Model saved successfully!")

from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# initialize FastAPI app
app = FastAPI(title="Iris Species Prediction API")

# load the trained model
model = joblib.load("iris_model.pkl")
class_names = ["setosa", "versicolor", "virginica"]


# define input schema
class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@app.get("/")
def home():
    return {"message": "Iris ML Model API is running"}


@app.post("/predict")
def predict_species(data: IrisInput):
    features = np.array(
        [[data.sepal_length, data.sepal_width, data.petal_length, data.petal_width]]
    )
    prediction = model.predict(features)[0]
    return {"predicted_class": int(prediction), "species": class_names[prediction]}
