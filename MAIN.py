from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

# تحميل نموذج LightGBM
model = joblib.load("lightgbm_model.pkl")

@app.get("/")
def read_root():
    return {"message": "API is working!"}

@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])
    prediction = model.predict(df)
    return {"prediction": prediction.tolist()}
