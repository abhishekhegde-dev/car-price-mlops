from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import uvicorn

# Initialize App
app = FastAPI(title="Car Price Prediction API")

# Load Model
try:
    model = joblib.load("car_price_model.pkl")
except:
    model = None

# Define Input Schema (Data Validation)
class CarFeatures(BaseModel):
    year: int
    km_driven: int
    horsepower: int

@app.get("/")
def home():
    return {"message": "Car Price Prediction API is Running. Use /predict to get prices."}

@app.post("/predict")
def predict_price(features: CarFeatures):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not found. Please train model first.")
    
    # Convert input to DataFrame (matches training format)
    input_data = pd.DataFrame([[features.year, features.km_driven, features.horsepower]], 
                              columns=['year', 'km_driven', 'horsepower'])
    
    # Predict
    prediction = model.predict(input_data)
    
    return {
        "predicted_price": round(prediction[0], 2), 
        "currency": "USD"
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)