import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

# 1. Create Dummy Data (Since we don't have the CSV)
# We are simulating a dataset of cars: Year, Mileage, Horsepower -> Price
data = {
    'year': [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2015, 2018],
    'km_driven': [50000, 40000, 30000, 20000, 15000, 10000, 5000, 2000, 60000, 25000],
    'horsepower': [100, 110, 120, 130, 140, 150, 160, 170, 95, 125],
    'price': [5000, 6000, 7500, 9000, 11000, 13000, 15000, 17000, 4500, 8500]
}

df = pd.DataFrame(data)

# 2. Split Data
X = df[['year', 'km_driven', 'horsepower']]
y = df['price']

# 3. Train Model
print("Training Model...")
model = LinearRegression()
model.fit(X, y)

# 4. Save Model (This creates the 'artifact')
joblib.dump(model, "car_price_model.pkl")
print("Model saved as 'car_price_model.pkl'")