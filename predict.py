import joblib
import numpy as np


model = joblib.load("model/house_model.pkl")
scaler = joblib.load("model/scaler.pkl")
le = joblib.load("model/label_encoder.pkl")


area = float(input("Enter Area: "))
bedrooms = int(input("Enter Bedrooms: "))
location = input("Enter Location (Urban/Suburban/Rural): ")
year = int(input("Enter Year Built: "))


location_encoded = le.transform([location])[0]


data = np.array([[area, bedrooms, location_encoded, year]])


data_scaled = scaler.transform(data)


prediction = model.predict(data_scaled)

print(f"\nPredicted House Price: {prediction[0]:.2f}")