import streamlit as st
import numpy as np
import joblib


model = joblib.load("model/house_model.pkl")
scaler = joblib.load("model/scaler.pkl")
le = joblib.load("model/label_encoder.pkl")


growth_rates = {
    "Chennai": 0.08,
    "Coimbatore": 0.07,
    "Madurai": 0.06,
    "Trichy": 0.06,
    "Salem": 0.05,
    "Erode": 0.05,
    "Tirunelveli": 0.04
}


def format_inr(amount):
    amount = int(amount)
    s = str(amount)

    last3 = s[-3:]
    rest = s[:-3]

    if rest != '':
        rest = rest[::-1]
        groups = [rest[i:i+2] for i in range(0, len(rest), 2)]
        rest = ','.join(groups)[::-1]
        return f"₹ {rest},{last3}"
    else:
        return f"₹ {last3}"


st.set_page_config(page_title="House Price Predictor", layout="centered")

st.title(" House Price Prediction App")
st.write("Enter property details to predict price")


area = st.number_input("Area (sq ft)", min_value=500, max_value=5000, step=50)
bedrooms = st.selectbox("Number of Bedrooms", [1, 2, 3, 4, 5])
location = st.selectbox("Location", [
    "Chennai", "Coimbatore", "Madurai",
    "Trichy", "Salem", "Erode", "Tirunelveli"
])
year = st.slider("Year Built", 1990, 2025)


years = st.slider("Years in Future", 0, 10)


if st.button("Predict Price"):
    try:
        
        location_encoded = le.transform([location])[0]

       
        input_data = np.array([[area, bedrooms, location_encoded, year]])
        input_scaled = scaler.transform(input_data)

       
        prediction = model.predict(input_scaled)[0]

        
        growth_rate = growth_rates.get(location, 0.05)
        future_price = prediction * ((1 + growth_rate) ** years)

        
        st.success(f" Current Price: {format_inr(prediction)}")

        if years > 0:
            st.info(f" Price after {years} years: {format_inr(future_price)}")

    except Exception as e:
        st.error(f"Error: {e}")


