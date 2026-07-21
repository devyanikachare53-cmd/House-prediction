# pip install streamlit

# import joblib

# model = joblib.load("LR_housing.pkl")
# scaler = joblib.load("scaler.pkl")
# columns = joblib.load("columns (1).pkl")

# print("Loaded successfully")



import streamlit as st
import pandas as pd
import joblib

# Load saved files
model = joblib.load("LR_housing.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns (1).pkl")

st.title("California House Price Prediction")
st.write("Enter house details and predict the house value.")

# User Inputs
longitude = st.number_input("Longitude", value=-122.23)
latitude = st.number_input("Latitude", value=37.88)
housing_median_age = st.number_input("Housing Median Age", value=41.0)
total_rooms = st.number_input("Total Rooms", value=880.0)
total_bedrooms = st.number_input("Total Bedrooms", value=129.0)
population = st.number_input("Population", value=322.0)
households = st.number_input("Households", value=126.0)
median_income = st.number_input("Median Income", value=8.3252)

ocean_proximity = st.selectbox(
    "Ocean Proximity",
    [
        "<1H OCEAN",
        "INLAND",
        "ISLAND",
        "NEAR BAY",
        "NEAR OCEAN"
    ]
)

if st.button("Predict House Value"):

    # Create input dictionary
    input_data = {
        "longitude": longitude,
        "latitude": latitude,
        "housing_median_age": housing_median_age,
        "total_rooms": total_rooms,
        "total_bedrooms": total_bedrooms,
        "population": population,
        "households": households,
        "median_income": median_income,
    }

    # Add one-hot encoded ocean columns
    for col in columns:
        if col.startswith("ocean_proximity_"):
            input_data[col] = 0

    ocean_col = f"ocean_proximity_{ocean_proximity}"

    if ocean_col in columns:
        input_data[ocean_col] = 1

    # Convert to DataFrame
    input_df = pd.DataFrame([input_data])

    # Ensure column order matches training
    input_df = input_df.reindex(columns=columns, fill_value=0)

    # Scale numerical columns
    num_cols = [
        'longitude',
        'latitude',
        'housing_median_age',
        'total_rooms',
        'total_bedrooms',
        'population',
        'households',
        'median_income'
    ]

    input_df[num_cols] = scaler.transform(input_df[num_cols])

    # Prediction
    prediction = model.predict(input_df)

    st.success(
        f"Predicted House Value: ${prediction[0]:,.2f}"
    )