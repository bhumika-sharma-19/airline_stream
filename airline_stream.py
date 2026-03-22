import streamlit as st
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv("airline_ticket_prices.csv")

X = df.drop("Price_USD", axis=1)
y = df["Price_USD"]

X = pd.get_dummies(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor()
model.fit(X_train, y_train)

with open("airline_price_model.pkl", "wb") as f:
    pickle.dump(model, f)
with open("airline_price_model.pkl", "rb") as f:
    model = pickle.load(f)


st.title("✈️ Airline Ticket Price Predictor")
st.write("Enter flight details to predict ticket price based on historical data.")

Airline = st.selectbox("Airline", ["SpiceJet", "Vistara", "AirAsia", "IndiGo", "GoAir", "Air India"])
Destination = st.selectbox("Destination", ["Delhi", "Mumbai", "Bangalore", "Chennai", "Kolkata"])
Days_Before_Departure = st.selectbox("Days Before Departure", ["Morning", "Afternoon", "Evening", "Night"])
Arrival_time = st.selectbox("Arrival Time", ["Morning", "Afternoon", "Evening", "Night"])
Flight_class = st.selectbox("Class", ["Economy", "Business"])

input_df = pd.DataFrame({
    "Airline": [Airline],
    "Destination": [Destination],
    "Arrival_time": [Arrival_time],
    "class": [Flight_class],
    "Days_Before_Departure": [Days_Before_Departure]
})

input_df = pd.get_dummies(input_df)
input_df = input_df.reindex(columns=X.columns, fill_value=0)

if st.button("Predict Price"):
    price = model.predict(input_df)[0]
    st.success(f"💰 Predicted Ticket Price: ₹{price:.2f}")