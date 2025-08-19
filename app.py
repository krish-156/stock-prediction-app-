# ================================
# STREAMLIT APP — STOCK PREDICTION
# ================================
import streamlit as st
import yfinance as yf
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from math import sqrt

st.title("📈 Simple Stock Price Predictor")

# -------------------------------
# Step 1 — User inputs
# -------------------------------
ticker = st.text_input("Enter Stock Ticker (e.g., AAPL)", "AAPL")
start_date = st.date_input("Start Date", pd.to_datetime("2018-01-01"))
end_date = st.date_input("End Date", pd.to_datetime("2023-01-01"))

if st.button("Run Prediction"):

    # -------------------------------
    # Step 2 — Download data
    # -------------------------------
    data = yf.download(ticker, start=start_date, end=end_date)
    data = data[['Close']]
    
    # -------------------------------
    # Step 3 — Create lag features
    # -------------------------------
    for i in range(1,6):
        data[f'lag_{i}'] = data['Close'].shift(i)
    data = data.dropna()

    # -------------------------------
    # Step 4 — Prepare features & target
    # -------------------------------
    X = data[[f'lag_{i}' for i in range(1,6)]]
    y = data['Close']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    # -------------------------------
    # Step 5 — Train model
    # -------------------------------
    model = LinearRegression()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    # -------------------------------
    # Step 6 — Evaluate model
    # -------------------------------
    rmse = sqrt(mean_squared_error(y_test, pred))
    st.write(f"**RMSE:** {rmse:.2f}")

    # -------------------------------
    # Step 7 — Display plot (robust fix)
    # -------------------------------
    st.line_chart(pd.DataFrame({
        'Actual': y_test.values.ravel(),       # ensure 1D
        'Predicted': pred.ravel()              # ensure 1D
    }))
