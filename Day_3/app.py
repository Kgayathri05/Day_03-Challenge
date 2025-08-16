import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from linear_regression import train_and_evaluate

st.title("📈 Linear Regression – House Price Predictor")
st.write("Predict house price from size using a simple Linear Regression model.")

# load dataset
df = pd.read_csv("data.csv")

st.write("### Dataset")
st.dataframe(df)

FEATURE = "House Size (sqft)"
TARGET = "Price (₹ Lakhs)"

# train model
model, r2, mse = train_and_evaluate(df, FEATURE, TARGET)

st.write(f"**R² Score:** {r2:.2f}")
st.write(f"**MSE:** {mse:.2f}")

# plot
fig, ax = plt.subplots()
ax.scatter(df[FEATURE], df[TARGET], label="Actual Data")
ax.plot(df[FEATURE], model.predict(df[[FEATURE]]), linewidth=2, label="Best Fit Line")
ax.set_xlabel(FEATURE)
ax.set_ylabel(TARGET)
ax.legend()
st.pyplot(fig)

# interactive prediction
st.write("### Try a prediction")
size = st.slider("Select House Size (sqft)", 500, 3000, 1500, 100)
pred = model.predict([[size]])[0]
st.success(f"Predicted Price for {size} sqft = ₹{pred:.2f} Lakhs")
