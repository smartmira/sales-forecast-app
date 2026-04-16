import streamlit as st
import pandas as pd
import numpy as np
import joblib
from utils import create_features
import plotly.express as px

st.set_page_config(page_title="Sales Forecast", layout="wide")

@st.cache_resource
def load_model():
    return joblib.load("model.pkl")

model = load_model()

FEATURE_COLS = [
    'sub-category', 'state',
    'lag_1', 'lag_2', 'rolling_3',
    'time_index', 'month_sin', 'month_cos',
    'momentum_1', 'subcategory_avg'
]

# Load data
df = pd.read_csv("train.csv")

df.columns = df.columns.str.lower().str.strip()
df.columns = df.columns.str.replace(" ", "_")

df['order_date'] = pd.to_datetime(df['order_date'], dayfirst=True)

st.title("📊 Sales Forecasting Dashboard")

# Sidebar
st.sidebar.header("Controls")

state = st.sidebar.selectbox("Select State", df['state'].unique())
category = st.sidebar.selectbox("Select Category", df['sub-category'].unique())

# Filter data
filtered_df = df[
    (df['state'] == state) &
    (df['sub-category'] == category)
].copy()

filtered_df = filtered_df.sort_values('order_date')

if filtered_df.empty:
    st.warning("No data available for this selection")
    st.stop()

# 📈 Historical chart (monthly aggregation FIX)
monthly_hist = (
    filtered_df
    .groupby(pd.Grouper(key='order_date', freq='ME'))['sales']
    .sum()
    .reset_index()
)

fig = px.line(
    monthly_hist,
    x='order_date',
    y='sales',
    title="📈 Historical Monthly Sales"
)

st.plotly_chart(fig, use_container_width=True)

# 🔮 FUTURE FORECAST (CORRECT RECURSIVE)

# FUTURE FORECAST

future_dates = pd.date_range(
    start=filtered_df['order_date'].max() + pd.offsets.MonthEnd(1),
    end="2027-12-31",
    freq='ME'
)

full_df = filtered_df.copy()
predictions = []

for date in future_dates:

    new_row = pd.DataFrame({
        'order_date': [date],
        'state': [state],
        'sub-category': [category],
        'sales': [np.nan]
    })

    full_df = pd.concat([full_df, new_row], ignore_index=True)

    # Recompute features
    full_df = create_features(full_df)

    # Forward fill
    full_df = full_df.ffill()

    last_row = full_df.iloc[-1:]

    # Ensure correct columns
    X_pred = last_row.reindex(columns=FEATURE_COLS)

    # Skip if still NaN
    if X_pred.isnull().any().any():
        continue

    # 🔮 Base prediction
    pred = model.predict(X_pred)[0]

    # --- SEASONALITY ---
    month = last_row['order_date'].dt.month.values[0]
    seasonality = 5 * np.sin(2 * np.pi * month / 12)

    # --- TREND ---
    trend = 0.002 * last_row['time_index'].values[0]

    # --- MOMENTUM ---
    momentum = last_row['momentum_1'].values[0]

    # Combine adjustments
    pred = pred + seasonality + trend + 0.3 * momentum

    # --- SMOOTHING ---
    if len(predictions) > 0:
        pred = 0.8 * pred + 0.2 * predictions[-1]

    # Prevent negatives
    pred = max(pred, 0)

    # Store prediction
    full_df.loc[full_df.index[-1], 'sales'] = pred

    predictions.append(pred)
# Extract future
future_only = full_df[
    full_df['order_date'] > filtered_df['order_date'].max()
]

# 📊 Forecast chart
fig2 = px.line(
    full_df,
    x='order_date',
    y='sales',
    title="📊 Historical + Forecast"
)

st.plotly_chart(fig2, use_container_width=True)

# 📥 Download
st.subheader("📥 Download Forecast")

csv = future_only.to_csv(index=False).encode('utf-8')

st.download_button(
    label="Download Forecast CSV",
    data=csv,
    file_name="sales_forecast_2027.csv",
    mime="text/csv"
)

# 🎨 Style
st.markdown("""
<style>
body {
    background-color: #0E1117;
    color: white;
}
</style>
""", unsafe_allow_html=True)