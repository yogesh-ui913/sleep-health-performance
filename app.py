# Sleep Health and Daily Performance Predictor
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# Load dataset
@st.cache_data
def load_data():
	df = pd.read_csv('sleep_health_dataset.csv')
	return df

df = load_data()

st.title('Sleep Health & Daily Performance Predictor')
st.write('Predict your sleep quality and daily performance based on your lifestyle inputs!')

# Feature selection (example: select relevant columns)
features = [
	'age', 'bmi', 'sleep_duration_hrs', 'rem_percentage', 'deep_sleep_percentage',
	'sleep_latency_mins', 'wake_episodes_per_night', 'caffeine_mg_before_bed',
	'alcohol_units_before_bed', 'screen_time_before_bed_mins', 'exercise_day',
	'steps_that_day', 'nap_duration_mins', 'stress_score', 'work_hours_that_day',
	'heart_rate_resting_bpm', 'room_temperature_celsius'
]
target = 'sleep_quality_score'

# Prepare data
X = df[features]
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# User input
st.sidebar.header('Input Your Data')
def user_input_features():
	user_data = {}
	for col in features:
		min_val = float(df[col].min())
		max_val = float(df[col].max())
		mean_val = float(df[col].mean())
		if df[col].dtype == 'int64' or df[col].dtype == 'float64':
			user_data[col] = st.sidebar.slider(col.replace('_', ' ').capitalize(), min_val, max_val, mean_val)
		else:
			user_data[col] = st.sidebar.text_input(col.replace('_', ' ').capitalize(), str(mean_val))
	return pd.DataFrame([user_data])

input_df = user_input_features()

# Prediction
prediction = model.predict(input_df)[0]
st.subheader('Predicted Sleep Quality Score')
st.metric(label="Sleep Quality Score (1-10)", value=f"{prediction:.2f}")

# Model performance
test_pred = model.predict(X_test)
mse = mean_squared_error(y_test, test_pred)
st.write(f"Model Test MSE: {mse:.2f}")

