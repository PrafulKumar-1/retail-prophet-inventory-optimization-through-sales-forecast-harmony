import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from statsmodels.tsa.seasonal import seasonal_decompose

# Generate synthetic data
np.random.seed(42)
dates = pd.date_range(start='2020-01-01', end='2023-12-31', freq='W')
n = len(dates)
sales = 100 + np.sin(np.arange(n) / (365.25/7) * 2 * np.pi) * 50 + np.random.normal(0, 10, n)
promotions = np.zeros(n)
promotions[np.random.choice(n, size=20, replace=False)] = 50 # Simulate 20 promotional events

data = pd.DataFrame({'Date': dates, 'Sales': sales, 'Promotions': promotions})
data['Date'] = pd.to_datetime(data['Date'])
data.set_index('Date', inplace=True)

# Feature Engineering
data['Month'] = data.index.month
data['Year'] = data.index.year
data['DayOfWeek'] = data.index.dayofweek

# Visualize the data
plt.figure(figsize=(12, 6))
plt.plot(data['Sales'], label='Sales')
plt.plot(data['Promotions'], label='Promotions', alpha=0.5)
plt.title('Sales and Promotions Over Time')
plt.xlabel('Date')
plt.ylabel('Sales/Promotion Value')
plt.legend()
plt.show()

# Time series decomposition
decomposition = seasonal_decompose(data['Sales'], model='additive', period=52)
fig = decomposition.plot()
plt.show()

# Prepare data for machine learning
X = data[['Month', 'Year', 'DayOfWeek', 'Promotions']]
y = data['Sales']

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train a linear regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
mse = mean_squared_error(y_test, y_pred)
print(f'Mean Squared Error: {mse}')

# Visualize predictions vs actual
plt.figure(figsize=(12, 6))
plt.plot(y_test.index, y_test, label='Actual Sales')
plt.plot(y_test.index, y_pred, label='Predicted Sales')
plt.title('Actual vs Predicted Sales')
plt.xlabel('Date')
plt.ylabel('Sales')
plt.legend()
plt.show()

# Future sales forecast (example for next 12 weeks)
future_dates = pd.date_range(start='2024-01-01', periods=12, freq='W')
future_data = pd.DataFrame({'Date': future_dates})
future_data['Date'] = pd.to_datetime(future_data['Date'])
future_data.set_index('Date', inplace=True)
future_data['Month'] = future_data.index.month
future_data['Year'] = future_data.index.year
future_data['DayOfWeek'] = future_data.index.dayofweek
future_data['Promotions'] = 0  # Assume no promotions for simplicity

X_future = future_data[['Month', 'Year', 'DayOfWeek', 'Promotions']]
future_predictions = model.predict(X_future)

print("Future Sales Predictions:")
print(future_predictions)

# Basic inventory optimization (example)
safety_stock = np.std(y_train) # Example: standard deviation of training sales
lead_time_demand = np.mean(y_train) # Example: average demand during lead time

reorder_point = lead_time_demand + safety_stock

print(f"Reorder Point: {reorder_point}")