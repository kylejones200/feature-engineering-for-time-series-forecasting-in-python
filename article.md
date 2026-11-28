> Published on Medium on December 19, 2024: [Feature Engineering for Time Series Forecasting in Python](https://medium.com/@kyle-t-jones/feature-engineering-for-time-series-forecasting-in-python-7c469f69e260). Text and code below are the post as published; the runnable implementation is in `src/ts_feature_engineering/`.

# Feature Engineering for Time Series Forecasting in Python

*Using feature engineering for time series forecasting. Python tutorial shows how to extract features that boost forecast accuracy.*

Feature engineering is the process of creating additional input features from raw time series data to improve the performance of predictive models.

![Photo by Massimiliano Latella on Unsplash](https://cdn-images-1.medium.com/max/800/0*9zBFr3KluiByEz1v)

*Photo by [Massimiliano Latella](https://unsplash.com/@lamax?utm_source=medium&utm_medium=referral) on [Unsplash](https://unsplash.com?utm_source=medium&utm_medium=referral)*

Unlike static datasets, time series data has unique temporal properties — patterns like trends, seasonality, and lag relationships — that can be extracted and transformed into valuable features. This article applies feature engineering techniques to examples of time series including scaling, differencing, derivatives, and memory embedding.

## Why Feature Engineering Matters for Time Series

Time series forecasting is not just about feeding raw data into a model. Transforming the data to highlight important patterns or trends can:

1. Improve Model Accuracy by adding relevant features.

2. Reveal Hidden Patterns like rates of change or lagged effects.

3. Help Models Learn Temporal Dependencies, especially when using non-sequential models like regression.

Good feature engineering ensures models are equipped to learn both short-term and long-term relationships in the data.

![](https://cdn-images-1.medium.com/max/800/1*k1OvBgJuU8XdKfB-fUhKpw.gif)

## Scaling Values

Time series values often vary in magnitude, and unscaled data can hinder the performance of models, especially those that rely on gradient descent (e.g., neural networks). Scaling methods include:

Min-Max Scaling: Rescales values to a specific range, e.g., [0, 1].

Standardization (Z-score): Rescales values to have a mean of 0 and standard deviation of 1.

Python Example for Scaling:

```python
from sklearn.preprocessing import MinMaxScaler, StandardScaler
import numpy as np
# Example Time Series
y = np.array([10, 20, 30, 40, 50]).reshape(-1, 1)
# Min-Max Scaling
scaler = MinMaxScaler()
y_minmax = scaler.fit_transform(y)
# Standardization
scaler_std = StandardScaler()
y_std = scaler_std.fit_transform(y)
print("Min-Max Scaled:", y_minmax.flatten())
print("Standardized:", y_std.flatten())


###
# To avoid leakage, apply the fit_transform to training data only
# use transform on the test values so they are in the same scale
###

scaler.fit_transform(train['values'])  # Train values only
scaler.transform(test['values'])      
```

When to Use:

Use Min-Max Scaling for data where the range matters.

Use Standardization when the scale is unknown or when working with models sensitive to variance.

## Looking at Changes in Values

Instead of analyzing absolute values, focusing on changes can remove trends and reveal stationarity. Differencing calculates the difference between consecutive values:

![](https://cdn-images-1.medium.com/max/800/1*HhCIknD6k-UDbcu564T96Q.png)

Python Example for Differencing:

```python
import pandas as pd
# Example Time Series
y = pd.Series([10, 12, 15, 19, 24])
# First Difference
y_diff = y.diff().dropna()
print("First Difference:", y_diff.values)
```

First-order differencing removes trends to make the data stationary and highlighting short-term changes in the series. This transformation can be reveal patterns that might be obscured in the original series. However, differencing inherently reduces the length of the dataset, as the first observation cannot be differenced. Additionally, while it’s effective for revealing short-term fluctuations, excessive differencing may lead to a loss of valuable long-term information contained in the original series. Therefore, analysts must carefully balance the advantages of improved stationarity and short-term insight against the potential loss of data points and long-term trends when applying this technique.

## Derivatives: Rate of Change and Acceleration

Derivatives measure the rate of change in a time series, which can highlight momentum or acceleration patterns.

First Derivative: Measures the rate of change.

Second Derivative: Measures the rate of change of the rate of change (acceleration).

Python Example for Derivatives:

```python
import numpy as np
# Example Time Series
y = np.array([10, 12, 15, 19, 24])
# First Derivative (Rate of Change)
dy = np.gradient(y)
print("First Derivative (Rate of Change):", dy)
# Second Derivative (Acceleration)
d2y = np.gradient(dy)
print("Second Derivative (Acceleration):", d2y)
```

First derivatives help capture trends and momentum.

Second derivatives detect points of inflection or changes in acceleration.

## Embedding Prior Values: Building “Memory”

Embedding previous observations as features allows models to “remember” past values. This is especially important for models that do not inherently capture temporal dependencies (e.g., regression).

Embedding Lagged Values: Create additional features for previous time steps:

![](https://cdn-images-1.medium.com/max/800/1*bffMhJlh7RVwxQxvwu3zDg.png)

Python Example for Lagged Features:

```python
import pandas as pd
import numpy as np
# Simulated Time Series Data
np.random.seed(42)
data = pd.Series(np.cumsum(np.random.randn(200))) # Random walk time series
# Create Features: Lagged Values and Rate of Change
df = pd.DataFrame({
'value': data,
'lag_1': data.shift(1),
'lag_2': data.shift(2),
'rate_of_change': data.diff()
}).dropna()
```

Lagged values embed past information into the current observation so we can use regression and ML-based models. But adding too many lagged features will cause overfitting.

## Other Common Feature Engineering Techniques

Rolling Statistics: Calculate rolling means, variances, or medians over a window to smooth the series.

```python
df['rolling_mean'] = df['values'].shift(1).rolling(7, min_periods=1).mean()
```

Extracting Seasonality: Decompose a series into trend, seasonal, and residual components.

```python
from statsmodels.tsa.seasonal import seasonal_decompose
result = seasonal_decompose(y, period=12)
result.seasonal.head()
```

Fourier Transforms: Use Fourier transformations to identify dominant frequencies in seasonal data.

Time-Based Features: Extract calendar-related features like month, day of the week, or hour to capture seasonality.

```bash
# Adding Time Features
df.index = pd.date_range(start="2023–01", periods=len(df), freq="ME")
df_features = pd.DataFrame({"month": df.index.month, "year": df.index.year})
print(df_features.head())
```

Lagged Differences — Combining lags with differencing can capture both memory and change.

The best features depend on the nature of the data and the modeling task.

## Real World Example: ERCOT Electric Load data

Let’s apply this to a real dataset of data from the electric grid in Texas.

```bash
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load the ERCOT data
df = pd.read_csv("ercot_load_data.csv")
df['date'] = pd.to_datetime(df['date'])  # Ensure 'date' is in datetime format
df['values'] = pd.to_numeric(df['values'], errors='coerce')  # Convert 'values' to numeric
df = df.sort_values('date')  # Sort by date

# Drop rows with missing or NaN values
df = df.dropna()

# Resample the data to hourly frequency (mean aggregation)
df = df.set_index('date').resample('h').mean().reset_index()  # Resample to hourly frequency

# Define hold-out period (e.g., last 24 hours)
hold_out_hours = 24  # Hold-out size (24 hours = 1 day)
train = df.iloc[:-hold_out_hours]
hold_out = df.iloc[-hold_out_hours:]
```

Using this data, we can apply the transforms we use in this article.

```python

"""
Feature Engineering for Time Series 

All transformations respect temporal order and use only available information.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import seasonal_decompose

# Configuration
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False
np.random.seed(42)

# Generate synthetic time series
dates = pd.date_range('2023-01-01', '2025-10-31', freq='D')
n = len(dates)
trend = np.linspace(100, 150, n)
seasonal = 10 * np.sin(2 * np.pi * np.arange(n) / 365.25)
noise = np.random.normal(0, 5, n)

df = pd.DataFrame({'values': trend + seasonal + noise}, index=dates)

# Temporal train/test split
split_idx = int(len(df) * 0.9)
train = df.iloc[:split_idx].copy()
test = df.iloc[split_idx:].copy()

print(f"Train: {len(train)} samples | Test: {len(test)} samples")

# Scaling: fit on train, transform both
scaler = StandardScaler()
train['scaled'] = scaler.fit_transform(train[['values']])
test['scaled'] = scaler.transform(test[['values']])

# Differencing
train['diff'] = train['values'].diff()
test['diff'] = test['values'].diff()

# Gradients
train['gradient'] = np.gradient(train['values'])
test['gradient'] = np.gradient(test['values'])

# Rolling statistics (time-safe with shift)
train['rolling_mean'] = train['values'].shift(1).rolling(3, min_periods=1).mean()
test['rolling_mean'] = test['values'].shift(1).rolling(3, min_periods=1).mean()

# Lag features
for lag in [1, 2, 7]:
    train[f'lag_{lag}'] = train['values'].shift(lag)
    test[f'lag_{lag}'] = test['values'].shift(lag)

# Calendar features
train['month'] = train.index.month
train['dayofweek'] = train.index.dayofweek
test['month'] = test.index.month
test['dayofweek'] = test.index.dayofweek

# Seasonal decomposition (train only)
seasonal_model = seasonal_decompose(train['values'], period=365, model='additive')
train['seasonal'] = seasonal_model.seasonal
train['trend'] = seasonal_model.trend

# Feature matrix
features = ['scaled', 'diff', 'gradient', 'rolling_mean', 
            'lag_1', 'lag_2', 'lag_7', 'month', 'dayofweek']

X_train = train[features].dropna()
y_train = train.loc[X_train.index, 'values']

X_test = test[features].dropna()
y_test = test.loc[X_test.index, 'values']

print(f"Features: {len(features)} | Train: {len(X_train)} | Test: {len(X_test)}")

# Visualization
fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

# Original values
axes[0].plot(train.index, train['values'], label='Train', linewidth=1.2, color='#2c3e50')
axes[0].plot(test.index, test['values'], label='Test', linewidth=1.2, color='#e74c3c')
axes[0].axvline(train.index[-1], color='gray', linestyle='--', alpha=0.5, linewidth=1)
axes[0].set_ylabel('Original Values')
axes[0].set_title('Time Series Feature Engineering', fontweight='bold')
axes[0].legend(frameon=False, loc='upper left')

# Scaled values
axes[1].plot(train.index, train['scaled'], label='Train (Scaled)', linewidth=1.2, color='#2c3e50')
axes[1].plot(test.index, test['scaled'], label='Test (Scaled)', linewidth=1.2, color='#e74c3c')
axes[1].axvline(train.index[-1], color='gray', linestyle='--', alpha=0.5, linewidth=1)
axes[1].set_ylabel('Standardized Values')
axes[1].legend(frameon=False, loc='upper left')

# Rolling mean
axes[2].plot(train.index, train['values'], alpha=0.3, linewidth=1, color='#2c3e50')
axes[2].plot(train.index, train['rolling_mean'], label='Train (3-day MA)', linewidth=1.2, color='#3498db')
axes[2].plot(test.index, test['values'], alpha=0.3, linewidth=1, color='#e74c3c')
axes[2].plot(test.index, test['rolling_mean'], label='Test (3-day MA)', linewidth=1.2, color='#e67e22')
axes[2].axvline(train.index[-1], color='gray', linestyle='--', alpha=0.5, linewidth=1)
axes[2].set_ylabel('Values')
axes[2].set_xlabel('Date')
axes[2].legend(frameon=False, loc='upper left', ncol=2)

plt.tight_layout()
plt.savefig('feature_engineering_synthetic_data.png', dpi=150, bbox_inches='tight')
print("Saved: feature_engineering_synthetic_data.png")
```

![](https://cdn-images-1.medium.com/max/800/1*YR2b8C38bZdAbC9sgELDbg.png)

Now we can create a simple forecast using Exponential Smoothing.

```python
"""
Exponential Smoothing forecast example
Assumes train and hold_out DataFrames already exist
"""

import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.metrics import mean_absolute_percentage_error



# Fit model
model = ExponentialSmoothing(
    train['values'],
    trend='additive',
    seasonal='additive',
    seasonal_periods=24
)
fitted_model = model.fit()

# Forecast
forecast = fitted_model.forecast(steps=len(hold_out))
hold_out['forecast'] = forecast.values

# Evaluate
mape = mean_absolute_percentage_error(hold_out['values'], hold_out['forecast'])
print(f"MAPE: {mape * 100:.2f}%")

# Visualize
fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(train['date'], train['values'], label='Train', color='#2c3e50', linewidth=1.2)
ax.plot(hold_out['date'], hold_out['values'], label='Test (Actual)', color='#27ae60', linewidth=1.2)
ax.plot(hold_out['date'], hold_out['forecast'], label='Forecast', color='#e74c3c', 
        linestyle='--', linewidth=1.2)

ax.set_title(f'Exponential Smoothing Forecast (MAPE: {mape * 100:.2f}%)', fontweight='bold')
ax.set_xlabel('Date')
ax.set_ylabel('Values')
ax.legend(frameon=False)

plt.tight_layout()
plt.savefig('forecast_holdout_synthetic_data.png', dpi=150, bbox_inches='tight')
print("Saved: forecast_holdout_synthetic_data.png")
```

![](https://cdn-images-1.medium.com/max/800/1*SU0Djyft1JWXUp9OVbSQow.png)

## Next Steps

Feature engineering transforms raw time series data into meaningful representations, enabling models to learn richer temporal patterns. Techniques like scaling, differencing, derivatives, and memory embedding improve predictive accuracy.

Pandas makes these transformations straightforward for time series datasets.

## Beehive Example (continued)

You create some additional features to help you with your analysis.

- Lagged features: Yesterday’s weight affects today.
- Rate of Change: First derivative of weight to detect honey production speed.

```python
df['weight_lag1'] = df['weight'].shift(1)
df['weight_derivative'] = df['weight'].diff()
df.head()
```

## Related Posts

This article is part of a series of posts on time series forecasting. Here is the list of articles in the order they were designed to be read.

1. [Time Series for Business Analytics with Python](https://medium.com/@kylejones_47003/time-series-for-business-analytics-with-python-a92b30eecf62?source=your_stories_page-------------------------------------)
2. [Time Series Visualization for Business Analysis with Python](https://medium.com/@kylejones_47003/time-series-visualization-for-business-analysis-with-python-5df695543d4a?source=your_stories_page-------------------------------------)
3. [Patterns in Time Series for Forecasting](https://medium.com/@kylejones_47003/patterns-in-time-series-for-forecasting-8a0d3ad3b7f5?source=your_stories_page-------------------------------------)
4. [Imputing Missing Values in Time Series Data for Business Analytics with Python](https://medium.com/@kylejones_47003/imputing-missing-values-in-time-series-data-for-business-analytics-with-python-b30a1ef6aaa6?source=your_stories_page-------------------------------------)
5. [Measuring Error in Time Series Forecasting with Python](https://medium.com/@kylejones_47003/measuring-error-in-time-series-forecasting-with-python-18d743a535fd?source=your_stories_page-------------------------------------)
6. [Univariate and Multivariate Time Series Analysis with Python](https://medium.com/@kylejones_47003/univariate-and-multivariate-time-series-analysis-with-python-b22c6ec8f133?source=your_stories_page-------------------------------------)
7. [Feature Engineering for Time Series Forecasting in Python](https://medium.com/@kylejones_47003/feature-engineering-for-time-series-forecasting-in-python-7c469f69e260?source=your_stories_page-------------------------------------)
8. [Anomaly Detection in Time Series Data with Python](https://medium.com/@kylejones_47003/anomaly-detection-in-time-series-data-with-python-5a15089636db?source=your_stories_page-------------------------------------)
9. [Dickey-Fuller Test for Stationarity in Time Series with Python](https://medium.com/@kylejones_47003/dickey-fuller-test-for-stationarity-in-time-series-with-python-4e4bf1953eed?source=your_stories_page-------------------------------------)
10. [Using Classification Model for Time Series Forecasting with Python](https://medium.com/@kylejones_47003/using-classification-model-for-time-series-forecasting-with-python-d74a1021a5c4?source=your_stories_page-------------------------------------)
11. [Measuring Error in Time Series Forecasting with Python](https://medium.com/@kylejones_47003/measuring-error-in-time-series-forecasting-with-python-18d743a535fd?source=your_stories_page-------------------------------------)
12. [Physics-informed anomaly detection in a wind turbine using Python with an autoencoder transformer](https://medium.com/@kylejones_47003/physics-informed-anomaly-detection-in-a-wind-turbine-using-python-with-an-autoencoder-transformer-06eb68aeb0e8?source=your_stories_page-------------------------------------)

## Example with synthetic data

```python
"""
Time Series as Supervised Learning - Synthetic Temperature Data
Sliding window approach with Random Forest for temperature forecasting
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

np.random.seed(42)

def create_features(series, window_size=7):
    """Create lagged features for supervised learning."""
    X, y = [], []
    for i in range(len(series) - window_size):
        X.append(series[i:i + window_size])
        y.append(series[i + window_size])
    return np.array(X), np.array(y)

# Generate synthetic temperature data
n_samples = 1000
time = np.arange(n_samples)
seasonal = 10 * np.sin(2 * np.pi * time / 365)
trend = 0.01 * time
noise = np.random.randn(n_samples) * 2
temperature = 20 + seasonal + trend + noise

# Create features with 7-day window
window_size = 7
X, y = create_features(temperature, window_size)

# Split
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

# Train model
model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# Predictions
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)

train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))

print(f"\nTrain RMSE: {train_rmse:.2f}°C")
print(f"Test RMSE:  {test_rmse:.2f}°C")

# Time series CV
tscv = TimeSeriesSplit(n_splits=5)
cv_scores = []
for train_idx, val_idx in tscv.split(X_train):
    cv_model = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
    cv_model.fit(X_train[train_idx], y_train[train_idx])
    cv_pred = cv_model.predict(X_train[val_idx])
    cv_scores.append(np.sqrt(mean_squared_error(y_train[val_idx], cv_pred)))

print(f"CV RMSE: {np.mean(cv_scores):.2f} ± {np.std(cv_scores):.2f}°C")

# Plot results
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

test_indices = np.arange(train_size, train_size + len(y_test))
ax1.plot(test_indices, y_test, label='Actual', linewidth=2, alpha=0.7)
ax1.plot(test_indices, y_pred_test, label='Predicted', linewidth=2, alpha=0.7, linestyle='--')
ax1.set_ylabel('Temperature (°C)')
ax1.set_title('Temperature Forecasting: Actual vs Predicted')
ax1.legend()

residuals = y_test - y_pred_test
ax2.scatter(y_pred_test, residuals, alpha=0.5)
ax2.axhline(y=0, color='r', linestyle='--')
ax2.set_xlabel('Predicted Temperature (°C)')
ax2.set_ylabel('Residuals (°C)')
ax2.set_title('Residual Plot')

plt.tight_layout()
plt.savefig('supervised_learning_forecast.png', dpi=150, bbox_inches='tight')
plt.close()

# Feature importance
importances = model.feature_importances_
feature_names = [f'Day-{i+1}' for i in range(window_size)]

fig, ax = plt.subplots(figsize=(10, 5))
ax.barh(feature_names, importances)
ax.set_xlabel('Importance')
ax.set_title('Feature Importance: Which Days Matter Most?')
plt.tight_layout()
plt.savefig('sliding_window_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()

# Multi-step forecasting
forecast_horizon = 3
X_multi, y_multi = [], []
for i in range(len(temperature) - window_size - forecast_horizon + 1):
    X_multi.append(temperature[i:i + window_size])
    y_multi.append(temperature[i + window_size:i + window_size + forecast_horizon])
X_multi, y_multi = np.array(X_multi), np.array(y_multi)

train_size_multi = int(len(X_multi) * 0.8)
X_train_multi = X_multi[:train_size_multi]
y_train_multi = y_multi[:train_size_multi]
X_test_multi = X_multi[train_size_multi:]
y_test_multi = y_multi[train_size_multi:]

model_multi = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model_multi.fit(X_train_multi, y_train_multi)
y_pred_multi = model_multi.predict(X_test_multi)

print(f"\nMulti-step forecasting:")
for h in range(forecast_horizon):
    horizon_rmse = np.sqrt(mean_squared_error(y_test_multi[:, h], y_pred_multi[:, h]))
    print(f"Day +{h+1} RMSE: {horizon_rmse:.2f}°C")

print('\nOutputs: supervised_learning_forecast.png, sliding_window_feature_importance.png')
```

# Thank you for being a part of the community

*Before you go:*

- Be sure to **clap** and **follow** the writer ️👏**️️**
- Follow us: [**X**](https://x.com/inPlainEngHQ) | [**LinkedIn**](https://www.linkedin.com/company/inplainenglish/) | [**YouTube**](https://www.youtube.com/channel/UCtipWUghju290NWcn8jhyAw) | [**Newsletter**](https://newsletter.plainenglish.io/) | [**Podcast**](https://open.spotify.com/show/7qxylRWKhvZwMz2WuEoua0)
- [**Check out CoFeed, the smart way to stay up-to-date with the latest in tech**](https://cofeed.app/) **🧪**
- [**Start your own free AI-powered blog on Differ**](https://differ.blog/) 🚀
- [**Join our content creators community on Discord**](https://discord.gg/in-plain-english-709094664682340443) 🧑🏻‍💻
- For more content, visit [**plainenglish.io**](https://plainenglish.io/) + [**stackademic.com**](https://stackademic.com/)
