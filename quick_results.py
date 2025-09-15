import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# Load dataset
df = pd.read_csv('data/flight_delay_data.csv')
print(f"Dataset loaded: {df.shape}")

# Quick feature preparation
data = df.copy()
for col in data.select_dtypes(include=[np.number]).columns:
    data[col].fillna(data[col].median(), inplace=True)

# Simple encoding
if 'carrier_code' in data.columns:
    le = LabelEncoder()
    data['carrier_encoded'] = le.fit_transform(data['carrier_code'].astype(str))

# Basic features
features = ['scheduled_elapsed_time', 'departure_delay', 'month', 'day', 'weekday', 'carrier_encoded']
weather_features = [col for col in data.columns if 'Temperature' in col or 'Wind' in col or 'Precipitation' in col]
features.extend([col for col in weather_features[:6] if col in data.columns])  # Take first 6 weather features

X = data[features].fillna(0)
y = data['arrival_delay'].fillna(0)

# Remove outliers
mask = (y >= -60) & (y <= 300)
X, y = X[mask], y[mask]

print(f"Training samples: {len(X)}, Features: {len(features)}")

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Models
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=50, random_state=42),
    'XGBoost': xgb.XGBRegressor(n_estimators=50, random_state=42),
    'LightGBM': lgb.LGBMRegressor(n_estimators=50, random_state=42, verbose=-1)
}

print("\nModel Performance:")
print("Model               RMSE     MAE      R²       MAPE")
print("-" * 55)

for name, model in models.items():
    if name == 'Linear Regression':
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    mape = np.mean(np.abs((y_test - y_pred) / np.where(np.abs(y_test) > 0.1, y_test, 1))) * 100
    
    print(f"{name:<18} {rmse:8.2f} {mae:8.2f} {r2:8.3f} {mape:8.1f}%")

# XGBoost feature importance
xgb_model = models['XGBoost']
importance = xgb_model.feature_importances_
feat_imp = list(zip(features, importance))
feat_imp.sort(key=lambda x: x[1], reverse=True)

print(f"\nTop Feature Importances:")
for i, (feat, imp) in enumerate(feat_imp[:8]):
    print(f"{i+1}. {feat}: {imp:.3f}")
