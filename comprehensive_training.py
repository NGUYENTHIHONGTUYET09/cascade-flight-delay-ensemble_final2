import os
import pandas as pd
import numpy as np
import joblib
import time
from datetime import datetime

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler

import sys
sys.path.append(os.path.abspath('.'))
from services.utils import preprocess_data

print("="*60)
print("COMPREHENSIVE FLIGHT DELAY PREDICTION TRAINING")
print("="*60)

# Load and preprocess data
print("\n📥 Loading dataset...")
df = pd.read_csv('data/flight_delay_data.csv')
print(f"✅ Dataset loaded: {df.shape[0]:,} rows, {df.shape[1]} columns")

# Dataset analysis
print("\n📊 DATASET ANALYSIS")
print("-" * 30)
print(f"Total flights: {len(df):,}")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")
print(f"Unique carriers: {df['carrier_code'].nunique()}")
print(f"Unique origin airports: {df['origin_airport'].nunique()}")
print(f"Unique destination airports: {df['destination_airport'].nunique()}")

# Delay statistics
if 'arrival_delay' in df.columns:
    delay_stats = df['arrival_delay'].describe()
    print(f"\n🕐 DELAY STATISTICS")
    print(f"Mean delay: {delay_stats['mean']:.2f} minutes")
    print(f"Median delay: {delay_stats['50%']:.2f} minutes") 
    print(f"Std deviation: {delay_stats['std']:.2f} minutes")
    print(f"Min delay: {delay_stats['min']:.2f} minutes")
    print(f"Max delay: {delay_stats['max']:.2f} minutes")
    
    on_time = (df['arrival_delay'] <= 0).sum()
    delayed = (df['arrival_delay'] > 0).sum()
    print(f"On-time flights: {on_time:,} ({on_time/len(df)*100:.1f}%)")
    print(f"Delayed flights: {delayed:,} ({delayed/len(df)*100:.1f}%)")

# Remove outliers
print("\n🧹 Removing outliers...")
initial_count = len(df)
df = df[(df['arrival_delay'] >= -60) & (df['arrival_delay'] <= 180)]
final_count = len(df)
print(f"Removed {initial_count - final_count:,} outlier records")
print(f"Final dataset: {final_count:,} records")

# Preprocess data
print("\n⚙️ Preprocessing data...")
X, y = preprocess_data(df)
X = X.select_dtypes(include=["number"]).fillna(0)
y = y.fillna(0)

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"Number of features: {X.shape[1]}")

# Feature categories analysis
feature_names = list(X.columns)
temporal_features = [f for f in feature_names if any(word in f.lower() for word in ['hour', 'day', 'month', 'year', 'weekday'])]
weather_features = [f for f in feature_names if any(word in f.lower() for word in ['temperature', 'precipitation', 'pressure', 'visibility', 'wind'])]
flight_features = [f for f in feature_names if any(word in f.lower() for word in ['elapsed', 'carrier', 'flight', 'tail'])]
airport_features = [f for f in feature_names if any(word in f.lower() for word in ['origin', 'destination', 'airport'])]

print(f"\n📋 FEATURE CATEGORIES")
print(f"Temporal features: {len(temporal_features)}")
print(f"Weather features: {len(weather_features)}")
print(f"Flight features: {len(flight_features)}")
print(f"Airport features: {len(airport_features)}")
print(f"Other features: {len(feature_names) - len(temporal_features) - len(weather_features) - len(flight_features) - len(airport_features)}")

# Train/test split
print("\n🔄 Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=None)
print(f"Training set: {X_train.shape[0]:,} samples")
print(f"Test set: {X_test.shape[0]:,} samples")

# Scale data for Linear Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Define models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "XGBoost": XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "LightGBM": LGBMRegressor(n_estimators=100, random_state=42, n_jobs=-1)
}

# Training and evaluation
print("\n🤖 TRAINING MODELS")
print("="*50)

results = {}
model_objects = {}

for name, model in models.items():
    print(f"\n🔹 Training {name}...")
    start_time = time.time()
    
    # Use scaled data for Linear Regression, original for others
    if name == "Linear Regression":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        train_pred = model.predict(X_train_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        train_pred = model.predict(X_train)
    
    training_time = time.time() - start_time
    
    # Calculate metrics
    test_mse = mean_squared_error(y_test, y_pred)
    test_rmse = np.sqrt(test_mse)
    test_mae = mean_absolute_error(y_test, y_pred)
    test_r2 = r2_score(y_test, y_pred)
    
    train_mse = mean_squared_error(y_train, train_pred)
    train_rmse = np.sqrt(train_mse)
    
    # Calculate MAPE (avoiding division by zero)
    mask = y_test != 0
    test_mape = np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100 if mask.sum() > 0 else 0
    
    # Accuracy within ±10 minutes
    accuracy_10min = np.mean(np.abs(y_test - y_pred) <= 10) * 100
    
    results[name] = {
        'RMSE': test_rmse,
        'MAE': test_mae,
        'R²': test_r2,
        'MAPE': test_mape,
        'Training Time (s)': training_time,
        'Train RMSE': train_rmse,
        'Accuracy (±10min)': accuracy_10min
    }
    
    model_objects[name] = model
    
    print(f"  ✅ RMSE: {test_rmse:.2f} minutes")
    print(f"  ✅ MAE: {test_mae:.2f} minutes")
    print(f"  ✅ R²: {test_r2:.3f}")
    print(f"  ✅ MAPE: {test_mape:.1f}%")
    print(f"  ✅ Training time: {training_time:.1f}s")
    print(f"  ✅ Accuracy (±10min): {accuracy_10min:.1f}%")

# Create ensemble
print(f"\n🎯 Creating Ensemble Model...")
ensemble_predictions = np.zeros(len(y_test))
weights = {'Random Forest': 0.3, 'XGBoost': 0.4, 'LightGBM': 0.3}

for model_name, weight in weights.items():
    model = model_objects[model_name]
    if model_name == "Linear Regression":
        pred = model.predict(X_test_scaled)
    else:
        pred = model.predict(X_test)
    ensemble_predictions += weight * pred

# Ensemble metrics
ensemble_rmse = np.sqrt(mean_squared_error(y_test, ensemble_predictions))
ensemble_mae = mean_absolute_error(y_test, ensemble_predictions)
ensemble_r2 = r2_score(y_test, ensemble_predictions)
mask = y_test != 0
ensemble_mape = np.mean(np.abs((y_test[mask] - ensemble_predictions[mask]) / y_test[mask])) * 100 if mask.sum() > 0 else 0
ensemble_accuracy = np.mean(np.abs(y_test - ensemble_predictions) <= 10) * 100

results['Ensemble'] = {
    'RMSE': ensemble_rmse,
    'MAE': ensemble_mae,
    'R²': ensemble_r2,
    'MAPE': ensemble_mape,
    'Training Time (s)': sum([results[name]['Training Time (s)'] for name in weights.keys()]),
    'Accuracy (±10min)': ensemble_accuracy
}

print(f"  ✅ Ensemble RMSE: {ensemble_rmse:.2f} minutes")
print(f"  ✅ Ensemble MAE: {ensemble_mae:.2f} minutes")
print(f"  ✅ Ensemble R²: {ensemble_r2:.3f}")
print(f"  ✅ Ensemble MAPE: {ensemble_mape:.1f}%")
print(f"  ✅ Ensemble Accuracy (±10min): {ensemble_accuracy:.1f}%")

# Feature importance (XGBoost)
print(f"\n📈 FEATURE IMPORTANCE (XGBoost Top 10)")
print("-" * 40)
xgb_model = model_objects['XGBoost']
feature_importance = xgb_model.feature_importances_
feature_names_array = np.array(feature_names)
top_indices = np.argsort(feature_importance)[::-1][:10]

for i, idx in enumerate(top_indices):
    print(f"{i+1:2d}. {feature_names_array[idx]:<25} {feature_importance[idx]:.3f}")

# Summary table
print(f"\n📊 RESULTS SUMMARY")
print("="*80)
print(f"{'Model':<15} {'RMSE':<8} {'MAE':<8} {'R²':<8} {'MAPE':<8} {'Accuracy':<10} {'Time(s)':<8}")
print("-" * 80)
for name, metrics in results.items():
    print(f"{name:<15} {metrics['RMSE']:<8.2f} {metrics['MAE']:<8.2f} {metrics['R²']:<8.3f} "
          f"{metrics['MAPE']:<8.1f} {metrics['Accuracy (±10min)']:<10.1f} {metrics['Training Time (s)']:<8.1f}")

# Save models
print(f"\n💾 Saving models...")
os.makedirs('models', exist_ok=True)

# Save individual models
for name, model in model_objects.items():
    filename = name.replace(' ', '_').lower() + '_model.pkl'
    joblib.dump(model, f'models/{filename}')
    print(f"  ✅ Saved {filename}")

# Save scaler
joblib.dump(scaler, 'models/scaler.pkl')
print(f"  ✅ Saved scaler.pkl")

# Save feature names
joblib.dump(feature_names, 'models/feature_columns.pkl')
print(f"  ✅ Saved feature_columns.pkl")

# Save results for LaTeX
results_for_latex = {
    'dataset_size': len(df),
    'features_count': len(feature_names),
    'temporal_features': len(temporal_features),
    'weather_features': len(weather_features),
    'flight_features': len(flight_features),
    'airport_features': len(airport_features),
    'mean_delay': df['arrival_delay'].mean(),
    'on_time_percentage': (df['arrival_delay'] <= 0).mean() * 100,
    'model_results': results,
    'top_features': [(feature_names_array[idx], feature_importance[idx]) for idx in top_indices]
}

joblib.dump(results_for_latex, 'models/latex_results.pkl')
print(f"  ✅ Saved latex_results.pkl for paper")

print(f"\n🎉 TRAINING COMPLETED SUCCESSFULLY!")
print(f"📅 Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
print("="*60)
