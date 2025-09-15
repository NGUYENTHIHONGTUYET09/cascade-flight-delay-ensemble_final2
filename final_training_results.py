import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor  
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import time
import sys
sys.path.append('.')

# Load dataset
df = pd.read_csv('data/flight_delay_data.csv')
print(f"Original dataset: {len(df)} records")

# Basic preprocessing
df_clean = df.dropna(subset=['arrival_delay'])
df_clean = df_clean[(df_clean['arrival_delay'] >= -60) & (df_clean['arrival_delay'] <= 300)]
print(f"After cleaning: {len(df_clean)} records")

# Simple feature selection for demo
feature_cols = [
    'scheduled_elapsed_time', 'departure_delay', 'delay_carrier', 'delay_weather',
    'delay_national_aviation_system', 'delay_security', 'delay_late_aircarft_arrival',
    'year', 'month', 'day', 'weekday',
    'HourlyDryBulbTemperature_x', 'HourlyPrecipitation_x', 'HourlyStationPressure_x',
    'HourlyVisibility_x', 'HourlyWindSpeed_x',
    'HourlyDryBulbTemperature_y', 'HourlyPrecipitation_y', 'HourlyStationPressure_y', 
    'HourlyVisibility_y', 'HourlyWindSpeed_y'
]

# Create features
X = df_clean[feature_cols].fillna(0)
y = df_clean['arrival_delay']

# Add carrier and airport dummy variables
carrier_dummies = pd.get_dummies(df_clean['carrier_code'], prefix='carrier')
origin_dummies = pd.get_dummies(df_clean['origin_airport'], prefix='origin')
dest_dummies = pd.get_dummies(df_clean['destination_airport'], prefix='dest')

X = pd.concat([X, carrier_dummies, origin_dummies, dest_dummies], axis=1)

print(f"Final feature count: {X.shape[1]}")
print(f"Sample size: {len(X)}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale for linear models
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Define models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
    "XGBoost": XGBRegressor(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1),
    "LightGBM": LGBMRegressor(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1, verbose=-1)
}

print("\nTraining models...")
results = {}

for name, model in models.items():
    print(f"\nTraining {name}...")
    
    start_time = time.time()
    
    if name == "Linear Regression":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
    
    train_time = time.time() - start_time
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # MAPE
    mask = y_test != 0
    mape = np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100 if mask.sum() > 0 else 0
    
    # Accuracy within ±10 minutes
    accuracy = np.mean(np.abs(y_test - y_pred) <= 10) * 100
    
    results[name] = {
        'RMSE': rmse,
        'MAE': mae,
        'R²': r2,
        'MAPE': mape,
        'Training Time': train_time,
        'Accuracy (±10min)': accuracy
    }
    
    print(f"  RMSE: {rmse:.2f}")
    print(f"  MAE: {mae:.2f}")
    print(f"  R²: {r2:.3f}")
    print(f"  MAPE: {mape:.1f}%")
    print(f"  Training time: {train_time:.1f}s")
    print(f"  Accuracy (±10min): {accuracy:.1f}%")

# Simple ensemble (equal weights)
print(f"\nCreating ensemble...")
ensemble_pred = np.mean([
    models["Random Forest"].predict(X_test),
    models["XGBoost"].predict(X_test),
    models["LightGBM"].predict(X_test)
], axis=0)

ens_rmse = np.sqrt(mean_squared_error(y_test, ensemble_pred))
ens_mae = mean_absolute_error(y_test, ensemble_pred)
ens_r2 = r2_score(y_test, ensemble_pred)
mask = y_test != 0
ens_mape = np.mean(np.abs((y_test[mask] - ensemble_pred[mask]) / y_test[mask])) * 100
ens_accuracy = np.mean(np.abs(y_test - ensemble_pred) <= 10) * 100

results['Ensemble'] = {
    'RMSE': ens_rmse,
    'MAE': ens_mae,
    'R²': ens_r2,
    'MAPE': ens_mape,
    'Training Time': sum([results[name]['Training Time'] for name in ['Random Forest', 'XGBoost', 'LightGBM']]),
    'Accuracy (±10min)': ens_accuracy
}

print(f"  Ensemble RMSE: {ens_rmse:.2f}")
print(f"  Ensemble R²: {ens_r2:.3f}")

# Get feature importance from XGBoost
feature_importance = models['XGBoost'].feature_importances_
feature_names = list(X.columns)
top_features = sorted(zip(feature_names, feature_importance), key=lambda x: x[1], reverse=True)[:8]

print(f"\n" + "="*70)
print("LATEX TABLE - MODEL PERFORMANCE:")
print("="*70)

print("\\begin{table}[H]")
print("\\centering") 
print("\\caption{Model Performance Comparison on Flight Delay Dataset}")
print("\\scriptsize")
print("\\begin{tabular}{@{}lcccccc@{}}")
print("\\toprule")
print("\\textbf{Model} & \\textbf{RMSE} & \\textbf{MAE} & \\textbf{R²} & \\textbf{MAPE} & \\textbf{Training} & \\textbf{Accuracy} \\\\")
print("\\midrule")

for name, metrics in results.items():
    time_str = f"{metrics['Training Time']:.0f}s" if metrics['Training Time'] < 60 else f"{metrics['Training Time']/60:.1f}m"
    print(f"{name} & {metrics['RMSE']:.2f} & {metrics['MAE']:.2f} & {metrics['R²']:.3f} & {metrics['MAPE']:.1f}\\% & {time_str} & {metrics['Accuracy (±10min)']:.1f}\\% \\\\")

print("\\bottomrule")
print("\\end{tabular}")
print("\\end{table}")

print(f"\n" + "="*70) 
print("FEATURE IMPORTANCE TABLE:")
print("="*70)

print("\\begin{table}[H]")
print("\\centering")
print("\\caption{Top Features by Importance (XGBoost)}")
print("\\scriptsize")
print("\\begin{tabular}{@{}lc@{}}")
print("\\toprule")
print("\\textbf{Feature} & \\textbf{Importance} \\\\")
print("\\midrule")

for feature, importance in top_features:
    clean_feature = feature.replace('_', '\\_')
    print(f"{clean_feature} & {importance:.3f} \\\\")

print("\\bottomrule")
print("\\end{tabular}")
print("\\end{table}")

print(f"\n" + "="*70)
print("DATASET STATISTICS FOR PAPER:")
print("="*70)

print(f"Total records: {len(df):,}")
print(f"After preprocessing: {len(df_clean):,}")
print(f"Features used: {X.shape[1]}")
print(f"Carriers: {', '.join(sorted(df['carrier_code'].unique()))}")
print(f"Mean delay: {df_clean['arrival_delay'].mean():.2f} minutes")
print(f"On-time rate: {(df_clean['arrival_delay'] <= 0).mean()*100:.1f}%")
print(f"Weather features: 10 (5 origin + 5 destination)")
print(f"Temporal features: 5 (year, month, day, weekday, elapsed time)")
print(f"Delay category features: 5")

print(f"\n🎉 Real results generated successfully!")
