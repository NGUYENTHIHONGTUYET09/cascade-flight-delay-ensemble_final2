import os
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import sys
sys.path.append('.')
from services.utils import preprocess_data

# Load and analyze dataset
print("Loading dataset...")
df = pd.read_csv('data/flight_delay_data.csv')

print(f"Dataset info:")
print(f"- Total records: {len(df):,}")
print(f"- Columns: {len(df.columns)}")
print(f"- Date range: {df['date'].min()} to {df['date'].max()}")
print(f"- Carriers: {', '.join(df['carrier_code'].unique())}")
print(f"- Origin airports: {df['origin_airport'].nunique()}")
print(f"- Destination airports: {df['destination_airport'].nunique()}")

# Delay statistics
delay_stats = df['arrival_delay'].describe()
print(f"\nDelay statistics:")
print(f"- Mean: {delay_stats['mean']:.2f} minutes")
print(f"- Median: {delay_stats['50%']:.2f} minutes")
print(f"- Std: {delay_stats['std']:.2f} minutes")
print(f"- On-time (<=0): {(df['arrival_delay'] <= 0).mean()*100:.1f}%")

# Remove extreme outliers for better model performance
df_clean = df[(df['arrival_delay'] >= -60) & (df['arrival_delay'] <= 300)]
print(f"After removing outliers: {len(df_clean):,} records")

# Preprocess
X, y = preprocess_data(df_clean)
X = X.select_dtypes(include=["number"]).fillna(0)
y = y.fillna(0)

print(f"\nFeatures: {X.shape[1]}")
print(f"Samples: {len(X)}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale for linear regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Define models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "XGBoost": XGBRegressor(n_estimators=100, random_state=42),
    "LightGBM": LGBMRegressor(n_estimators=100, random_state=42, verbose=-1)
}

print(f"\nTraining models...")
results = {}

for name, model in models.items():
    print(f"Training {name}...")
    
    if name == "Linear Regression":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        inference_data = X_test_scaled[:100]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        inference_data = X_test[:100]
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    # MAPE calculation (avoiding division by zero)
    mask = y_test != 0
    mape = np.mean(np.abs((y_test[mask] - y_pred[mask]) / y_test[mask])) * 100 if mask.sum() > 0 else 0
    
    # Inference time (rough estimate)
    import time
    start = time.time()
    for _ in range(10):
        _ = model.predict(inference_data)
    inference_time = (time.time() - start) / 10 * 1000  # ms
    
    results[name] = {
        'RMSE': rmse,
        'MAE': mae,
        'R²': r2,
        'MAPE': mape,
        'Inference (ms)': inference_time
    }
    
    print(f"  RMSE: {rmse:.2f}, MAE: {mae:.2f}, R²: {r2:.3f}")

# Create ensemble
print(f"\nCreating ensemble...")
ensemble_pred = np.zeros(len(y_test))
weights = {'Random Forest': 0.3, 'XGBoost': 0.4, 'LightGBM': 0.3}

for model_name, weight in weights.items():
    model = models[model_name]
    if model_name == "Linear Regression":
        pred = model.predict(X_test_scaled)
    else:
        pred = model.predict(X_test)
    ensemble_pred += weight * pred

# Ensemble metrics
ens_rmse = np.sqrt(mean_squared_error(y_test, ensemble_pred))
ens_mae = mean_absolute_error(y_test, ensemble_pred)
ens_r2 = r2_score(y_test, ensemble_pred)
mask = y_test != 0
ens_mape = np.mean(np.abs((y_test[mask] - ensemble_pred[mask]) / y_test[mask])) * 100 if mask.sum() > 0 else 0

results['Ensemble'] = {
    'RMSE': ens_rmse,
    'MAE': ens_mae,
    'R²': ens_r2,
    'MAPE': ens_mape,
    'Inference (ms)': sum([results[name]['Inference (ms)'] for name in weights.keys()])
}

print(f"Ensemble - RMSE: {ens_rmse:.2f}, MAE: {ens_mae:.2f}, R²: {ens_r2:.3f}")

# Feature importance from XGBoost
feature_importance = models['XGBoost'].feature_importances_
feature_names = list(X.columns)
top_features = sorted(zip(feature_names, feature_importance), key=lambda x: x[1], reverse=True)[:10]

print(f"\nTop 10 features:")
for i, (feature, importance) in enumerate(top_features):
    print(f"{i+1:2d}. {feature:<30} {importance:.3f}")

# Generate LaTeX table
print(f"\n" + "="*60)
print("LATEX TABLE FOR PAPER:")
print("="*60)

print("\\begin{table}[H]")
print("\\centering")
print("\\caption{Model Performance Comparison - Real Dataset Results}")
print("\\scriptsize")
print("\\begin{tabular}{@{}lccccc@{}}")
print("\\toprule")
print("\\textbf{Model} & \\textbf{RMSE} & \\textbf{MAE} & \\textbf{R²} & \\textbf{MAPE} & \\textbf{Inference} \\\\")
print("\\midrule")

for name, metrics in results.items():
    print(f"{name} & {metrics['RMSE']:.2f} & {metrics['MAE']:.2f} & {metrics['R²']:.3f} & {metrics['MAPE']:.1f}\\% & {metrics['Inference (ms)']:.1f}ms \\\\")

print("\\bottomrule")
print("\\end{tabular}")
print("\\end{table}")

# Feature importance table
print(f"\n\\begin{table}[H]")
print("\\centering")
print("\\caption{Top 10 Feature Importance (XGBoost)}")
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

# Dataset info for paper
print(f"\n" + "="*60)
print("DATASET INFORMATION FOR PAPER:")
print("="*60)
print(f"Total flight records: {len(df):,}")
print(f"After preprocessing: {len(df_clean):,}")
print(f"Number of features: {X.shape[1]}")
print(f"Carriers: {', '.join(sorted(df['carrier_code'].unique()))}")
print(f"Origin airports: {df['origin_airport'].nunique()}")
print(f"Destination airports: {df['destination_airport'].nunique()}")
print(f"Mean delay: {delay_stats['mean']:.2f} minutes")
print(f"On-time percentage: {(df['arrival_delay'] <= 0).mean()*100:.1f}%")

print(f"\n🎉 Analysis completed! Use the above tables and information in your LaTeX paper.")
