"""
Real dataset analysis and model training for LaTeX paper update
"""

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

def main():
    print("Loading flight delay dataset...")
    
    # Load the actual dataset
    df = pd.read_csv('data/flight_delay_data.csv')
    
    # Basic dataset info
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Dataset statistics
    total_samples = len(df)
    
    # Analyze delay statistics
    if 'arrival_delay' in df.columns:
        delays = df['arrival_delay'].dropna()
        mean_delay = delays.mean()
        median_delay = delays.median()
        std_delay = delays.std()
        ontime_rate = (delays <= 15).mean() * 100
        
        print(f"\nDelay Statistics:")
        print(f"Mean delay: {mean_delay:.1f} minutes")
        print(f"Median delay: {median_delay:.1f} minutes") 
        print(f"Std delay: {std_delay:.1f} minutes")
        print(f"On-time rate (≤15min): {ontime_rate:.1f}%")
    
    # Count unique carriers and airports
    n_carriers = df['carrier_code'].nunique() if 'carrier_code' in df.columns else 0
    n_airports = len(set(df['origin_airport'].unique()).union(set(df['destination_airport'].unique()))) if 'origin_airport' in df.columns else 0
    
    print(f"\nOperational Coverage:")
    print(f"Number of carriers: {n_carriers}")
    print(f"Number of airports: {n_airports}")
    
    # Prepare features for ML
    data = df.copy()
    
    # Handle missing values
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        data[col].fillna(data[col].median(), inplace=True)
    
    # Encode categorical variables
    le_carrier = LabelEncoder()
    le_origin = LabelEncoder()
    le_dest = LabelEncoder()
    
    if 'carrier_code' in data.columns:
        data['carrier_encoded'] = le_carrier.fit_transform(data['carrier_code'].astype(str))
    if 'origin_airport' in data.columns:
        data['origin_encoded'] = le_origin.fit_transform(data['origin_airport'].astype(str))
    if 'destination_airport' in data.columns:
        data['dest_encoded'] = le_dest.fit_transform(data['destination_airport'].astype(str))
    
    # Create temporal features
    if 'month' in data.columns and 'day' in data.columns:
        data['month_sin'] = np.sin(2 * np.pi * data['month'] / 12)
        data['month_cos'] = np.cos(2 * np.pi * data['month'] / 12)
        data['day_sin'] = np.sin(2 * np.pi * data['day'] / 31)
        data['day_cos'] = np.cos(2 * np.pi * data['day'] / 31)
    
    # Select features
    feature_cols = []
    
    # Add encoded categorical
    for col in ['carrier_encoded', 'origin_encoded', 'dest_encoded']:
        if col in data.columns:
            feature_cols.append(col)
    
    # Add numeric features
    numeric_features = ['scheduled_elapsed_time', 'departure_delay', 'month', 'day', 'weekday']
    weather_features = [col for col in data.columns if any(x in col for x in ['Temperature', 'Precipitation', 'Wind', 'Visibility', 'Pressure'])]
    
    feature_cols.extend([col for col in numeric_features + weather_features if col in data.columns])
    
    # Add temporal cycles
    for col in ['month_sin', 'month_cos', 'day_sin', 'day_cos']:
        if col in data.columns:
            feature_cols.append(col)
    
    print(f"\nSelected {len(feature_cols)} features for training")
    
    # Prepare data for training
    X = data[feature_cols].fillna(0)
    y = data['arrival_delay'].fillna(0)
    
    # Remove extreme outliers
    mask = (y >= -60) & (y <= 300)
    X = X[mask]
    y = y[mask]
    
    print(f"Training samples after outlier removal: {len(X)}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features for linear regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train models
    models = {}
    results = {}
    
    print("\nTraining models...")
    
    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    y_pred_lr = lr.predict(X_test_scaled)
    
    # Random Forest
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    
    # XGBoost
    xgb_model = xgb.XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    xgb_model.fit(X_train, y_train)
    y_pred_xgb = xgb_model.predict(X_test)
    
    # LightGBM
    lgb_model = lgb.LGBMRegressor(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1)
    lgb_model.fit(X_train, y_train)
    y_pred_lgb = lgb_model.predict(X_test)
    
    # Evaluate all models
    predictions = {
        'Linear Regression': y_pred_lr,
        'Random Forest': y_pred_rf,
        'XGBoost': y_pred_xgb,
        'LightGBM': y_pred_lgb
    }
    
    print("\n" + "="*70)
    print("MODEL PERFORMANCE RESULTS")
    print("="*70)
    print(f"{'Model':<18} {'RMSE':<8} {'MAE':<8} {'R²':<8} {'MAPE':<8} {'Acc±10min'}")
    print("-"*70)
    
    for name, y_pred in predictions.items():
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Calculate MAPE (avoid division by zero)
        mape = np.mean(np.abs((y_test - y_pred) / np.where(np.abs(y_test) > 0.1, y_test, 1))) * 100
        
        # Accuracy within 10 minutes
        accuracy_10min = np.mean(np.abs(y_test - y_pred) <= 10) * 100
        
        results[name] = {
            'RMSE': rmse,
            'MAE': mae,
            'R²': r2,
            'MAPE': mape,
            'Accuracy_10min': accuracy_10min
        }
        
        print(f"{name:<18} {rmse:<8.2f} {mae:<8.2f} {r2:<8.3f} {mape:<8.1f}% {accuracy_10min:<8.1f}%")
    
    # Feature importance from XGBoost
    if len(feature_cols) > 0:
        importance = xgb_model.feature_importances_
        feature_importance = list(zip(feature_cols, importance))
        feature_importance.sort(key=lambda x: x[1], reverse=True)
        
        print(f"\nTop 10 Feature Importances (XGBoost):")
        for i, (feature, imp) in enumerate(feature_importance[:10]):
            print(f"{i+1:2d}. {feature:<25} {imp:.3f}")
    
    # Summary for LaTeX
    print("\n" + "="*70)
    print("LATEX TABLE FORMAT")
    print("="*70)
    
    for name, metrics in results.items():
        name_short = name.replace('Linear Regression', 'Linear Reg').replace('Random Forest', 'Random Forest')
        print(f"{name_short} & {metrics['RMSE']:.2f} & {metrics['MAE']:.2f} & {metrics['R²']:.3f} & {metrics['MAPE']:.1f}\\% & - & - \\\\")
    
    # Dataset summary for abstract
    print(f"\n" + "="*70)
    print("DATASET SUMMARY FOR PAPER")
    print("="*70)
    print(f"Total samples: {total_samples:,}")
    print(f"Features: {len(feature_cols)}")
    print(f"Carriers: {n_carriers}")
    print(f"Airports: {n_airports}")
    if 'arrival_delay' in df.columns:
        print(f"Mean delay: {mean_delay:.1f} minutes")
        print(f"On-time rate: {ontime_rate:.1f}%")
    
    return results

if __name__ == "__main__":
    results = main()
