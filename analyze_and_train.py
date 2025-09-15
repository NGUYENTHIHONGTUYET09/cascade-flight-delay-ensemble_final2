"""
Comprehensive analysis and training script for flight delay prediction
Based on the actual dataset structure
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

def analyze_dataset():
    """Analyze the dataset and return key statistics"""
    print("=" * 60)
    print("FLIGHT DELAY DATASET ANALYSIS")
    print("=" * 60)
    
    # Load dataset
    df = pd.read_csv('data/flight_delay_data.csv')
    
    print(f"Dataset shape: {df.shape}")
    print(f"Total samples: {df.shape[0]:,}")
    print(f"Total features: {df.shape[1]}")
    
    # Analyze target variable
    if 'arrival_delay' in df.columns:
        delays = df['arrival_delay'].dropna()
        print(f"\nArrival Delay Statistics:")
        print(f"  Mean: {delays.mean():.2f} minutes")
        print(f"  Median: {delays.median():.2f} minutes")
        print(f"  Std: {delays.std():.2f} minutes")
        print(f"  Min: {delays.min():.0f} minutes")
        print(f"  Max: {delays.max():.0f} minutes")
        
        # On-time performance
        ontime = (delays <= 15).sum()
        total = len(delays)
        ontime_pct = (ontime / total) * 100
        print(f"  On-time performance (≤15min): {ontime_pct:.1f}%")
    
    # Carriers and airports
    carriers = df['carrier_code'].nunique() if 'carrier_code' in df.columns else 0
    airports = pd.concat([df['origin_airport'], df['destination_airport']]).nunique() if 'origin_airport' in df.columns else 0
    
    print(f"\nOperational Statistics:")
    print(f"  Number of carriers: {carriers}")
    print(f"  Number of airports: {airports}")
    
    # Date range
    if 'date' in df.columns:
        dates = pd.to_datetime(df['date'])
        print(f"  Date range: {dates.min().strftime('%Y-%m-%d')} to {dates.max().strftime('%Y-%m-%d')}")
    
    # Weather features
    weather_cols = [col for col in df.columns if any(x in col.lower() for x in ['temperature', 'precipitation', 'wind', 'visibility', 'pressure'])]
    print(f"  Weather features: {len(weather_cols)}")
    
    return df

def prepare_features(df):
    """Prepare features for machine learning"""
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING")
    print("=" * 60)
    
    # Make a copy
    data = df.copy()
    
    # Handle missing values
    numeric_cols = data.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        data[col].fillna(data[col].median(), inplace=True)
    
    # Encode categorical variables
    categorical_cols = ['carrier_code', 'origin_airport', 'destination_airport', 'tail_number']
    label_encoders = {}
    
    for col in categorical_cols:
        if col in data.columns:
            le = LabelEncoder()
            data[col + '_encoded'] = le.fit_transform(data[col].astype(str))
            label_encoders[col] = le
    
    # Create temporal features
    if 'date' in data.columns:
        dates = pd.to_datetime(data['date'])
        data['year'] = dates.dt.year
        data['month'] = dates.dt.month
        data['day'] = dates.dt.day
        data['weekday'] = dates.dt.weekday
        data['quarter'] = dates.dt.quarter
        
        # Cyclical encoding for temporal features
        data['hour_sin'] = np.sin(2 * np.pi * data['hour'] / 24) if 'hour' in data.columns else 0
        data['hour_cos'] = np.cos(2 * np.pi * data['hour'] / 24) if 'hour' in data.columns else 0
        data['month_sin'] = np.sin(2 * np.pi * data['month'] / 12)
        data['month_cos'] = np.cos(2 * np.pi * data['month'] / 12)
        data['weekday_sin'] = np.sin(2 * np.pi * data['weekday'] / 7)
        data['weekday_cos'] = np.cos(2 * np.pi * data['weekday'] / 7)
    
    # Weather score (if weather features available)
    weather_cols = [col for col in data.columns if 'Wind' in col]
    if weather_cols:
        wind_col = weather_cols[0]
        data['weather_severity'] = data[wind_col] / 30 if wind_col in data.columns else 0
    
    # Select features for training
    feature_cols = []
    
    # Add encoded categorical features
    for col in categorical_cols:
        if col + '_encoded' in data.columns:
            feature_cols.append(col + '_encoded')
    
    # Add numeric features
    numeric_features = ['scheduled_elapsed_time', 'departure_delay'] + \
                      [col for col in data.columns if any(x in col for x in ['Temperature', 'Precipitation', 'Wind', 'Visibility', 'Pressure'])]
    
    for col in numeric_features:
        if col in data.columns:
            feature_cols.append(col)
    
    # Add temporal features
    temporal_features = ['year', 'month', 'day', 'weekday', 'quarter', 
                        'hour_sin', 'hour_cos', 'month_sin', 'month_cos', 'weekday_sin', 'weekday_cos']
    for col in temporal_features:
        if col in data.columns:
            feature_cols.append(col)
    
    print(f"Selected {len(feature_cols)} features for training")
    
    return data, feature_cols

def train_models(X, y):
    """Train multiple models and return results"""
    print("\n" + "=" * 60)
    print("MODEL TRAINING & EVALUATION")
    print("=" * 60)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {}
    results = {}
    
    # Linear Regression
    print("Training Linear Regression...")
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    y_pred_lr = lr.predict(X_test_scaled)
    models['Linear Regression'] = lr
    
    # Random Forest
    print("Training Random Forest...")
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    models['Random Forest'] = rf
    
    # XGBoost
    print("Training XGBoost...")
    xgb_model = xgb.XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    xgb_model.fit(X_train, y_train)
    y_pred_xgb = xgb_model.predict(X_test)
    models['XGBoost'] = xgb_model
    
    # LightGBM
    print("Training LightGBM...")
    lgb_model = lgb.LGBMRegressor(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1)
    lgb_model.fit(X_train, y_train)
    y_pred_lgb = lgb_model.predict(X_test)
    models['LightGBM'] = lgb_model
    
    # Evaluate models
    predictions = {
        'Linear Regression': y_pred_lr,
        'Random Forest': y_pred_rf,
        'XGBoost': y_pred_xgb,
        'LightGBM': y_pred_lgb
    }
    
    for name, y_pred in predictions.items():
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Calculate MAPE
        mape = np.mean(np.abs((y_test - y_pred) / np.where(y_test != 0, y_test, 1))) * 100
        
        # Accuracy within 10 minutes
        accuracy_10min = np.mean(np.abs(y_test - y_pred) <= 10) * 100
        
        results[name] = {
            'RMSE': rmse,
            'MAE': mae,
            'R²': r2,
            'MAPE': mape,
            'Accuracy_10min': accuracy_10min
        }
        
        print(f"\n{name} Results:")
        print(f"  RMSE: {rmse:.2f}")
        print(f"  MAE: {mae:.2f}")
        print(f"  R²: {r2:.3f}")
        print(f"  MAPE: {mape:.1f}%")
        print(f"  Accuracy (±10min): {accuracy_10min:.1f}%")
    
    # Feature importance (XGBoost)
    if hasattr(models['XGBoost'], 'feature_importances_'):
        feature_importance = models['XGBoost'].feature_importances_
        feature_names = [f"Feature_{i}" for i in range(len(feature_importance))]
        
        print(f"\nTop 10 Feature Importances (XGBoost):")
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': feature_importance
        }).sort_values('importance', ascending=False)
        
        for i, (_, row) in enumerate(importance_df.head(10).iterrows()):
            print(f"  {i+1}. {row['feature']}: {row['importance']:.3f}")
    
    return results, models

def main():
    """Main execution function"""
    
    # Analyze dataset
    df = analyze_dataset()
    
    # Prepare features
    data, feature_cols = prepare_features(df)
    
    # Prepare X and y
    X = data[feature_cols].fillna(0)
    y = data['arrival_delay'].fillna(0)
    
    # Remove extreme outliers
    Q1 = y.quantile(0.25)
    Q3 = y.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    mask = (y >= lower_bound) & (y <= upper_bound)
    X = X[mask]
    y = y[mask]
    
    print(f"\nAfter outlier removal: {len(X)} samples")
    
    # Train models
    results, models = train_models(X, y)
    
    # Print summary table
    print("\n" + "=" * 80)
    print("FINAL RESULTS SUMMARY")
    print("=" * 80)
    print(f"{'Model':<15} {'RMSE':<8} {'MAE':<8} {'R²':<8} {'MAPE':<8} {'Acc±10min':<10}")
    print("-" * 80)
    
    for name, metrics in results.items():
        print(f"{name:<15} {metrics['RMSE']:<8.2f} {metrics['MAE']:<8.2f} {metrics['R²']:<8.3f} {metrics['MAPE']:<8.1f}% {metrics['Accuracy_10min']:<10.1f}%")
    
    return results, models

if __name__ == "__main__":
    results, models = main()
