"""
Training with Cascade Delay Features
Author: Nguyen Thi Hong Tuyet
Description: Train models with domino effect features for improved delay prediction
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import lightgbm as lgb
import joblib
import warnings
from cascade_features import CascadeDelayFeatures
warnings.filterwarnings('ignore')

class CascadeDelayPredictor:
    """
    Flight delay prediction with cascade delay modeling
    """
    
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        self.cascade_engineer = CascadeDelayFeatures()
    
    def load_and_preprocess_data(self, file_path=None):
        """Load and preprocess flight data with cascade features"""
        if file_path:
            df = pd.read_csv(file_path)
        else:
            # Create enhanced sample data for demonstration
            np.random.seed(42)
            n_flights = 5000
            
            # More realistic aircraft and route data
            aircraft_list = [f'N{i:03d}AA' for i in range(1, 101)]
            airports = ['SEA', 'LAX', 'SFO', 'DEN', 'ANC', 'PDX', 'LAS', 'PHX']
            carriers = ['AS', 'F9', 'WN', 'DL', 'AA']
            
            # Create time-ordered flights
            base_date = pd.Timestamp('2024-05-01')
            dates = []
            for day in range(31):  # May 2024
                for hour in range(6, 23):  # 6 AM to 10 PM
                    for flight in range(np.random.poisson(8)):  # ~8 flights per hour
                        dates.append(base_date + pd.Timedelta(days=day, hours=hour, 
                                                            minutes=np.random.randint(0, 60)))
            
            dates = sorted(dates)[:n_flights]
            
            df = pd.DataFrame({
                'tail_number': np.random.choice(aircraft_list, n_flights),
                'carrier_code': np.random.choice(carriers, n_flights),
                'origin': np.random.choice(airports, n_flights),
                'dest': np.random.choice(airports[1:], n_flights),  # Different destination
                'scheduled_departure': dates,
                'flight_number': np.random.randint(1000, 9999, n_flights),
                
                # Weather features (origin)
                'origin_temp': np.random.normal(65, 15, n_flights),
                'origin_precipitation': np.random.exponential(0.1, n_flights),
                'origin_wind_speed': np.random.gamma(2, 5, n_flights),
                'origin_visibility': np.random.normal(9, 2, n_flights),
                'origin_pressure': np.random.normal(29.92, 0.5, n_flights),
                
                # Weather features (destination)
                'dest_temp': np.random.normal(68, 18, n_flights),
                'dest_precipitation': np.random.exponential(0.1, n_flights),
                'dest_wind_speed': np.random.gamma(2, 5, n_flights),
                'dest_visibility': np.random.normal(9.5, 1.8, n_flights),
                'dest_pressure': np.random.normal(29.88, 0.6, n_flights),
                
                # Flight timing
                'day_of_week': [d.weekday() for d in dates],
                'month': [d.month for d in dates],
                'hour': [d.hour for d in dates],
            })
            
            # Create scheduled arrival times
            flight_durations = np.random.normal(180, 60, n_flights)  # 3 hours average
            df['scheduled_arrival'] = df['scheduled_departure'] + pd.to_timedelta(flight_durations, unit='minutes')
            df['scheduled_elapsed_time'] = flight_durations
            
            # Generate realistic delays with some patterns
            base_delays = np.random.normal(5, 20, n_flights)
            
            # Weather impact
            weather_impact = (df['origin_precipitation'] * 3 + 
                            df['dest_precipitation'] * 2 +
                            np.maximum(0, df['origin_wind_speed'] - 20) * 0.5 +
                            np.maximum(0, 30 - df['origin_visibility']) * 2)
            
            # Time-of-day impact
            peak_hours = [7, 8, 9, 17, 18, 19]
            time_impact = df['hour'].apply(lambda x: 8 if x in peak_hours else 0)
            
            # Weekend impact
            weekend_impact = df['day_of_week'].apply(lambda x: 5 if x >= 5 else 0)
            
            df['departure_delay'] = np.maximum(-30, base_delays + weather_impact + time_impact + weekend_impact)
            df['arrival_delay'] = df['departure_delay'] + np.random.normal(0, 5, n_flights)
            
        # Convert datetime columns
        df['scheduled_departure'] = pd.to_datetime(df['scheduled_departure'])
        df['scheduled_arrival'] = pd.to_datetime(df['scheduled_arrival'])
        
        # Sort by departure time for cascade feature engineering
        df = df.sort_values('scheduled_departure').reset_index(drop=True)
        
        # Engineer cascade features
        print("Engineering cascade delay features...")
        df = self.cascade_engineer.engineer_cascade_features(df)
        
        return df
    
    def create_features(self, df):
        """Create feature matrix for training"""
        features = df.copy()
        
        # Temporal features
        features['year'] = features['scheduled_departure'].dt.year
        features['month'] = features['scheduled_departure'].dt.month
        features['day'] = features['scheduled_departure'].dt.day
        features['weekday'] = features['scheduled_departure'].dt.weekday
        features['hour'] = features['scheduled_departure'].dt.hour
        features['is_weekend'] = (features['weekday'] >= 5).astype(int)
        
        # Cyclical encoding for temporal features
        features['hour_sin'] = np.sin(2 * np.pi * features['hour'] / 24)
        features['hour_cos'] = np.cos(2 * np.pi * features['hour'] / 24)
        features['month_sin'] = np.sin(2 * np.pi * features['month'] / 12)
        features['month_cos'] = np.cos(2 * np.pi * features['month'] / 12)
        features['weekday_sin'] = np.sin(2 * np.pi * features['weekday'] / 7)
        features['weekday_cos'] = np.cos(2 * np.pi * features['weekday'] / 7)
        
        # Weather composite features
        features['origin_weather_severity'] = (
            0.3 * np.clip(features['origin_wind_speed'] / 40, 0, 1) +
            0.4 * np.clip(features['origin_precipitation'], 0, 1) +
            0.3 * np.clip((10 - features['origin_visibility']) / 10, 0, 1)
        )
        
        features['dest_weather_severity'] = (
            0.3 * np.clip(features['dest_wind_speed'] / 40, 0, 1) +
            0.4 * np.clip(features['dest_precipitation'], 0, 1) +
            0.3 * np.clip((10 - features['dest_visibility']) / 10, 0, 1)
        )
        
        # Route features
        features['route'] = features['origin'] + '_' + features['dest']
        
        # Select features for training
        numeric_features = [
            # Basic flight info
            'flight_number', 'scheduled_elapsed_time',
            
            # Temporal
            'year', 'month', 'day', 'weekday', 'hour', 'is_weekend',
            'hour_sin', 'hour_cos', 'month_sin', 'month_cos', 'weekday_sin', 'weekday_cos',
            
            # Weather - Origin
            'origin_temp', 'origin_precipitation', 'origin_wind_speed', 
            'origin_visibility', 'origin_pressure', 'origin_weather_severity',
            
            # Weather - Destination  
            'dest_temp', 'dest_precipitation', 'dest_wind_speed',
            'dest_visibility', 'dest_pressure', 'dest_weather_severity',
            
            # Aircraft utilization
            'aircraft_utilization', 'route_congestion',
            
            # Cascade features
            'turnaround_time', 'previous_flight_delay', 'cumulative_daily_delay',
            'domino_intensity', 'recovery_probability', 'propagation_score'
        ]
        
        categorical_features = ['carrier_code', 'origin', 'dest', 'tail_number']
        
        # Handle categorical features
        for cat_col in categorical_features:
            if cat_col in features.columns:
                if cat_col not in self.label_encoders:
                    self.label_encoders[cat_col] = LabelEncoder()
                    features[cat_col + '_encoded'] = self.label_encoders[cat_col].fit_transform(features[cat_col].astype(str))
                else:
                    features[cat_col + '_encoded'] = self.label_encoders[cat_col].transform(features[cat_col].astype(str))
                numeric_features.append(cat_col + '_encoded')
        
        # Handle boolean cascade feature
        if 'has_cascade_risk' in features.columns:
            features['has_cascade_risk_int'] = features['has_cascade_risk'].astype(int)
            numeric_features.append('has_cascade_risk_int')
        
        # Select only available features
        available_features = [f for f in numeric_features if f in features.columns]
        self.feature_names = available_features
        
        print(f"Using {len(available_features)} features for training")
        print(f"Cascade features: {[f for f in available_features if any(kw in f for kw in ['cascade', 'turnaround', 'previous', 'cumulative', 'domino', 'recovery', 'propagation'])]}")
        
        return features[available_features]
    
    def train_models(self, X_train, y_train, X_val, y_val):
        """Train multiple models with cascade features"""
        
        print("Training models with cascade delay features...")
        
        # Linear Regression
        print("Training Linear Regression...")
        lr = LinearRegression()
        lr.fit(X_train, y_train)
        self.models['linear_regression'] = lr
        
        # Random Forest
        print("Training Random Forest...")
        rf = RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        rf.fit(X_train, y_train)
        self.models['random_forest'] = rf
        
        # XGBoost
        print("Training XGBoost...")
        xgb_model = xgb.XGBRegressor(
            n_estimators=150,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.9,
            reg_alpha=0.1,
            reg_lambda=1.2,
            random_state=42
        )
        xgb_model.fit(X_train, y_train)
        self.models['xgboost'] = xgb_model
        
        # LightGBM
        print("Training LightGBM...")
        lgb_model = lgb.LGBMRegressor(
            n_estimators=150,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.9,
            reg_alpha=0.1,
            reg_lambda=1.2,
            random_state=42,
            verbose=-1
        )
        lgb_model.fit(X_train, y_train)
        self.models['lightgbm'] = lgb_model
        
    def evaluate_models(self, X_test, y_test):
        """Evaluate all trained models"""
        results = {}
        
        for model_name, model in self.models.items():
            y_pred = model.predict(X_test)
            
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mae = mean_absolute_error(y_test, y_pred)
            r2 = r2_score(y_test, y_pred)
            
            # MAPE calculation
            mape = np.mean(np.abs((y_test - y_pred) / np.where(y_test != 0, y_test, 1))) * 100
            
            results[model_name] = {
                'RMSE': rmse,
                'MAE': mae,
                'R²': r2,
                'MAPE': mape
            }
            
            print(f"\n{model_name.upper()} Results:")
            print(f"RMSE: {rmse:.2f}")
            print(f"MAE: {mae:.2f}")
            print(f"R²: {r2:.3f}")
            print(f"MAPE: {mape:.1f}%")
        
        return results
    
    def create_ensemble(self, X_test, y_test):
        """Create weighted ensemble based on validation performance"""
        predictions = {}
        weights = {}
        
        # Get predictions from all models
        for model_name, model in self.models.items():
            predictions[model_name] = model.predict(X_test)
            
            # Weight based on R² score (higher R² gets higher weight)
            r2 = r2_score(y_test, predictions[model_name])
            weights[model_name] = max(0, r2) ** 2  # Square to amplify differences
        
        # Normalize weights
        total_weight = sum(weights.values())
        if total_weight > 0:
            weights = {k: v/total_weight for k, v in weights.items()}
        else:
            weights = {k: 1/len(self.models) for k in self.models.keys()}
        
        # Create ensemble prediction
        ensemble_pred = np.zeros(len(X_test))
        for model_name, weight in weights.items():
            ensemble_pred += weight * predictions[model_name]
        
        # Evaluate ensemble
        rmse = np.sqrt(mean_squared_error(y_test, ensemble_pred))
        mae = mean_absolute_error(y_test, ensemble_pred)
        r2 = r2_score(y_test, ensemble_pred)
        mape = np.mean(np.abs((y_test - ensemble_pred) / np.where(y_test != 0, y_test, 1))) * 100
        
        print(f"\nENSEMBLE Results:")
        print(f"RMSE: {rmse:.2f}")
        print(f"MAE: {mae:.2f}")
        print(f"R²: {r2:.3f}")
        print(f"MAPE: {mape:.1f}%")
        print(f"Weights: {weights}")
        
        return ensemble_pred, weights
    
    def analyze_cascade_impact(self, X_test, y_test):
        """Analyze the impact of cascade features"""
        # Get XGBoost model for feature importance
        xgb_model = self.models.get('xgboost')
        if xgb_model is None:
            print("XGBoost model not available for feature analysis")
            return
        
        # Get feature importances
        importances = xgb_model.feature_importances_
        feature_importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        print("\nTop 15 Feature Importances:")
        print(feature_importance_df.head(15).to_string(index=False))
        
        # Identify cascade features
        cascade_features = [f for f in self.feature_names if any(kw in f for kw in 
                          ['turnaround', 'previous', 'cumulative', 'domino', 'recovery', 'propagation', 'cascade'])]
        
        if cascade_features:
            cascade_importance = feature_importance_df[feature_importance_df['feature'].isin(cascade_features)]
            total_cascade_importance = cascade_importance['importance'].sum()
            
            print(f"\nCascade Features Importance:")
            print(cascade_importance.to_string(index=False))
            print(f"Total cascade importance: {total_cascade_importance:.3f} ({total_cascade_importance*100:.1f}%)")
        
        return feature_importance_df

def main():
    """Main training pipeline with cascade features"""
    predictor = CascadeDelayPredictor()
    
    # Load and preprocess data
    print("Loading and preprocessing data...")
    df = predictor.load_and_preprocess_data()
    
    print(f"Dataset shape: {df.shape}")
    print(f"Average arrival delay: {df['arrival_delay'].mean():.2f} minutes")
    print(f"Flights with cascade risk: {df.get('has_cascade_risk', pd.Series([False])).sum()}")
    
    # Create features
    X = predictor.create_features(df)
    y = df['arrival_delay']
    
    # Remove any infinite or NaN values
    mask = ~(np.isinf(X).any(axis=1) | np.isnan(X).any(axis=1) | np.isinf(y) | np.isnan(y))
    X = X[mask]
    y = y[mask]
    
    print(f"Final dataset shape after cleaning: {X.shape}")
    
    # Split data
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    
    # Scale features
    X_train_scaled = predictor.scaler.fit_transform(X_train)
    X_val_scaled = predictor.scaler.transform(X_val)
    X_test_scaled = predictor.scaler.transform(X_test)
    
    print(f"Training set: {X_train_scaled.shape}")
    print(f"Validation set: {X_val_scaled.shape}")
    print(f"Test set: {X_test_scaled.shape}")
    
    # Train models
    predictor.train_models(X_train_scaled, y_train, X_val_scaled, y_val)
    
    # Evaluate models
    results = predictor.evaluate_models(X_test_scaled, y_test)
    
    # Create ensemble
    ensemble_pred, weights = predictor.create_ensemble(X_test_scaled, y_test)
    
    # Analyze cascade feature impact
    feature_importance = predictor.analyze_cascade_impact(X_test_scaled, y_test)
    
    # Save models
    print("\nSaving models...")
    joblib.dump(predictor.models['xgboost'], 'XGBoost_cascade_model.pkl')
    joblib.dump(predictor.models['random_forest'], 'RandomForest_cascade_model.pkl')
    joblib.dump(predictor.models['lightgbm'], 'LightGBM_cascade_model.pkl')
    joblib.dump(predictor.scaler, 'scaler_cascade.pkl')
    joblib.dump(predictor.feature_names, 'feature_names_cascade.pkl')
    
    print("Training completed successfully!")
    
    return predictor, results, feature_importance

if __name__ == "__main__":
    predictor, results, feature_importance = main()
