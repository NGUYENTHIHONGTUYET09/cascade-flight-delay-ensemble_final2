"""
Cascade Delay Feature Engineering
Author: Nguyen Thi Hong Tuyet
Description: Implementation of domino effect features for flight delay prediction
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class CascadeDelayFeatures:
    """
    Engineering cascade delay features to capture domino effects in airline operations
    """
    
    def __init__(self):
        self.aircraft_history = {}
        self.route_patterns = {}
    
    def calculate_turnaround_time(self, df):
        """Calculate turnaround time between consecutive flights for same aircraft"""
        df_sorted = df.sort_values(['tail_number', 'scheduled_departure'])
        
        turnaround_times = []
        previous_flight_delays = []
        cumulative_delays = []
        
        for aircraft in df_sorted['tail_number'].unique():
            aircraft_flights = df_sorted[df_sorted['tail_number'] == aircraft].copy()
            aircraft_flights = aircraft_flights.sort_values('scheduled_departure')
            
            prev_arrival = None
            daily_delay = 0
            
            for idx, flight in aircraft_flights.iterrows():
                if prev_arrival is not None:
                    # Calculate turnaround time
                    current_departure = pd.to_datetime(flight['scheduled_departure'])
                    turnaround = (current_departure - prev_arrival).total_seconds() / 60
                    turnaround_times.append(max(0, turnaround))
                    
                    # Previous flight delay
                    prev_delay = aircraft_flights.iloc[aircraft_flights.index.get_loc(idx) - 1]['arrival_delay']
                    previous_flight_delays.append(prev_delay if pd.notna(prev_delay) else 0)
                    
                    # Cumulative daily delay
                    if (current_departure.date() == prev_arrival.date()):
                        daily_delay += max(0, prev_delay if pd.notna(prev_delay) else 0)
                    else:
                        daily_delay = 0
                    cumulative_delays.append(daily_delay)
                else:
                    turnaround_times.append(180)  # Default 3 hours for first flight
                    previous_flight_delays.append(0)
                    cumulative_delays.append(0)
                    daily_delay = 0
                
                # Update for next iteration
                actual_arrival = pd.to_datetime(flight['scheduled_arrival'])
                if pd.notna(flight.get('arrival_delay')):
                    actual_arrival += timedelta(minutes=flight['arrival_delay'])
                prev_arrival = actual_arrival
        
        return turnaround_times, previous_flight_delays, cumulative_delays
    
    def calculate_domino_intensity(self, prev_delay, turnaround_time, cumulative_delay, scheduled_time):
        """Calculate domino effect intensity"""
        if turnaround_time <= 0:
            return 0
        
        buffer_time = 30  # Standard 30-minute buffer
        intensity = (max(0, prev_delay) / (turnaround_time + buffer_time)) * \
                   (1 + cumulative_delay / max(60, scheduled_time))
        
        return min(intensity, 2.0)  # Cap at 2.0 for stability
    
    def calculate_recovery_probability(self, prev_delay, flight_duration, weather_severity=0.3):
        """Calculate probability of recovery during flight"""
        if prev_delay <= 0:
            return 1.0
        
        # Recovery capacity based on flight duration
        recovery_capacity = min(flight_duration * 0.1, 30)  # Max 30 min recovery
        weather_impact = 1 - weather_severity
        
        recovery_prob = max(0, (recovery_capacity - prev_delay * 0.5) / prev_delay) * weather_impact
        return min(recovery_prob, 1.0)
    
    def calculate_propagation_score(self, aircraft_utilization, route_congestion, time_of_day):
        """Calculate delay propagation likelihood"""
        # High utilization increases propagation
        util_factor = min(aircraft_utilization / 10, 1.0)  # Normalize to 0-1
        
        # Peak hours increase propagation
        peak_hours = [7, 8, 9, 17, 18, 19, 20]
        peak_factor = 1.5 if time_of_day in peak_hours else 1.0
        
        # Route congestion impact
        congestion_factor = min(route_congestion, 2.0)
        
        propagation = util_factor * peak_factor * congestion_factor * 0.33
        return min(propagation, 1.0)
    
    def engineer_cascade_features(self, df):
        """Main function to engineer all cascade delay features"""
        print("Engineering cascade delay features...")
        
        # Ensure required columns exist
        required_cols = ['tail_number', 'scheduled_departure', 'scheduled_arrival', 
                        'departure_delay', 'arrival_delay']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"Warning: Missing columns {missing_cols}. Creating with default values.")
            for col in missing_cols:
                df[col] = 0
        
        # Calculate basic cascade features
        turnaround_times, prev_delays, cumulative_delays = self.calculate_turnaround_time(df)
        
        # Add to dataframe
        df['turnaround_time'] = turnaround_times
        df['previous_flight_delay'] = prev_delays
        df['cumulative_daily_delay'] = cumulative_delays
        
        # Calculate scheduled flight duration
        df['scheduled_duration'] = (
            pd.to_datetime(df['scheduled_arrival']) - 
            pd.to_datetime(df['scheduled_departure'])
        ).dt.total_seconds() / 60
        
        # Calculate aircraft utilization (flights per day)
        daily_flights = df.groupby(['tail_number', df['scheduled_departure'].str[:10]]).size()
        aircraft_utilization = daily_flights.groupby('tail_number').mean()
        df['aircraft_utilization'] = df['tail_number'].map(aircraft_utilization).fillna(6)
        
        # Route congestion (flights per route per day)
        df['route'] = df['origin'] + '-' + df['dest']
        route_congestion = df.groupby(['route', df['scheduled_departure'].str[:10]]).size()
        route_congestion_avg = route_congestion.groupby('route').mean()
        df['route_congestion'] = df['route'].map(route_congestion_avg).fillna(20)
        
        # Time of day
        df['departure_hour'] = pd.to_datetime(df['scheduled_departure']).dt.hour
        
        # Calculate advanced cascade features
        df['domino_intensity'] = df.apply(lambda row: self.calculate_domino_intensity(
            row['previous_flight_delay'], 
            row['turnaround_time'],
            row['cumulative_daily_delay'],
            row['scheduled_duration']
        ), axis=1)
        
        df['recovery_probability'] = df.apply(lambda row: self.calculate_recovery_probability(
            row['previous_flight_delay'],
            row['scheduled_duration']
        ), axis=1)
        
        df['propagation_score'] = df.apply(lambda row: self.calculate_propagation_score(
            row['aircraft_utilization'],
            row['route_congestion'] / 50,  # Normalize
            row['departure_hour']
        ), axis=1)
        
        # Cascade risk categories
        df['cascade_risk'] = pd.cut(df['domino_intensity'], 
                                  bins=[0, 0.2, 0.5, 1.0, 2.0], 
                                  labels=['Low', 'Medium', 'High', 'Critical'])
        
        # Binary cascade indicator
        df['has_cascade_risk'] = (df['previous_flight_delay'] > 15) & (df['turnaround_time'] < 90)
        
        print(f"Cascade features engineered for {len(df)} flights")
        print(f"Aircraft with cascade risk: {df['has_cascade_risk'].sum()} ({df['has_cascade_risk'].mean()*100:.1f}%)")
        
        return df
    
    def get_cascade_feature_names(self):
        """Return list of cascade feature names"""
        return [
            'turnaround_time',
            'previous_flight_delay', 
            'cumulative_daily_delay',
            'domino_intensity',
            'recovery_probability',
            'propagation_score',
            'has_cascade_risk'
        ]

def main():
    """Test cascade feature engineering"""
    # Create sample data
    np.random.seed(42)
    n_flights = 1000
    
    # Sample aircraft tail numbers
    aircraft_list = [f'N{i:03d}AA' for i in range(1, 51)]
    
    sample_data = {
        'tail_number': np.random.choice(aircraft_list, n_flights),
        'origin': np.random.choice(['SEA', 'LAX', 'SFO', 'DEN', 'ANC'], n_flights),
        'dest': np.random.choice(['SEA', 'LAX', 'SFO', 'DEN', 'ANC'], n_flights),
        'scheduled_departure': pd.date_range('2024-01-01 06:00', periods=n_flights, freq='1H'),
        'scheduled_arrival': pd.date_range('2024-01-01 08:00', periods=n_flights, freq='1H'),
        'departure_delay': np.random.normal(5, 15, n_flights),
        'arrival_delay': np.random.normal(3, 12, n_flights)
    }
    
    df = pd.DataFrame(sample_data)
    df['scheduled_departure'] = df['scheduled_departure'].astype(str)
    df['scheduled_arrival'] = df['scheduled_arrival'].astype(str)
    
    # Engineer cascade features
    cascade_engineer = CascadeDelayFeatures()
    df_with_cascade = cascade_engineer.engineer_cascade_features(df)
    
    # Display results
    print("\nCascade Feature Summary:")
    cascade_features = cascade_engineer.get_cascade_feature_names()
    for feature in cascade_features:
        if feature in df_with_cascade.columns:
            if df_with_cascade[feature].dtype in ['float64', 'int64']:
                print(f"{feature}: Mean={df_with_cascade[feature].mean():.2f}, "
                      f"Std={df_with_cascade[feature].std():.2f}")
            else:
                print(f"{feature}: {df_with_cascade[feature].value_counts().to_dict()}")
    
    print(f"\nTotal features: {len(cascade_features)}")
    return df_with_cascade

if __name__ == "__main__":
    result_df = main()
