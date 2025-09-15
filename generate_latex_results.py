import joblib
import pandas as pd
import numpy as np

print("Loading training results...")

# Load results
try:
    results = joblib.load('models/latex_results.pkl')
    print("✅ Loaded training results successfully")
    
    # Display key results
    print(f"\n📊 DATASET STATISTICS:")
    print(f"Total flights: {results['dataset_size']:,}")
    print(f"Total features: {results['features_count']}")
    print(f"Mean delay: {results['mean_delay']:.2f} minutes") 
    print(f"On-time percentage: {results['on_time_percentage']:.1f}%")
    
    print(f"\n📋 FEATURE BREAKDOWN:")
    print(f"Temporal features: {results['temporal_features']}")
    print(f"Weather features: {results['weather_features']}")
    print(f"Flight features: {results['flight_features']}")
    print(f"Airport features: {results['airport_features']}")
    
    print(f"\n🤖 MODEL PERFORMANCE:")
    for model_name, metrics in results['model_results'].items():
        print(f"{model_name}:")
        print(f"  RMSE: {metrics['RMSE']:.2f} minutes")
        print(f"  MAE: {metrics['MAE']:.2f} minutes")
        print(f"  R²: {metrics['R²']:.3f}")
        print(f"  MAPE: {metrics['MAPE']:.1f}%")
        print(f"  Accuracy (±10min): {metrics['Accuracy (±10min)']:.1f}%")
        if 'Training Time (s)' in metrics:
            print(f"  Training time: {metrics['Training Time (s)']:.1f}s")
        print()
    
    print(f"📈 TOP 10 FEATURES (XGBoost):")
    for i, (feature, importance) in enumerate(results['top_features']):
        print(f"{i+1:2d}. {feature:<30} {importance:.3f}")
        
    # Generate LaTeX table content
    print(f"\n📝 LATEX TABLE CONTENT:")
    print("\\begin{table}[H]")
    print("\\centering")
    print("\\caption{Model Performance Comparison (Real Results)}")
    print("\\scriptsize")
    print("\\begin{tabular}{@{}lcccccc@{}}")
    print("\\toprule")
    print("\\textbf{Model} & \\textbf{RMSE} & \\textbf{MAE} & \\textbf{R²} & \\textbf{MAPE} & \\textbf{Train Time} & \\textbf{Accuracy} \\\\")
    print("\\midrule")
    
    for model_name, metrics in results['model_results'].items():
        train_time = metrics.get('Training Time (s)', 0)
        if train_time < 60:
            time_str = f"{train_time:.0f}s"
        else:
            time_str = f"{train_time/60:.1f}m"
        
        print(f"{model_name} & {metrics['RMSE']:.2f} & {metrics['MAE']:.2f} & {metrics['R²']:.3f} & {metrics['MAPE']:.1f}\\% & {time_str} & {metrics['Accuracy (±10min)']:.1f}\\% \\\\")
    
    print("\\bottomrule")
    print("\\end{tabular}")
    print("\\end{table}")
    
except Exception as e:
    print(f"❌ Error loading results: {e}")
    print("Running basic analysis from dataset...")
    
    # Fallback analysis
    df = pd.read_csv('data/flight_delay_data.csv')
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Mean arrival delay: {df['arrival_delay'].mean():.2f} minutes")
    print(f"On-time percentage: {(df['arrival_delay'] <= 0).mean()*100:.1f}%")
