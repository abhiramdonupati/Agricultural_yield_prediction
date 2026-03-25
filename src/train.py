import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingRegressor
from xgboost import XGBRegressor
import joblib

def create_synthetic_data(data_path):
    print(f"Data file not found at {data_path}. Generating synthetic Indian crop yield data...")
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    np.random.seed(42)
    n_samples = 1500
    states = ['Maharashtra', 'Punjab', 'Uttar Pradesh', 'Karnataka', 'Gujarat','Telangana','Andhrapradesh','Tamil Nadu']
    crops = ['Rice', 'Wheat', 'Sugarcane', 'Cotton', 'Maize']
    seasons = ['Kharif', 'Rabi', 'Whole Year']
    data = {
        'State_Name': np.random.choice(states, n_samples),
        'Crop_Type': np.random.choice(crops, n_samples),
        'Season': np.random.choice(seasons, n_samples),
        'Rainfall_mm': np.random.normal(800, 200, n_samples),
        'Temperature_C': np.random.normal(25, 5, n_samples),
        'Soil_pH': np.random.normal(6.5, 0.5, n_samples),
        'Fertilizer_Usage_kg_per_ha': np.random.normal(150, 40, n_samples)
    }
    df = pd.DataFrame(data)
    
    # Calculate synthetic yield based on features
    # Base yield
    yield_base = {'Rice': 3.0, 'Wheat': 2.5, 'Sugarcane': 40.0, 'Cotton': 1.5, 'Maize': 2.0}
    df['Yield_tons_per_ha'] = df['Crop_Type'].map(yield_base)
    
    # Add noise and feature effects
    df['Yield_tons_per_ha'] += (df['Rainfall_mm'] - 800) * 0.001
    df['Yield_tons_per_ha'] += (df['Temperature_C'] - 25) * -0.05
    df['Yield_tons_per_ha'] += (df['Fertilizer_Usage_kg_per_ha'] - 150) * 0.01
    df['Yield_tons_per_ha'] += np.random.normal(0, 0.2, n_samples)
    
    # Ensure no negative yield
    df['Yield_tons_per_ha'] = df['Yield_tons_per_ha'].clip(lower=0.1)
    
    df.to_csv(data_path, index=False)
    print(f"Synthetic data saved to {data_path}")
    return df

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, '..', 'data', 'crop_yield.csv')
    
    if not os.path.exists(data_path):
        df = create_synthetic_data(data_path)
    else:
        try:
            df = pd.read_csv(data_path)
            print(f"Loaded existing dataset from {data_path}")
        except Exception as e:
            print(f"Failed to read user data: {e}. Falling back to synthetic.")
            df = create_synthetic_data(data_path.replace('.csv', '_synth.csv'))
            
    # Normalize target column name if needed from standard Kaggle datasets
    # Usually real Kaggle data has 'Production', and 'Area', let's enforce a generic target structure 
    # for simplicity if it's the synthetic set, otherwise fail gracefully with instructions.
    
    if 'Yield_tons_per_ha' in df.columns:
        target_col = 'Yield_tons_per_ha'
    elif 'Yield' in df.columns:
        target_col = 'Yield'
    elif 'Production' in df.columns and 'Area' in df.columns:
        df['Yield_tons_per_ha'] = df['Production'] / df['Area']
        df.dropna(subset=['Yield_tons_per_ha'], inplace=True)
        target_col = 'Yield_tons_per_ha'
        # Drop columns that directly relate to yield leak
        df = df.drop(columns=['Production', 'Area'])
    else:
        raise ValueError("Dataset does not contain a target yield column. Please ensure it has 'Yield' or ('Production' and 'Area').")
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Identify categorical and numerical columns dynamically
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns
    numerical_cols = X.select_dtypes(include=['number']).columns
    
    # Preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
        ])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models_dir = os.path.join(script_dir, '..', 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    # 1. Gradient Boosting Regressor
    gbr = Pipeline(steps=[('preprocessor', preprocessor),
                          ('model', GradientBoostingRegressor(random_state=42, n_estimators=100))])
    print("\nTraining Gradient Boosting Regressor...")
    gbr.fit(X_train, y_train)
    gb_score = gbr.score(X_test, y_test)
    print(f"Gradient Boosting R2 Score: {gb_score:.4f}")
    joblib.dump(gbr, os.path.join(models_dir, 'gradient_boosting.pkl'))
    
    # 2. XGBoost Regressor
    xgb = Pipeline(steps=[('preprocessor', preprocessor),
                          ('model', XGBRegressor(random_state=42, n_estimators=100))])
    print("\nTraining XGBoost Regressor...")
    xgb.fit(X_train, y_train)
    xgb_score = xgb.score(X_test, y_test)
    print(f"XGBoost R2 Score: {xgb_score:.4f}")
    joblib.dump(xgb, os.path.join(models_dir, 'xgboost_model.pkl'))
    
    print("\n✅ Models trained and saved successfully in the 'models/' directory.")

if __name__ == "__main__":
    main()
