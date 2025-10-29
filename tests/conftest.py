"""
Test configuration and shared fixtures for the customer churn prediction tests.
"""

import pytest
import numpy as np
import pandas as pd
import sys
from pathlib import Path

# Add src directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

@pytest.fixture
def sample_raw_data():
    """Create sample raw customer data for testing."""
    np.random.seed(42)
    n_samples = 100
    
    data = {
        'customerID': [f'CUST_{i:04d}' for i in range(n_samples)],
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'SeniorCitizen': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
        'Partner': np.random.choice(['Yes', 'No'], n_samples),
        'Dependents': np.random.choice(['Yes', 'No'], n_samples),
        'tenure': np.random.randint(1, 73, n_samples),
        'PhoneService': np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1]),
        'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], n_samples),
        'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples),
        'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples),
        'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples),
        'PaymentMethod': np.random.choice([
            'Electronic check', 'Mailed check', 'Bank transfer (automatic)', 
            'Credit card (automatic)'
        ], n_samples),
        'MonthlyCharges': np.random.uniform(18.0, 118.0, n_samples),
        'TotalCharges': np.random.uniform(18.0, 8500.0, n_samples),
        'Churn': np.random.choice(['Yes', 'No'], n_samples, p=[0.27, 0.73])
    }
    
    return pd.DataFrame(data)

@pytest.fixture
def sample_processed_data():
    """Create sample processed data for testing."""
    np.random.seed(42)
    n_samples = 100
    n_features = 15
    
    # Create numeric features
    X = pd.DataFrame(
        np.random.randn(n_samples, n_features),
        columns=[f'feature_{i}' for i in range(n_features)]
    )
    
    # Add some categorical features that would be encoded
    X['gender_Male'] = np.random.choice([0, 1], n_samples)
    X['Contract_Month-to-month'] = np.random.choice([0, 1], n_samples)
    X['Contract_One year'] = np.random.choice([0, 1], n_samples)
    X['tenure'] = np.random.randint(1, 73, n_samples)
    X['MonthlyCharges'] = np.random.uniform(18.0, 118.0, n_samples)
    X['TotalCharges'] = np.random.uniform(18.0, 8500.0, n_samples)
    
    y = pd.Series(np.random.choice([0, 1], n_samples, p=[0.73, 0.27]), name='Churn')
    
    return X, y

@pytest.fixture
def sample_model():
    """Create a simple trained model for testing."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import make_classification
    
    # Create synthetic data
    X, y = make_classification(n_samples=100, n_features=10, n_classes=2, random_state=42)
    
    # Train a simple model
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X, y)
    
    return model, X, y

@pytest.fixture
def temp_model_path(tmp_path):
    """Create a temporary path for saving/loading models."""
    return tmp_path / "test_model.joblib"