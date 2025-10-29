"""
Data loading utilities for customer churn prediction project.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Union, Dict, Any, Tuple
from sklearn.datasets import make_classification


def load_sample_data(num_samples: int = 5000, n_samples: int = None, random_state: int = 42) -> pd.DataFrame:
    """
    Generate a realistic customer churn dataset using sklearn.datasets.make_classification.
    
    Args:
        num_samples: Number of samples to generate (default: 5000)
        n_samples: Alternative parameter name for num_samples (for backward compatibility)
        random_state: Random seed for reproducibility (default: 42)
    
    Returns:
        pandas.DataFrame: Synthetic customer churn dataset with realistic features
    """
    # Use n_samples if provided (for test compatibility)
    if n_samples is not None:
        num_samples = n_samples
        
    # Set random seed for reproducibility
    np.random.seed(random_state)
    
    # Generate base classification data
    X, y = make_classification(
        n_samples=num_samples,
        n_features=10,
        n_informative=8,
        n_redundant=2,
        n_clusters_per_class=1,
        weights=[0.73, 0.27],  # 27% churn rate
        random_state=random_state
    )
    
    # Create realistic feature transformations
    df = pd.DataFrame()
    
    # Customer ID
    df['CustomerID'] = range(1, num_samples + 1)
    
    # Tenure (months) - longer tenure = less likely to churn
    df['tenure'] = np.random.exponential(scale=24, size=num_samples).astype(int)
    df['tenure'] = np.clip(df['tenure'], 1, 72)
    
    # Monthly Charges - higher charges may increase churn
    df['MonthlyCharges'] = np.random.normal(65, 25, num_samples)
    df['MonthlyCharges'] = np.clip(df['MonthlyCharges'], 18.25, 118.75)
    df['MonthlyCharges'] = np.round(df['MonthlyCharges'], 2)
    
    # Total Charges - based on tenure and monthly charges with some noise
    df['TotalCharges'] = df['tenure'] * df['MonthlyCharges'] + np.random.normal(0, 200, num_samples)
    df['TotalCharges'] = np.maximum(df['TotalCharges'], df['MonthlyCharges'])
    df['TotalCharges'] = np.round(df['TotalCharges'], 2)
    
    # Contract type - month-to-month has higher churn
    df['Contract'] = np.random.choice(['Month-to-month', 'One year', 'Two year'], 
                                     size=num_samples, 
                                     p=[0.55, 0.27, 0.18])
    
    # Internet Service
    df['InternetService'] = np.random.choice(['DSL', 'Fiber optic', 'No'], 
                                           size=num_samples, 
                                           p=[0.34, 0.44, 0.22])
    
    # Payment Method - electronic check has higher churn
    df['PaymentMethod'] = np.random.choice(['Electronic check', 'Mailed check', 
                                          'Bank transfer (automatic)', 'Credit card (automatic)'], 
                                         size=num_samples, 
                                         p=[0.34, 0.23, 0.22, 0.21])
    
    # Gender
    df['gender'] = np.random.choice(['Male', 'Female'], size=num_samples)
    
    # Senior Citizen
    df['SeniorCitizen'] = np.random.choice([0, 1], size=num_samples, p=[0.84, 0.16])
    
    # Partner and Dependents
    df['Partner'] = np.random.choice(['Yes', 'No'], size=num_samples, p=[0.52, 0.48])
    df['Dependents'] = np.random.choice(['Yes', 'No'], size=num_samples, p=[0.30, 0.70])
    
    # Phone Service
    df['PhoneService'] = np.random.choice(['Yes', 'No'], size=num_samples, p=[0.90, 0.10])
    
    # Target variable
    df['Churn'] = np.where(y == 1, 'Yes', 'No')
    
    # Apply business logic adjustments to make churn more realistic
    # Customers with longer tenure are less likely to churn
    long_tenure_mask = df['tenure'] > 50
    df.loc[long_tenure_mask & (df['Churn'] == 'Yes'), 'Churn'] = np.random.choice(
        ['Yes', 'No'], size=sum(long_tenure_mask & (df['Churn'] == 'Yes')), p=[0.1, 0.9])
    
    # Month-to-month contracts are more likely to churn
    mtm_mask = df['Contract'] == 'Month-to-month'
    df.loc[mtm_mask & (df['Churn'] == 'No'), 'Churn'] = np.random.choice(
        ['Yes', 'No'], size=sum(mtm_mask & (df['Churn'] == 'No')), p=[0.4, 0.6])
    
    return df


def load_raw_data(file_path: Union[str, Path]) -> pd.DataFrame:
    """
    Load data from a CSV file with proper error handling.
    
    Args:
        file_path: Path to the CSV file
    
    Returns:
        pandas.DataFrame: Loaded data
        
    Raises:
        FileNotFoundError: If the file doesn't exist
        Exception: If there's an error loading the data
    """
    try:
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        data = pd.read_csv(file_path)
        print(f"Successfully loaded {len(data)} rows and {len(data.columns)} columns from {file_path}")
        
        return data
    
    except FileNotFoundError:
        raise
    except Exception as e:
        raise Exception(f"Error loading data from {file_path}: {str(e)}")


def basic_data_info(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Return basic information about the dataset.
    
    Args:
        df: Input DataFrame
    
    Returns:
        dict: Dictionary containing basic dataset information
    """
    info = {
        'shape': df.shape,
        'dtypes': df.dtypes.to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'missing_percentage': (df.isnull().sum() / len(df) * 100).to_dict(),
        'duplicate_rows': df.duplicated().sum(),
        'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2
    }
    
    return info


def split_features_target(df: pd.DataFrame, target_col: str = 'Churn') -> Tuple[pd.DataFrame, pd.Series]:
    """
    Separate features and target variable.
    
    Args:
        df: Input DataFrame
        target_col: Name of the target column (default: 'Churn')
    
    Returns:
        Tuple[pd.DataFrame, pd.Series]: Features and target variable
        
    Raises:
        ValueError: If target column is not found in DataFrame
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame. Available columns: {list(df.columns)}")
    
    features = df.drop(columns=[target_col])
    target = df[target_col]
    
    return features, target