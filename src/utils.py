"""
Utility functions for customer churn prediction project.

This module provides general-purpose utility functions used across the project.
"""

import pandas as pd
import numpy as np
import logging
import json
from pathlib import Path
from typing import Dict, List, Any, Union, Optional, Tuple
import warnings
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SimplePreprocessor:
    """Simple preprocessor for the dashboard that can be imported."""
    
    def __init__(self, feature_names=None):
        self.feature_names = feature_names or ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']
        
    def transform(self, data):
        """Simple preprocessing that extracts numeric features."""
        # Convert input to DataFrame if it's not already
        if not isinstance(data, pd.DataFrame):
            if isinstance(data, dict):
                data = pd.DataFrame([data])  # Wrap dict in list for single row
            else:
                data = pd.DataFrame(data)
        
        # Get first row if multiple rows
        if len(data) > 0:
            row = data.iloc[0]
            
            # Get numeric values with defaults
            tenure = float(row.get('tenure', 24))
            monthly_charges = float(row.get('MonthlyCharges', 65))
            total_charges = float(row.get('TotalCharges', 1560))
            senior_citizen = float(row.get('SeniorCitizen', 0))
            
            # Create feature vector matching our model's training
            features = [tenure, monthly_charges, total_charges, senior_citizen]
        else:
            # Default values if no data
            features = [24.0, 65.0, 1560.0, 0.0]
        
        # Pad with zeros to match expected feature count
        while len(features) < len(self.feature_names):
            features.append(0.0)
        
        # Return as 2D array (sklearn expects this)
        return np.array([features[:len(self.feature_names)]])
    
    def get_feature_names_out(self, input_features=None):
        """Return feature names after transformation."""
        return np.array(self.feature_names)


def setup_logging(
    level: str = 'INFO',
    log_file: Optional[str] = None,
    format_string: Optional[str] = None
) -> None:
    """
    Set up logging configuration.
    
    Args:
        level: Logging level ('DEBUG', 'INFO', 'WARNING', 'ERROR')
        log_file: Path to log file (if None, log to console only)
        format_string: Custom format string for log messages
    """
    if format_string is None:
        format_string = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    
    # Configure logging
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format=format_string,
        handlers=handlers,
        force=True
    )
    
    logger.info(f"Logging configured with level: {level}")


def suppress_warnings(categories: Optional[List[str]] = None) -> None:
    """
    Suppress specific warning categories.
    
    Args:
        categories: List of warning categories to suppress
                   (if None, suppress common warnings)
    """
    if categories is None:
        categories = ['FutureWarning', 'DeprecationWarning', 'UserWarning']
    
    for category in categories:
        if hasattr(warnings, category):
            warnings.filterwarnings('ignore', category=getattr(warnings, category))
    
    logger.info(f"Suppressed warnings: {categories}")


def set_random_seeds(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    np.random.seed(seed)
    
    # Set seeds for other libraries if available
    try:
        import random
        random.seed(seed)
    except ImportError:
        pass
    
    # TensorFlow seeding (optional dependency)
    try:
        tf = __import__('tensorflow')
        tf.random.set_seed(seed)
    except ImportError:
        pass
    
    # PyTorch seeding (optional dependency)
    try:
        torch = __import__('torch')
        torch.manual_seed(seed)
    except ImportError:
        pass
    
    logger.info(f"Random seeds set to {seed}")


def save_config(config: Dict[str, Any], file_path: Union[str, Path]) -> None:
    """
    Save configuration dictionary to JSON file.
    
    Args:
        config: Configuration dictionary
        file_path: Path to save the configuration
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(file_path, 'w') as f:
        json.dump(config, f, indent=4, default=str)
    
    logger.info(f"Configuration saved to {file_path}")


def load_config(file_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Load configuration from JSON file.
    
    Args:
        file_path: Path to configuration file
    
    Returns:
        Configuration dictionary
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    
    with open(file_path, 'r') as f:
        config = json.load(f)
    
    logger.info(f"Configuration loaded from {file_path}")
    return config


def create_project_structure(base_path: Union[str, Path]) -> None:
    """
    Create standard project directory structure.
    
    Args:
        base_path: Base path for the project
    """
    base_path = Path(base_path)
    
    directories = [
        'data/raw',
        'data/processed',
        'notebooks',
        'src',
        'models',
        'results',
        'tests',
        'configs'
    ]
    
    for directory in directories:
        dir_path = base_path / directory
        dir_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {dir_path}")


def get_memory_usage(data: pd.DataFrame) -> Dict[str, Any]:
    """
    Get memory usage information for a DataFrame.
    
    Args:
        data: Input DataFrame
    
    Returns:
        Dictionary with memory usage information
    """
    memory_info = {
        'total_memory_mb': data.memory_usage(deep=True).sum() / 1024**2,
        'memory_per_column': data.memory_usage(deep=True).to_dict(),
        'dtypes': data.dtypes.to_dict(),
        'shape': data.shape
    }
    
    return memory_info


def optimize_memory_usage(data: pd.DataFrame) -> pd.DataFrame:
    """
    Optimize memory usage of a DataFrame by downcasting numeric types.
    
    Args:
        data: Input DataFrame
    
    Returns:
        DataFrame with optimized memory usage
    """
    data_optimized = data.copy()
    
    # Optimize numeric columns
    for col in data_optimized.select_dtypes(include=['int']).columns:
        col_min = data_optimized[col].min()
        col_max = data_optimized[col].max()
        
        if col_min >= np.iinfo(np.int8).min and col_max <= np.iinfo(np.int8).max:
            data_optimized[col] = data_optimized[col].astype(np.int8)
        elif col_min >= np.iinfo(np.int16).min and col_max <= np.iinfo(np.int16).max:
            data_optimized[col] = data_optimized[col].astype(np.int16)
        elif col_min >= np.iinfo(np.int32).min and col_max <= np.iinfo(np.int32).max:
            data_optimized[col] = data_optimized[col].astype(np.int32)
    
    for col in data_optimized.select_dtypes(include=['float']).columns:
        col_min = data_optimized[col].min()
        col_max = data_optimized[col].max()
        
        if col_min >= np.finfo(np.float32).min and col_max <= np.finfo(np.float32).max:
            data_optimized[col] = data_optimized[col].astype(np.float32)
    
    # Convert object columns to category if appropriate
    for col in data_optimized.select_dtypes(include=['object']).columns:
        num_unique_values = data_optimized[col].nunique()
        num_total_values = len(data_optimized[col])
        
        if num_unique_values / num_total_values < 0.5:  # Less than 50% unique values
            data_optimized[col] = data_optimized[col].astype('category')
    
    logger.info("Memory usage optimized")
    return data_optimized


def calculate_data_quality_score(data: pd.DataFrame) -> Dict[str, float]:
    """
    Calculate data quality metrics.
    
    Args:
        data: Input DataFrame
    
    Returns:
        Dictionary with data quality scores
    """
    total_cells = data.shape[0] * data.shape[1]
    
    quality_metrics = {
        'completeness': 1 - (data.isnull().sum().sum() / total_cells),
        'uniqueness': data.drop_duplicates().shape[0] / data.shape[0],
        'consistency': 1 - (data.dtypes == 'object').sum() / len(data.columns)  # Simplified metric
    }
    
    # Overall quality score (weighted average)
    quality_metrics['overall_score'] = (
        0.4 * quality_metrics['completeness'] +
        0.3 * quality_metrics['uniqueness'] +
        0.3 * quality_metrics['consistency']
    )
    
    return quality_metrics


def generate_data_profile(data: pd.DataFrame) -> Dict[str, Any]:
    """
    Generate a comprehensive data profile.
    
    Args:
        data: Input DataFrame
    
    Returns:
        Dictionary with data profile information
    """
    profile = {
        'basic_info': {
            'shape': data.shape,
            'columns': list(data.columns),
            'dtypes': data.dtypes.to_dict(),
            'memory_usage_mb': data.memory_usage(deep=True).sum() / 1024**2
        },
        'missing_values': {
            'total_missing': data.isnull().sum().sum(),
            'missing_percentage': (data.isnull().sum().sum() / (data.shape[0] * data.shape[1])) * 100,
            'missing_by_column': data.isnull().sum().to_dict()
        },
        'duplicates': {
            'duplicate_rows': data.duplicated().sum(),
            'duplicate_percentage': (data.duplicated().sum() / data.shape[0]) * 100
        },
        'numeric_summary': data.describe().to_dict() if len(data.select_dtypes(include=[np.number]).columns) > 0 else {},
        'categorical_summary': {
            col: {
                'unique_values': data[col].nunique(),
                'most_frequent': data[col].mode().iloc[0] if not data[col].mode().empty else None,
                'frequency': data[col].value_counts().iloc[0] if not data[col].empty else 0
            }
            for col in data.select_dtypes(include=['object', 'category']).columns
        },
        'quality_score': calculate_data_quality_score(data)
    }
    
    return profile


def plot_data_distribution(
    data: pd.DataFrame,
    columns: Optional[List[str]] = None,
    figsize: Tuple[int, int] = (15, 10),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot distribution of data columns.
    
    Args:
        data: Input DataFrame
        columns: Columns to plot (if None, plot all numeric columns)
        figsize: Figure size
        save_path: Path to save the plot
    
    Returns:
        Matplotlib figure
    """
    if columns is None:
        columns = data.select_dtypes(include=[np.number]).columns.tolist()
    
    n_cols = min(3, len(columns))
    n_rows = (len(columns) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_rows == 1:
        axes = [axes] if n_cols == 1 else axes
    else:
        axes = axes.flatten()
    
    for i, col in enumerate(columns):
        if i < len(axes):
            data[col].hist(bins=30, ax=axes[i], alpha=0.7)
            axes[i].set_title(f'Distribution of {col}')
            axes[i].set_xlabel(col)
            axes[i].set_ylabel('Frequency')
    
    # Hide unused subplots
    for i in range(len(columns), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def create_correlation_heatmap(
    data: pd.DataFrame,
    figsize: Tuple[int, int] = (12, 10),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Create correlation heatmap for numeric columns.
    
    Args:
        data: Input DataFrame
        figsize: Figure size
        save_path: Path to save the plot
    
    Returns:
        Matplotlib figure
    """
    numeric_data = data.select_dtypes(include=[np.number])
    
    if numeric_data.empty:
        logger.warning("No numeric columns found for correlation analysis")
        return plt.figure()
    
    correlation_matrix = numeric_data.corr()
    
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap='coolwarm',
        center=0,
        square=True,
        ax=ax,
        fmt='.2f'
    )
    
    ax.set_title('Correlation Heatmap')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def validate_data_types(
    data: pd.DataFrame,
    expected_types: Dict[str, str]
) -> Dict[str, bool]:
    """
    Validate that columns have expected data types.
    
    Args:
        data: Input DataFrame
        expected_types: Dictionary mapping column names to expected types
    
    Returns:
        Dictionary indicating which columns have correct types
    """
    validation_results = {}
    
    for col, expected_type in expected_types.items():
        if col not in data.columns:
            validation_results[col] = False
            logger.warning(f"Column '{col}' not found in data")
            continue
        
        actual_type = str(data[col].dtype)
        
        # Simple type matching (can be extended)
        if expected_type in ['int', 'integer'] and 'int' in actual_type:
            validation_results[col] = True
        elif expected_type in ['float', 'numeric'] and ('float' in actual_type or 'int' in actual_type):
            validation_results[col] = True
        elif expected_type in ['str', 'string', 'object'] and actual_type == 'object':
            validation_results[col] = True
        elif expected_type == 'datetime' and 'datetime' in actual_type:
            validation_results[col] = True
        else:
            validation_results[col] = False
            logger.warning(f"Column '{col}' has type '{actual_type}', expected '{expected_type}'")
    
    return validation_results


def create_train_test_split_info(
    train_size: int,
    test_size: int,
    target_distribution: Dict[str, int]
) -> Dict[str, Any]:
    """
    Create information about train-test split.
    
    Args:
        train_size: Size of training set
        test_size: Size of test set
        target_distribution: Distribution of target classes
    
    Returns:
        Dictionary with split information
    """
    total_size = train_size + test_size
    
    split_info = {
        'total_samples': total_size,
        'train_samples': train_size,
        'test_samples': test_size,
        'train_percentage': (train_size / total_size) * 100,
        'test_percentage': (test_size / total_size) * 100,
        'target_distribution': target_distribution,
        'split_date': datetime.now().isoformat()
    }
    
    return split_info


def timer(func):
    """
    Decorator to time function execution.
    
    Args:
        func: Function to time
    
    Returns:
        Decorated function
    """
    def wrapper(*args, **kwargs):
        start_time = datetime.now()
        result = func(*args, **kwargs)
        end_time = datetime.now()
        execution_time = end_time - start_time
        
        logger.info(f"Function '{func.__name__}' executed in {execution_time.total_seconds():.2f} seconds")
        return result
    
    return wrapper


def format_bytes(bytes_value: int) -> str:
    """
    Format bytes to human readable format.
    
    Args:
        bytes_value: Number of bytes
    
    Returns:
        Formatted string
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_value < 1024.0:
            return f"{bytes_value:.2f} {unit}"
        bytes_value /= 1024.0
    return f"{bytes_value:.2f} PB"


def get_system_info() -> Dict[str, Any]:
    """
    Get system information for reproducibility.
    
    Returns:
        Dictionary with system information
    """
    import platform
    import sys
    
    system_info = {
        'python_version': sys.version,
        'platform': platform.platform(),
        'processor': platform.processor(),
        'architecture': platform.architecture(),
        'timestamp': datetime.now().isoformat()
    }
    
    # Get package versions if available
    try:
        import pandas
        system_info['pandas_version'] = pandas.__version__
    except ImportError:
        pass
    
    try:
        import numpy
        system_info['numpy_version'] = numpy.__version__
    except ImportError:
        pass
    
    try:
        import sklearn
        system_info['sklearn_version'] = sklearn.__version__
    except ImportError:
        pass
    
    return system_info