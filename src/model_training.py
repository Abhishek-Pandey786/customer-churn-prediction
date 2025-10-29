"""
Model training utilities for customer churn prediction project.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional, Union
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Scikit-learn imports
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    f1_score, recall_score, precision_score, accuracy_score,
    roc_curve, precision_recall_curve
)
from sklearn.utils.class_weight import compute_class_weight

# XGBoost and LightGBM
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not available. Install with: pip install xgboost")

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False
    print("Warning: LightGBM not available. Install with: pip install lightgbm")


def train_baseline_models(X_train: Union[pd.DataFrame, np.ndarray], 
                         y_train: pd.Series,
                         cv_folds: int = 5) -> Dict[str, Dict[str, float]]:
    """
    Train and compare baseline models using cross-validation.
    
    Args:
        X_train: Training features
        y_train: Training target
        cv_folds: Number of cross-validation folds
        
    Returns:
        Dictionary with model performance results
    """
    print("Training baseline models...")
    
    # Calculate class weights for imbalanced data
    classes = np.unique(y_train)
    class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes, class_weights))
    print(f"Class weights: {class_weight_dict}")
    
    # Define baseline models
    models = {}
    
    # Logistic Regression
    models['Logistic_Regression'] = LogisticRegression(
        random_state=42,
        class_weight='balanced',
        max_iter=1000
    )
    
    # Random Forest
    models['Random_Forest'] = RandomForestClassifier(
        random_state=42,
        class_weight='balanced',
        n_estimators=100
    )
    
    # XGBoost
    if XGBOOST_AVAILABLE:
        scale_pos_weight = class_weight_dict[0] / class_weight_dict[1] if 1 in class_weight_dict else 1.0
        models['XGBoost'] = xgb.XGBClassifier(
            random_state=42,
            scale_pos_weight=scale_pos_weight,
            eval_metric='logloss'
        )
    
    # LightGBM
    if LIGHTGBM_AVAILABLE:
        models['LightGBM'] = lgb.LGBMClassifier(
            random_state=42,
            class_weight='balanced',
            verbose=-1
        )
    
    # Cross-validation setup
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Perform cross-validation for multiple metrics
        f1_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='f1')
        recall_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='recall')
        precision_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='precision')
        roc_auc_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='roc_auc')
        accuracy_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
        
        # Store results
        results[name] = {
            'F1_mean': f1_scores.mean(),
            'F1_std': f1_scores.std(),
            'Recall_mean': recall_scores.mean(),
            'Recall_std': recall_scores.std(),
            'Precision_mean': precision_scores.mean(),
            'Precision_std': precision_scores.std(),
            'ROC_AUC_mean': roc_auc_scores.mean(),
            'ROC_AUC_std': roc_auc_scores.std(),
            'Accuracy_mean': accuracy_scores.mean(),
            'Accuracy_std': accuracy_scores.std()
        }
        
        print(f"  F1 Score: {f1_scores.mean():.4f} (+/- {f1_scores.std() * 2:.4f})")
        print(f"  ROC AUC: {roc_auc_scores.mean():.4f} (+/- {roc_auc_scores.std() * 2:.4f})")
        print(f"  Recall: {recall_scores.mean():.4f} (+/- {recall_scores.std() * 2:.4f})")
    
    # Find best model based on F1 score
    best_model_name = max(results.keys(), key=lambda x: results[x]['F1_mean'])
    print(f"\nBest baseline model: {best_model_name} with F1 score: {results[best_model_name]['F1_mean']:.4f}")
    
    return results


def get_hyperparameter_grids() -> Dict[str, Dict[str, List]]:
    """
    Get predefined hyperparameter grids for each model type.
    
    Returns:
        Dictionary with parameter grids for each model
    """
    param_grids = {}
    
    # Logistic Regression
    param_grids['Logistic_Regression'] = {
        'C': [0.01, 0.1, 1, 10, 100],
        'penalty': ['l1', 'l2'],
        'solver': ['liblinear', 'saga']
    }
    
    # Random Forest
    param_grids['Random_Forest'] = {
        'n_estimators': [50, 100, 200],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    # XGBoost
    if XGBOOST_AVAILABLE:
        param_grids['XGBoost'] = {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 6, 9],
            'learning_rate': [0.01, 0.1, 0.2],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0]
        }
    
    # LightGBM
    if LIGHTGBM_AVAILABLE:
        param_grids['LightGBM'] = {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 6, 9],
            'learning_rate': [0.01, 0.1, 0.2],
            'num_leaves': [31, 62, 93],
            'subsample': [0.8, 0.9, 1.0]
        }
    
    return param_grids


def hyperparameter_tuning(model_name: str,
                         param_grid: Optional[Dict[str, List]] = None,
                         X_train: Union[pd.DataFrame, np.ndarray] = None,
                         y_train: pd.Series = None,
                         cv_folds: int = 5,
                         scoring: str = 'f1',
                         n_jobs: int = -1) -> Tuple[Any, Dict[str, Any], float]:
    """
    Perform hyperparameter tuning using GridSearchCV.
    
    Args:
        model_name: Name of the model to tune
        param_grid: Parameter grid for tuning (if None, uses predefined grid)
        X_train: Training features
        y_train: Training target
        cv_folds: Number of cross-validation folds
        scoring: Scoring metric for evaluation
        n_jobs: Number of parallel jobs
        
    Returns:
        Tuple of (best_model, best_params, best_score)
    """
    print(f"Performing hyperparameter tuning for {model_name}...")
    
    # Calculate class weights
    classes = np.unique(y_train)
    class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes, class_weights))
    
    # Get base model
    if model_name == 'Logistic_Regression':
        base_model = LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)
    elif model_name == 'Random_Forest':
        base_model = RandomForestClassifier(random_state=42, class_weight='balanced')
    elif model_name == 'XGBoost' and XGBOOST_AVAILABLE:
        scale_pos_weight = class_weight_dict[0] / class_weight_dict[1] if 1 in class_weight_dict else 1.0
        base_model = xgb.XGBClassifier(random_state=42, scale_pos_weight=scale_pos_weight, eval_metric='logloss')
    elif model_name == 'LightGBM' and LIGHTGBM_AVAILABLE:
        base_model = lgb.LGBMClassifier(random_state=42, class_weight='balanced', verbose=-1)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    
    # Get parameter grid
    if param_grid is None:
        param_grids = get_hyperparameter_grids()
        if model_name not in param_grids:
            raise ValueError(f"No predefined parameter grid for {model_name}")
        param_grid = param_grids[model_name]
    
    # Setup cross-validation
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    
    # Perform grid search
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=n_jobs,
        verbose=1,
        return_train_score=True
    )
    
    grid_search.fit(X_train, y_train)
    
    # Get results
    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    best_score = grid_search.best_score_
    
    print(f"Best parameters for {model_name}: {best_params}")
    print(f"Best CV score: {best_score:.4f}")
    
    return best_model, best_params, best_score


def train_final_model(model_name: str,
                     best_params: Dict[str, Any],
                     X_train: Union[pd.DataFrame, np.ndarray],
                     y_train: pd.Series) -> Any:
    """
    Train the final model with best parameters on full training data.
    
    Args:
        model_name: Name of the model type
        best_params: Best hyperparameters
        X_train: Full training features
        y_train: Full training target
        
    Returns:
        Trained model
    """
    print(f"Training final {model_name} model with best parameters...")
    
    # Calculate class weights
    classes = np.unique(y_train)
    class_weights = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weight_dict = dict(zip(classes, class_weights))
    
    # Create model with best parameters
    if model_name == 'Logistic_Regression':
        model = LogisticRegression(
            random_state=42,
            class_weight='balanced',
            max_iter=1000,
            **best_params
        )
    elif model_name == 'Random_Forest':
        model = RandomForestClassifier(
            random_state=42,
            class_weight='balanced',
            **best_params
        )
    elif model_name == 'XGBoost' and XGBOOST_AVAILABLE:
        scale_pos_weight = class_weight_dict[0] / class_weight_dict[1] if 1 in class_weight_dict else 1.0
        model = xgb.XGBClassifier(
            random_state=42,
            scale_pos_weight=scale_pos_weight,
            eval_metric='logloss',
            **best_params
        )
    elif model_name == 'LightGBM' and LIGHTGBM_AVAILABLE:
        model = lgb.LGBMClassifier(
            random_state=42,
            class_weight='balanced',
            verbose=-1,
            **best_params
        )
    else:
        raise ValueError(f"Unsupported model type: {model_name}")
    
    # Train the model
    model.fit(X_train, y_train)
    
    print("Final model training completed!")
    return model


def save_model(model: Any, 
               preprocessor: Any = None,
               feature_engineer: Any = None,
               filepath: Union[str, Path] = None,
               model_name: str = "churn_model") -> str:
    """
    Save model and associated components together.
    
    Args:
        model: Trained model to save
        preprocessor: Data preprocessor (optional)
        feature_engineer: Feature engineer (optional)
        filepath: Path to save the model (if None, creates default path)
        model_name: Name for the model file
        
    Returns:
        Path where the model was saved
    """
    if filepath is None:
        # Create models directory if it doesn't exist
        models_dir = Path("models")
        models_dir.mkdir(exist_ok=True)
        filepath = models_dir / f"{model_name}.joblib"
    else:
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
    
    # Create model package
    model_package = {
        'model': model,
        'preprocessor': preprocessor,
        'feature_engineer': feature_engineer,
        'model_type': type(model).__name__,
        'timestamp': pd.Timestamp.now(),
    }
    
    # Add model-specific information
    if hasattr(model, 'feature_importances_'):
        model_package['feature_importances'] = model.feature_importances_
    
    if hasattr(model, 'coef_'):
        model_package['coefficients'] = model.coef_
    
    # Save the package
    joblib.dump(model_package, filepath)
    
    print(f"Model saved to: {filepath}")
    print(f"Package includes: model, preprocessor={preprocessor is not None}, feature_engineer={feature_engineer is not None}")
    
    return str(filepath)


def load_model(filepath: Union[str, Path]) -> Dict[str, Any]:
    """
    Load a saved model package.
    
    Args:
        filepath: Path to the saved model
        
    Returns:
        Dictionary containing model and associated components
    """
    filepath = Path(filepath)
    
    if not filepath.exists():
        raise FileNotFoundError(f"Model file not found: {filepath}")
    
    model_package = joblib.load(filepath)
    
    print(f"Model loaded from: {filepath}")
    print(f"Model type: {model_package.get('model_type', 'Unknown')}")
    print(f"Saved on: {model_package.get('timestamp', 'Unknown')}")
    
    return model_package


def get_model_comparison_df(results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """
    Get a DataFrame comparing model results.
    
    Args:
        results: Results dictionary from train_baseline_models
        
    Returns:
        DataFrame with model comparison results
    """
    comparison_df = pd.DataFrame(results).T
    
    # Round values for better display
    numeric_cols = comparison_df.select_dtypes(include=[np.number]).columns
    comparison_df[numeric_cols] = comparison_df[numeric_cols].round(4)
    
    # Sort by F1 score (descending)
    comparison_df = comparison_df.sort_values('F1_mean', ascending=False)
    
    return comparison_df


def quick_model_comparison(X_train: Union[pd.DataFrame, np.ndarray], 
                          y_train: pd.Series,
                          cv_folds: int = 5) -> pd.DataFrame:
    """
    Quick comparison of all baseline models.
    
    Args:
        X_train: Training features
        y_train: Training target
        cv_folds: Number of cross-validation folds
        
    Returns:
        DataFrame with model comparison results
    """
    results = train_baseline_models(X_train, y_train, cv_folds=cv_folds)
    return get_model_comparison_df(results)


def train_and_tune_model(model_name: str,
                        X_train: Union[pd.DataFrame, np.ndarray],
                        y_train: pd.Series,
                        param_grid: Optional[Dict[str, List]] = None,
                        cv_folds: int = 5,
                        scoring: str = 'f1') -> Tuple[Any, Dict[str, Any], float]:
    """
    Complete pipeline to train and tune a specific model.
    
    Args:
        model_name: Name of the model to train and tune
        X_train: Training features
        y_train: Training target
        param_grid: Parameter grid for tuning
        cv_folds: Number of cross-validation folds
        scoring: Scoring metric for evaluation
        
    Returns:
        Tuple of (best_model, best_params, best_score)
    """
    # Train baseline models first to compare
    baseline_results = train_baseline_models(X_train, y_train, cv_folds=cv_folds)
    
    # Tune the specified model
    best_model, best_params, best_score = hyperparameter_tuning(
        model_name=model_name,
        param_grid=param_grid,
        X_train=X_train,
        y_train=y_train,
        cv_folds=cv_folds,
        scoring=scoring
    )
    
    # Train final model
    final_model = train_final_model(model_name, best_params, X_train, y_train)
    
    return final_model, best_params, best_score