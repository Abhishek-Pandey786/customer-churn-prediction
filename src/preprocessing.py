"""
Data preprocessing utilities for customer churn prediction project.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
from typing import List, Dict, Tuple, Optional, Union, Any
from pathlib import Path


class DataPreprocessor:
    """
    A comprehensive data preprocessing class for customer churn prediction.
    """
    
    def __init__(self, 
                 numerical_features: List[str] = None,
                 categorical_features: List[str] = None,
                 high_cardinality_threshold: int = 10):
        """
        Initialize the preprocessor with feature specifications.
        
        Args:
            numerical_features: List of numerical feature names
            categorical_features: List of categorical feature names
            high_cardinality_threshold: Threshold for switching from OneHot to Label encoding
        """
        self.numerical_features = numerical_features or []
        self.categorical_features = categorical_features or []
        self.high_cardinality_threshold = high_cardinality_threshold
        
        # Initialize transformers
        self.preprocessor = None
        self.feature_names_out = []
        self.is_fitted = False
        
        # Store encoders for high cardinality features
        self.label_encoders = {}
        self.high_cardinality_features = []
        self.low_cardinality_features = []
    
    def _identify_feature_types(self, X: pd.DataFrame) -> None:
        """
        Automatically identify numerical and categorical features if not provided.
        
        Args:
            X: Input DataFrame
        """
        if not self.numerical_features:
            self.numerical_features = X.select_dtypes(include=[np.number]).columns.tolist()
        
        if not self.categorical_features:
            self.categorical_features = X.select_dtypes(include=['object']).columns.tolist()
    
    def _split_categorical_by_cardinality(self, X: pd.DataFrame) -> None:
        """
        Split categorical features based on cardinality.
        
        Args:
            X: Input DataFrame
        """
        self.low_cardinality_features = []
        self.high_cardinality_features = []
        
        for feature in self.categorical_features:
            if feature in X.columns:
                unique_count = X[feature].nunique()
                if unique_count <= self.high_cardinality_threshold:
                    self.low_cardinality_features.append(feature)
                else:
                    self.high_cardinality_features.append(feature)
    
    def _create_preprocessor(self, X: pd.DataFrame) -> None:
        """
        Create the preprocessing pipeline.
        
        Args:
            X: Input DataFrame for fitting
        """
        # Split categorical features by cardinality
        self._split_categorical_by_cardinality(X)
        
        # Create transformers list
        transformers = []
        
        # Numerical features transformer
        if self.numerical_features:
            numerical_transformer = Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler())
            ])
            transformers.append(('num', numerical_transformer, self.numerical_features))
        
        # Low cardinality categorical features (OneHot encoding)
        if self.low_cardinality_features:
            categorical_transformer = Pipeline([
                ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
                ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
            ])
            transformers.append(('cat_low', categorical_transformer, self.low_cardinality_features))
        
        # Create the column transformer
        self.preprocessor = ColumnTransformer(
            transformers=transformers,
            remainder='drop'
        )
    
    def _handle_high_cardinality_features(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Handle high cardinality categorical features with Label Encoding.
        
        Args:
            X: Input DataFrame
            fit: Whether to fit the encoders
            
        Returns:
            DataFrame with encoded high cardinality features
        """
        X_copy = X.copy()
        
        for feature in self.high_cardinality_features:
            if feature in X_copy.columns:
                # Handle missing values
                X_copy[feature] = X_copy[feature].fillna('missing')
                
                if fit:
                    # Fit and transform
                    encoder = LabelEncoder()
                    X_copy[feature] = encoder.fit_transform(X_copy[feature].astype(str))
                    self.label_encoders[feature] = encoder
                else:
                    # Transform only
                    if feature in self.label_encoders:
                        encoder = self.label_encoders[feature]
                        # Handle unknown categories
                        known_categories = encoder.classes_
                        X_copy[feature] = X_copy[feature].astype(str)
                        unknown_mask = ~X_copy[feature].isin(known_categories)
                        X_copy.loc[unknown_mask, feature] = known_categories[0]  # Use first category for unknown
                        X_copy[feature] = encoder.transform(X_copy[feature])
        
        return X_copy
    
    def _generate_feature_names(self, X: pd.DataFrame) -> None:
        """
        Generate feature names after preprocessing.
        
        Args:
            X: Input DataFrame
        """
        feature_names = []
        
        # Numerical features (keep original names)
        feature_names.extend(self.numerical_features)
        
        # Low cardinality categorical features (OneHot encoded names)
        if hasattr(self.preprocessor, 'named_transformers_') and 'cat_low' in self.preprocessor.named_transformers_:
            onehot_encoder = self.preprocessor.named_transformers_['cat_low']['onehot']
            for i, feature in enumerate(self.low_cardinality_features):
                if hasattr(onehot_encoder, 'categories_'):
                    categories = onehot_encoder.categories_[i][1:]  # Skip first category (dropped)
                    feature_names.extend([f"{feature}_{cat}" for cat in categories])
        
        # High cardinality features (keep original names)
        feature_names.extend(self.high_cardinality_features)
        
        self.feature_names_out = feature_names
    
    def fit_transform(self, X: pd.DataFrame, y: pd.Series = None) -> np.ndarray:
        """
        Fit the preprocessor and transform the data.
        
        Args:
            X: Input features DataFrame
            y: Target variable (optional)
            
        Returns:
            Transformed features array
        """
        # Identify feature types if not provided
        self._identify_feature_types(X)
        
        # Handle high cardinality features first
        X_processed = self._handle_high_cardinality_features(X, fit=True)
        
        # Create and fit the main preprocessor
        self._create_preprocessor(X_processed)
        
        # Transform using the main preprocessor
        X_transformed_main = self.preprocessor.fit_transform(X_processed)
        
        # Combine with high cardinality features
        if self.high_cardinality_features:
            high_card_data = X_processed[self.high_cardinality_features].values
            X_transformed = np.column_stack([X_transformed_main, high_card_data])
        else:
            X_transformed = X_transformed_main
        
        # Generate feature names
        self._generate_feature_names(X)
        
        self.is_fitted = True
        return X_transformed
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Transform new data using fitted preprocessor.
        
        Args:
            X: Input features DataFrame
            
        Returns:
            Transformed features array
            
        Raises:
            ValueError: If preprocessor is not fitted
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transform. Call fit_transform first.")
        
        # Handle high cardinality features
        X_processed = self._handle_high_cardinality_features(X, fit=False)
        
        # Transform using the main preprocessor
        X_transformed_main = self.preprocessor.transform(X_processed)
        
        # Combine with high cardinality features
        if self.high_cardinality_features:
            high_card_data = X_processed[self.high_cardinality_features].values
            X_transformed = np.column_stack([X_transformed_main, high_card_data])
        else:
            X_transformed = X_transformed_main
        
        return X_transformed
    
    def get_feature_names_out(self) -> List[str]:
        """
        Get feature names after preprocessing.
        
        Returns:
            List of feature names
            
        Raises:
            ValueError: If preprocessor is not fitted
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before getting feature names.")
        
        return self.feature_names_out
    
    def save(self, filepath: Union[str, Path]) -> None:
        """
        Save the fitted preprocessor to disk.
        
        Args:
            filepath: Path to save the preprocessor
            
        Raises:
            ValueError: If preprocessor is not fitted
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before saving.")
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Save the entire preprocessor object
        joblib.dump(self, filepath)
        print(f"Preprocessor saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: Union[str, Path]) -> 'DataPreprocessor':
        """
        Load a fitted preprocessor from disk.
        
        Args:
            filepath: Path to the saved preprocessor
            
        Returns:
            Loaded DataPreprocessor instance
            
        Raises:
            FileNotFoundError: If file doesn't exist
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"Preprocessor file not found: {filepath}")
        
        preprocessor = joblib.load(filepath)
        print(f"Preprocessor loaded from {filepath}")
        return preprocessor


def split_data(X: pd.DataFrame, 
               y: pd.Series, 
               test_size: float = 0.2, 
               random_state: int = 42,
               stratify: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data into train and test sets with stratification.
    
    Args:
        X: Features DataFrame
        y: Target Series
        test_size: Proportion of data for testing
        random_state: Random seed for reproducibility
        stratify: Whether to stratify the split based on target variable
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    stratify_param = y if stratify else None
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_param
    )
    
    print(f"Data split completed:")
    print(f"  Training set: {len(X_train)} samples")
    print(f"  Test set: {len(X_test)} samples")
    
    if stratify:
        print(f"  Train target distribution: {y_train.value_counts(normalize=True).to_dict()}")
        print(f"  Test target distribution: {y_test.value_counts(normalize=True).to_dict()}")
    
    return X_train, X_test, y_train, y_test


def preprocess_churn_data(X: pd.DataFrame, 
                         y: pd.Series = None,
                         test_size: float = 0.2,
                         random_state: int = 42) -> Dict[str, Any]:
    """
    Complete preprocessing pipeline for churn data.
    
    Args:
        X: Features DataFrame
        y: Target Series (optional, if provided will split data)
        test_size: Test set size for splitting
        random_state: Random seed
        
    Returns:
        Dictionary containing processed data and preprocessor
    """
    # Define feature types for churn data
    numerical_features = ['tenure', 'MonthlyCharges', 'TotalCharges', 'SeniorCitizen']
    categorical_features = ['gender', 'Partner', 'Dependents', 'PhoneService', 
                           'InternetService', 'Contract', 'PaymentMethod']
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor(
        numerical_features=numerical_features,
        categorical_features=categorical_features,
        high_cardinality_threshold=10
    )
    
    result = {'preprocessor': preprocessor}
    
    if y is not None:
        # Split data first
        X_train, X_test, y_train, y_test = split_data(X, y, test_size, random_state)
        
        # Fit preprocessor on training data
        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)
        
        result.update({
            'X_train': X_train_processed,
            'X_test': X_test_processed,
            'y_train': y_train,
            'y_test': y_test,
            'feature_names': preprocessor.get_feature_names_out()
        })
    else:
        # Just fit and transform all data
        X_processed = preprocessor.fit_transform(X)
        result.update({
            'X_processed': X_processed,
            'feature_names': preprocessor.get_feature_names_out()
        })
    
    return result