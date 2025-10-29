"""
Unit tests for data preprocessing functionality.
"""

import unittest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add src directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    from preprocessing import DataPreprocessor
except ImportError as e:
    print(f"Warning: Could not import preprocessing module: {e}")
    DataPreprocessor = None


class TestDataPreprocessor(unittest.TestCase):
    """Test cases for DataPreprocessor class."""

    def setUp(self):
        """Set up test fixtures."""
        self.sample_data = self._create_sample_data()

    def _create_sample_data(self):
        """Create sample data for testing."""
        np.random.seed(42)
        n_samples = 100
        
        data = {
            'numeric_feature1': np.random.randn(n_samples),
            'numeric_feature2': np.random.uniform(0, 100, n_samples),
            'categorical_low_card': np.random.choice(['A', 'B', 'C'], n_samples),
            'categorical_high_card': [f'cat_{i}' for i in np.random.randint(0, 50, n_samples)],
            'binary_feature': np.random.choice(['Yes', 'No'], n_samples),
            'target': np.random.choice([0, 1], n_samples)
        }
        
        return pd.DataFrame(data)

    def test_preprocessor_initialization(self):
        """Test preprocessor initialization."""
        if DataPreprocessor is None:
            self.skipTest("DataPreprocessor not available")
        
        preprocessor = DataPreprocessor()
        self.assertIsNotNone(preprocessor)

    def test_fit_transform_basic(self):
        """Test basic fit_transform functionality."""
        if DataPreprocessor is None:
            self.skipTest("DataPreprocessor not available")
        
        preprocessor = DataPreprocessor()
        X = self.sample_data.drop('target', axis=1)
        
        X_transformed = preprocessor.fit_transform(X)
        
        # Check basic properties
        self.assertIsInstance(X_transformed, pd.DataFrame)
        self.assertEqual(len(X_transformed), len(X))
        self.assertGreaterEqual(len(X_transformed.columns), len(X.columns))

    def test_fit_transform_preserves_numeric_features(self):
        """Test that numeric features are preserved (scaled)."""
        if DataPreprocessor is None:
            self.skipTest("DataPreprocessor not available")
        
        preprocessor = DataPreprocessor()
        X = self.sample_data[['numeric_feature1', 'numeric_feature2']].copy()
        
        X_transformed = preprocessor.fit_transform(X)
        
        # Should have same number of numeric columns
        self.assertEqual(len(X_transformed.columns), 2)
        
        # Values should be scaled (mean ~0, std ~1)
        for col in X_transformed.columns:
            self.assertAlmostEqual(X_transformed[col].mean(), 0, places=1)
            self.assertAlmostEqual(X_transformed[col].std(), 1, places=1)

    def test_categorical_encoding(self):
        """Test categorical feature encoding."""
        if DataPreprocessor is None:
            self.skipTest("DataPreprocessor not available")
        
        preprocessor = DataPreprocessor()
        X = self.sample_data[['categorical_low_card', 'binary_feature']].copy()
        
        X_transformed = preprocessor.fit_transform(X)
        
        # Should have more columns after encoding
        self.assertGreater(len(X_transformed.columns), len(X.columns))
        
        # All values should be numeric
        for col in X_transformed.columns:
            self.assertTrue(pd.api.types.is_numeric_dtype(X_transformed[col]))

    def test_transform_after_fit(self):
        """Test transform method after fitting."""
        if DataPreprocessor is None:
            self.skipTest("DataPreprocessor not available")
        
        preprocessor = DataPreprocessor()
        X_train = self.sample_data.drop('target', axis=1).iloc[:80]
        X_test = self.sample_data.drop('target', axis=1).iloc[80:]
        
        # Fit on training data
        preprocessor.fit(X_train)
        
        # Transform both training and test data
        X_train_transformed = preprocessor.transform(X_train)
        X_test_transformed = preprocessor.transform(X_test)
        
        # Should have same number of columns
        self.assertEqual(len(X_train_transformed.columns), len(X_test_transformed.columns))
        
        # Column names should be identical
        self.assertListEqual(
            list(X_train_transformed.columns), 
            list(X_test_transformed.columns)
        )

    def test_handle_missing_values(self):
        """Test handling of missing values."""
        if DataPreprocessor is None:
            self.skipTest("DataPreprocessor not available")
        
        # Create data with missing values
        X = self.sample_data.drop('target', axis=1).copy()
        X.loc[0:5, 'numeric_feature1'] = np.nan
        X.loc[0:3, 'categorical_low_card'] = np.nan
        
        preprocessor = DataPreprocessor()
        X_transformed = preprocessor.fit_transform(X)
        
        # Should not have any missing values after transformation
        self.assertEqual(X_transformed.isnull().sum().sum(), 0)

    def test_consistent_output_dtypes(self):
        """Test that output has consistent data types."""
        if DataPreprocessor is None:
            self.skipTest("DataPreprocessor not available")
        
        preprocessor = DataPreprocessor()
        X = self.sample_data.drop('target', axis=1)
        
        X_transformed = preprocessor.fit_transform(X)
        
        # All columns should be numeric
        for col in X_transformed.columns:
            self.assertTrue(
                pd.api.types.is_numeric_dtype(X_transformed[col]),
                f"Column {col} is not numeric: {X_transformed[col].dtype}"
            )

    def test_save_load_functionality(self):
        """Test save and load functionality."""
        if DataPreprocessor is None:
            self.skipTest("DataPreprocessor not available")
        
        import tempfile
        import os
        
        preprocessor = DataPreprocessor()
        X = self.sample_data.drop('target', axis=1)
        
        # Fit the preprocessor
        X_transformed_original = preprocessor.fit_transform(X)
        
        # Save to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.joblib') as tmp_file:
            temp_path = tmp_file.name
        
        try:
            # Save
            preprocessor.save(temp_path)
            
            # Load into new preprocessor
            new_preprocessor = DataPreprocessor()
            new_preprocessor.load(temp_path)
            
            # Transform with loaded preprocessor
            X_transformed_loaded = new_preprocessor.transform(X)
            
            # Results should be identical
            pd.testing.assert_frame_equal(
                X_transformed_original, 
                X_transformed_loaded,
                check_dtype=False
            )
            
        finally:
            # Clean up
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_empty_dataframe_handling(self):
        """Test handling of empty DataFrames."""
        if DataPreprocessor is None:
            self.skipTest("DataPreprocessor not available")
        
        preprocessor = DataPreprocessor()
        empty_df = pd.DataFrame()
        
        # Should handle empty DataFrame gracefully
        try:
            result = preprocessor.fit_transform(empty_df)
            self.assertIsInstance(result, pd.DataFrame)
            self.assertEqual(len(result), 0)
        except Exception as e:
            # If it raises an exception, it should be informative
            self.assertIn("empty", str(e).lower())

    def test_single_column_handling(self):
        """Test handling of single column DataFrames."""
        if DataPreprocessor is None:
            self.skipTest("DataPreprocessor not available")
        
        preprocessor = DataPreprocessor()
        single_col_df = self.sample_data[['numeric_feature1']].copy()
        
        result = preprocessor.fit_transform(single_col_df)
        
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(len(result), len(single_col_df))
        self.assertGreaterEqual(len(result.columns), 1)

    def test_deterministic_behavior(self):
        """Test that preprocessing is deterministic."""
        if DataPreprocessor is None:
            self.skipTest("DataPreprocessor not available")
        
        X = self.sample_data.drop('target', axis=1)
        
        # Run preprocessing twice
        preprocessor1 = DataPreprocessor()
        result1 = preprocessor1.fit_transform(X)
        
        preprocessor2 = DataPreprocessor()
        result2 = preprocessor2.fit_transform(X)
        
        # Results should be identical
        pd.testing.assert_frame_equal(result1, result2, check_dtype=False)


if __name__ == '__main__':
    unittest.main()