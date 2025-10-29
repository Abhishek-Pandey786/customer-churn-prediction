"""
Unit tests for data loading functionality.
"""

import unittest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add src directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    from data_loading import load_sample_data, split_features_target, basic_data_info
except ImportError as e:
    print(f"Warning: Could not import data_loading module: {e}")
    load_sample_data = None
    split_features_target = None
    basic_data_info = None


class TestDataLoading(unittest.TestCase):
    """Test cases for data loading functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.sample_size = 100
        self.random_state = 42

    def test_load_sample_data_basic(self):
        """Test basic data loading functionality."""
        if load_sample_data is None:
            self.skipTest("data_loading module not available")
        
        df = load_sample_data(n_samples=self.sample_size, random_state=self.random_state)
        
        # Check basic properties
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), self.sample_size)
        self.assertGreater(len(df.columns), 10)  # Should have multiple columns
        
    def test_load_sample_data_required_columns(self):
        """Test that required columns are present."""
        if load_sample_data is None:
            self.skipTest("data_loading module not available")
        
        df = load_sample_data(n_samples=self.sample_size, random_state=self.random_state)
        
        required_columns = [
            'customerID', 'gender', 'tenure', 'MonthlyCharges', 
            'TotalCharges', 'Churn', 'Contract'
        ]
        
        for col in required_columns:
            self.assertIn(col, df.columns, f"Required column '{col}' missing")

    def test_load_sample_data_data_types(self):
        """Test that data types are appropriate."""
        if load_sample_data is None:
            self.skipTest("data_loading module not available")
        
        df = load_sample_data(n_samples=self.sample_size, random_state=self.random_state)
        
        # Check data types
        self.assertTrue(pd.api.types.is_numeric_dtype(df['tenure']))
        self.assertTrue(pd.api.types.is_numeric_dtype(df['MonthlyCharges']))
        self.assertTrue(pd.api.types.is_numeric_dtype(df['TotalCharges']))
        self.assertTrue(pd.api.types.is_object_dtype(df['customerID']))
        self.assertIn(df['Churn'].dtype, [object, 'category'])

    def test_load_sample_data_churn_distribution(self):
        """Test that churn distribution is reasonable."""
        if load_sample_data is None:
            self.skipTest("data_loading module not available")
        
        df = load_sample_data(n_samples=1000, random_state=self.random_state)
        churn_rate = (df['Churn'] == 'Yes').mean()
        
        # Churn rate should be between 15% and 40% (reasonable range)
        self.assertGreaterEqual(churn_rate, 0.15)
        self.assertLessEqual(churn_rate, 0.40)

    def test_load_sample_data_no_missing_critical_fields(self):
        """Test that critical fields have no missing values."""
        if load_sample_data is None:
            self.skipTest("data_loading module not available")
        
        df = load_sample_data(n_samples=self.sample_size, random_state=self.random_state)
        
        critical_fields = ['customerID', 'tenure', 'MonthlyCharges', 'Churn']
        for field in critical_fields:
            if field in df.columns:
                self.assertEqual(df[field].isnull().sum(), 0, 
                               f"Critical field '{field}' has missing values")

    def test_split_features_target(self):
        """Test feature and target splitting."""
        if split_features_target is None:
            self.skipTest("data_loading module not available")
        
        df = load_sample_data(n_samples=self.sample_size, random_state=self.random_state)
        X, y = split_features_target(df)
        
        # Check basic properties
        self.assertIsInstance(X, pd.DataFrame)
        self.assertIsInstance(y, pd.Series)
        self.assertEqual(len(X), len(y))
        self.assertEqual(len(X), self.sample_size)
        
        # Target should not be in features
        self.assertNotIn('Churn', X.columns)
        
        # Target should be binary encoded
        unique_values = sorted(y.unique())
        self.assertEqual(len(unique_values), 2)
        self.assertIn(0, unique_values)
        self.assertIn(1, unique_values)

    def test_basic_data_info(self):
        """Test basic data info function."""
        if basic_data_info is None:
            self.skipTest("data_loading module not available")
        
        df = load_sample_data(n_samples=self.sample_size, random_state=self.random_state)
        
        # Should run without errors (function prints info)
        try:
            basic_data_info(df)
        except Exception as e:
            self.fail(f"basic_data_info raised an exception: {e}")

    def test_reproducibility(self):
        """Test that results are reproducible with same random state."""
        if load_sample_data is None:
            self.skipTest("data_loading module not available")
        
        df1 = load_sample_data(n_samples=self.sample_size, random_state=42)
        df2 = load_sample_data(n_samples=self.sample_size, random_state=42)
        
        # DataFrames should be identical
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_sample_sizes(self):
        """Test loading different sample sizes."""
        if load_sample_data is None:
            self.skipTest("data_loading module not available")
        
        sizes_to_test = [10, 50, 500]
        
        for size in sizes_to_test:
            df = load_sample_data(n_samples=size, random_state=self.random_state)
            self.assertEqual(len(df), size)
            self.assertGreater(len(df.columns), 5)  # Should have multiple columns


if __name__ == '__main__':
    unittest.main()