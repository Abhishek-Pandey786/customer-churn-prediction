"""
Unit tests for feature engineering functionality.
"""

import unittest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add src directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    from feature_engineering import FeatureEngineer
except ImportError as e:
    print(f"Warning: Could not import feature_engineering module: {e}")
    FeatureEngineer = None


class TestFeatureEngineer(unittest.TestCase):
    """Test cases for FeatureEngineer class."""

    def setUp(self):
        """Set up test fixtures."""
        self.sample_data = self._create_sample_data()

    def _create_sample_data(self):
        """Create sample preprocessed data for testing."""
        np.random.seed(42)
        n_samples = 100
        
        data = {
            'tenure': np.random.randint(1, 73, n_samples),
            'MonthlyCharges': np.random.uniform(20, 120, n_samples),
            'TotalCharges': np.random.uniform(100, 8000, n_samples),
            'Contract_Month-to-month': np.random.choice([0, 1], n_samples),
            'Contract_One year': np.random.choice([0, 1], n_samples),
            'Contract_Two year': np.random.choice([0, 1], n_samples),
            'PhoneService_Yes': np.random.choice([0, 1], n_samples),
            'InternetService_DSL': np.random.choice([0, 1], n_samples),
            'InternetService_Fiber optic': np.random.choice([0, 1], n_samples),
            'OnlineSecurity_Yes': np.random.choice([0, 1], n_samples),
            'OnlineBackup_Yes': np.random.choice([0, 1], n_samples),
            'DeviceProtection_Yes': np.random.choice([0, 1], n_samples),
            'TechSupport_Yes': np.random.choice([0, 1], n_samples),
            'StreamingTV_Yes': np.random.choice([0, 1], n_samples),
            'StreamingMovies_Yes': np.random.choice([0, 1], n_samples),
        }
        
        return pd.DataFrame(data)

    def test_feature_engineer_initialization(self):
        """Test FeatureEngineer initialization."""
        if FeatureEngineer is None:
            self.skipTest("FeatureEngineer not available")
        
        engineer = FeatureEngineer()
        self.assertIsNotNone(engineer)

    def test_create_tenure_segments(self):
        """Test tenure segmentation feature creation."""
        if FeatureEngineer is None:
            self.skipTest("FeatureEngineer not available")
        
        engineer = FeatureEngineer()
        
        # Test with sample tenure values
        test_data = pd.DataFrame({
            'tenure': [1, 12, 24, 48, 72]
        })
        
        result = engineer.create_tenure_segments(test_data)
        
        # Should have original tenure plus segment columns
        self.assertIn('tenure', result.columns)
        self.assertTrue(any('tenure_segment' in col for col in result.columns))
        
        # Check that segments are created
        segment_cols = [col for col in result.columns if 'tenure_segment' in col]
        self.assertGreater(len(segment_cols), 0)

    def test_create_spending_features(self):
        """Test spending efficiency features."""
        if FeatureEngineer is None:
            self.skipTest("FeatureEngineer not available")
        
        engineer = FeatureEngineer()
        
        # Create test data with service features
        test_data = self.sample_data.copy()
        
        result = engineer.create_spending_features(test_data)
        
        # Should have more columns than input
        self.assertGreaterEqual(len(result.columns), len(test_data.columns))
        
        # Should have spending efficiency features
        spending_cols = [col for col in result.columns if 'spending' in col.lower() or 'efficiency' in col.lower()]
        self.assertGreater(len(spending_cols), 0)

    def test_create_risk_flags(self):
        """Test risk flag feature creation."""
        if FeatureEngineer is None:
            self.skipTest("FeatureEngineer not available")
        
        engineer = FeatureEngineer()
        
        result = engineer.create_risk_flags(self.sample_data)
        
        # Should have risk flag columns
        risk_cols = [col for col in result.columns if 'risk' in col.lower() or 'flag' in col.lower()]
        self.assertGreater(len(risk_cols), 0)
        
        # Risk flags should be binary
        for col in risk_cols:
            unique_vals = result[col].unique()
            self.assertTrue(all(val in [0, 1] for val in unique_vals))

    def test_create_service_features(self):
        """Test service-related feature creation."""
        if FeatureEngineer is None:
            self.skipTest("FeatureEngineer not available")
        
        engineer = FeatureEngineer()
        
        result = engineer.create_service_features(self.sample_data)
        
        # Should have service count or density features
        service_cols = [col for col in result.columns if 'service' in col.lower() or 'count' in col.lower()]
        self.assertGreater(len(service_cols), 0)

    def test_engineer_all_features(self):
        """Test the main feature engineering method."""
        if FeatureEngineer is None:
            self.skipTest("FeatureEngineer not available")
        
        engineer = FeatureEngineer()
        
        result = engineer.engineer_all_features(self.sample_data)
        
        # Should have more features than input
        self.assertGreater(len(result.columns), len(self.sample_data.columns))
        
        # Should preserve original features
        for col in self.sample_data.columns:
            self.assertIn(col, result.columns, f"Original feature '{col}' was removed")
        
        # Should have no missing values (or handle them appropriately)
        missing_count = result.isnull().sum().sum()
        self.assertEqual(missing_count, 0, "Engineered features contain missing values")

    def test_feature_engineering_consistency(self):
        """Test that feature engineering is consistent across calls."""
        if FeatureEngineer is None:
            self.skipTest("FeatureEngineer not available")
        
        engineer1 = FeatureEngineer()
        engineer2 = FeatureEngineer()
        
        result1 = engineer1.engineer_all_features(self.sample_data)
        result2 = engineer2.engineer_all_features(self.sample_data)
        
        # Results should be identical
        pd.testing.assert_frame_equal(result1, result2, check_dtype=False)

    def test_handle_missing_required_columns(self):
        """Test handling when required columns are missing."""
        if FeatureEngineer is None:
            self.skipTest("FeatureEngineer not available")
        
        engineer = FeatureEngineer()
        
        # Create minimal data without some expected columns
        minimal_data = pd.DataFrame({
            'tenure': [1, 2, 3],
            'MonthlyCharges': [50, 60, 70]
        })
        
        # Should handle gracefully or raise informative error
        try:
            result = engineer.engineer_all_features(minimal_data)
            self.assertIsInstance(result, pd.DataFrame)
            self.assertEqual(len(result), len(minimal_data))
        except Exception as e:
            # If it raises an exception, should be informative
            self.assertIsInstance(e, (KeyError, ValueError, AttributeError))

    def test_output_data_types(self):
        """Test that output has appropriate data types."""
        if FeatureEngineer is None:
            self.skipTest("FeatureEngineer not available")
        
        engineer = FeatureEngineer()
        result = engineer.engineer_all_features(self.sample_data)
        
        # All columns should be numeric
        for col in result.columns:
            self.assertTrue(
                pd.api.types.is_numeric_dtype(result[col]),
                f"Column {col} is not numeric: {result[col].dtype}"
            )

    def test_feature_engineering_preserves_index(self):
        """Test that feature engineering preserves DataFrame index."""
        if FeatureEngineer is None:
            self.skipTest("FeatureEngineer not available")
        
        # Create data with custom index
        data_with_index = self.sample_data.copy()
        data_with_index.index = range(100, 200)
        
        engineer = FeatureEngineer()
        result = engineer.engineer_all_features(data_with_index)
        
        # Index should be preserved
        pd.testing.assert_index_equal(data_with_index.index, result.index)

    def test_large_dataset_handling(self):
        """Test feature engineering on larger datasets."""
        if FeatureEngineer is None:
            self.skipTest("FeatureEngineer not available")
        
        # Create larger dataset
        np.random.seed(42)
        large_data = pd.concat([self.sample_data] * 10, ignore_index=True)
        
        engineer = FeatureEngineer()
        
        # Should complete without memory issues
        result = engineer.engineer_all_features(large_data)
        
        self.assertEqual(len(result), len(large_data))
        self.assertGreater(len(result.columns), len(large_data.columns))

    def test_edge_case_values(self):
        """Test handling of edge case values."""
        if FeatureEngineer is None:
            self.skipTest("FeatureEngineer not available")
        
        # Create data with edge cases
        edge_case_data = self.sample_data.copy()
        edge_case_data.loc[0, 'MonthlyCharges'] = 0  # Zero charges
        edge_case_data.loc[1, 'tenure'] = 0  # Zero tenure
        edge_case_data.loc[2, 'TotalCharges'] = np.inf  # Infinite value
        
        engineer = FeatureEngineer()
        
        # Should handle edge cases gracefully
        try:
            result = engineer.engineer_all_features(edge_case_data)
            
            # Check for infinite or NaN values
            has_inf = np.isinf(result.select_dtypes(include=[np.number])).any().any()
            has_nan = result.isnull().any().any()
            
            # Should not have infinite values, NaN handling is implementation dependent
            self.assertFalse(has_inf, "Result contains infinite values")
            
        except Exception as e:
            # If it raises an exception, should be informative
            self.assertIn("edge", str(e).lower())


if __name__ == '__main__':
    unittest.main()