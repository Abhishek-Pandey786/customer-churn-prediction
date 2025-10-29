"""
Unit tests for model prediction consistency and reliability.
"""

import unittest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add src directory to Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    from model_training import train_baseline_models, save_model, load_model
    from model_evaluation import evaluate_model
    from preprocessing import DataPreprocessor
    from feature_engineering import FeatureEngineer
    from data_loading import load_sample_data, split_features_target
    MODEL_MODULES_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Could not import model modules: {e}")
    MODEL_MODULES_AVAILABLE = False


class TestModelPredictions(unittest.TestCase):
    """Test cases for model prediction consistency and reliability."""

    def setUp(self):
        """Set up test fixtures."""
        if not MODEL_MODULES_AVAILABLE:
            self.skipTest("Model modules not available")
        
        # Create consistent test data
        np.random.seed(42)
        self.test_data = self._create_test_data()
        self.X_train, self.X_test, self.y_train, self.y_test = self._prepare_test_data()

    def _create_test_data(self):
        """Create test data for model testing."""
        return load_sample_data(n_samples=200, random_state=42)

    def _prepare_test_data(self):
        """Prepare training and test data."""
        from sklearn.model_selection import train_test_split
        
        # Split features and target
        X, y = split_features_target(self.test_data)
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # Preprocess data
        preprocessor = DataPreprocessor()
        X_train_processed = preprocessor.fit_transform(X_train)
        X_test_processed = preprocessor.transform(X_test)
        
        # Engineer features
        engineer = FeatureEngineer()
        X_train_engineered = engineer.engineer_all_features(X_train_processed)
        X_test_engineered = engineer.engineer_all_features(X_test_processed)
        
        return X_train_engineered, X_test_engineered, y_train, y_test

    def test_model_training_consistency(self):
        """Test that model training produces consistent results."""
        if not MODEL_MODULES_AVAILABLE:
            self.skipTest("Model modules not available")
        
        # Train model twice with same parameters
        model1 = train_baseline_models(self.X_train, self.y_train, random_state=42)
        model2 = train_baseline_models(self.X_train, self.y_train, random_state=42)
        
        # Check that both return model dictionaries
        self.assertIsInstance(model1, dict)
        self.assertIsInstance(model2, dict)
        
        # Should have same model types
        self.assertEqual(set(model1.keys()), set(model2.keys()))

    def test_prediction_consistency(self):
        """Test that predictions are consistent for the same input."""
        if not MODEL_MODULES_AVAILABLE:
            self.skipTest("Model modules not available")
        
        # Train a simple model
        models = train_baseline_models(self.X_train, self.y_train, random_state=42)
        
        if not models:
            self.skipTest("No models were trained")
        
        # Get first available model
        model_name, model = next(iter(models.items()))
        
        # Make predictions twice
        pred1 = model.predict(self.X_test)
        pred2 = model.predict(self.X_test)
        
        # Predictions should be identical
        np.testing.assert_array_equal(pred1, pred2)

    def test_prediction_probability_consistency(self):
        """Test that prediction probabilities are consistent."""
        if not MODEL_MODULES_AVAILABLE:
            self.skipTest("Model modules not available")
        
        # Train a simple model
        models = train_baseline_models(self.X_train, self.y_train, random_state=42)
        
        if not models:
            self.skipTest("No models were trained")
        
        # Get first available model
        model_name, model = next(iter(models.items()))
        
        # Check if model has predict_proba method
        if not hasattr(model, 'predict_proba'):
            self.skipTest(f"Model {model_name} does not support probability prediction")
        
        # Make probability predictions twice
        prob1 = model.predict_proba(self.X_test)
        prob2 = model.predict_proba(self.X_test)
        
        # Probabilities should be identical
        np.testing.assert_array_equal(prob1, prob2)

    def test_prediction_bounds(self):
        """Test that predictions are within expected bounds."""
        if not MODEL_MODULES_AVAILABLE:
            self.skipTest("Model modules not available")
        
        # Train models
        models = train_baseline_models(self.X_train, self.y_train, random_state=42)
        
        if not models:
            self.skipTest("No models were trained")
        
        for model_name, model in models.items():
            with self.subTest(model=model_name):
                # Test class predictions
                predictions = model.predict(self.X_test)
                unique_preds = np.unique(predictions)
                
                # Should only predict valid classes (0 and 1)
                self.assertTrue(all(pred in [0, 1] for pred in unique_preds))
                
                # Test probability predictions if available
                if hasattr(model, 'predict_proba'):
                    probabilities = model.predict_proba(self.X_test)
                    
                    # Probabilities should be between 0 and 1
                    self.assertTrue(np.all(probabilities >= 0))
                    self.assertTrue(np.all(probabilities <= 1))
                    
                    # Each row should sum to 1 (approximately)
                    row_sums = np.sum(probabilities, axis=1)
                    np.testing.assert_allclose(row_sums, 1.0, rtol=1e-10)

    def test_model_performance_reasonableness(self):
        """Test that model performance metrics are reasonable."""
        if not MODEL_MODULES_AVAILABLE:
            self.skipTest("Model modules not available")
        
        # Train models
        models = train_baseline_models(self.X_train, self.y_train, random_state=42)
        
        if not models:
            self.skipTest("No models were trained")
        
        for model_name, model in models.items():
            with self.subTest(model=model_name):
                # Evaluate model
                metrics = evaluate_model(model, self.X_test, self.y_test)
                
                # Check that metrics are reasonable
                self.assertGreaterEqual(metrics['accuracy'], 0.0)
                self.assertLessEqual(metrics['accuracy'], 1.0)
                
                self.assertGreaterEqual(metrics['precision'], 0.0)
                self.assertLessEqual(metrics['precision'], 1.0)
                
                self.assertGreaterEqual(metrics['recall'], 0.0)
                self.assertLessEqual(metrics['recall'], 1.0)
                
                self.assertGreaterEqual(metrics['f1_score'], 0.0)
                self.assertLessEqual(metrics['f1_score'], 1.0)
                
                if 'roc_auc' in metrics:
                    self.assertGreaterEqual(metrics['roc_auc'], 0.0)
                    self.assertLessEqual(metrics['roc_auc'], 1.0)

    def test_save_load_model_consistency(self):
        """Test that saved and loaded models produce consistent predictions."""
        if not MODEL_MODULES_AVAILABLE:
            self.skipTest("Model modules not available")
        
        import tempfile
        import os
        
        # Train a model
        models = train_baseline_models(self.X_train, self.y_train, random_state=42)
        
        if not models:
            self.skipTest("No models were trained")
        
        # Get first available model
        model_name, original_model = next(iter(models.items()))
        
        # Make predictions with original model
        original_predictions = original_model.predict(self.X_test)
        
        # Save model to temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix='.joblib') as tmp_file:
            temp_path = tmp_file.name
        
        try:
            # Save the model
            save_model(original_model, temp_path)
            
            # Load the model
            loaded_model = load_model(temp_path)
            
            # Make predictions with loaded model
            loaded_predictions = loaded_model.predict(self.X_test)
            
            # Predictions should be identical
            np.testing.assert_array_equal(original_predictions, loaded_predictions)
            
        finally:
            # Clean up
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def test_model_handles_edge_cases(self):
        """Test that models handle edge cases gracefully."""
        if not MODEL_MODULES_AVAILABLE:
            self.skipTest("Model modules not available")
        
        # Train models
        models = train_baseline_models(self.X_train, self.y_train, random_state=42)
        
        if not models:
            self.skipTest("No models were trained")
        
        # Create edge case data
        edge_case_data = self.X_test.copy()
        
        # Test with single row
        single_row = edge_case_data.iloc[[0]]
        
        for model_name, model in models.items():
            with self.subTest(model=model_name):
                # Should handle single row prediction
                try:
                    pred = model.predict(single_row)
                    self.assertEqual(len(pred), 1)
                    self.assertIn(pred[0], [0, 1])
                except Exception as e:
                    self.fail(f"Model {model_name} failed on single row: {e}")

    def test_prediction_determinism_across_sessions(self):
        """Test that predictions are deterministic across different sessions."""
        if not MODEL_MODULES_AVAILABLE:
            self.skipTest("Model modules not available")
        
        # Create identical training scenarios
        def train_and_predict():
            models = train_baseline_models(self.X_train, self.y_train, random_state=42)
            if models:
                model_name, model = next(iter(models.items()))
                return model.predict(self.X_test)
            return None
        
        # Train and predict twice
        predictions1 = train_and_predict()
        predictions2 = train_and_predict()
        
        if predictions1 is not None and predictions2 is not None:
            # Should be identical
            np.testing.assert_array_equal(predictions1, predictions2)

    def test_model_feature_importance_consistency(self):
        """Test that feature importance is consistently available and reasonable."""
        if not MODEL_MODULES_AVAILABLE:
            self.skipTest("Model modules not available")
        
        # Train models
        models = train_baseline_models(self.X_train, self.y_train, random_state=42)
        
        if not models:
            self.skipTest("No models were trained")
        
        for model_name, model in models.items():
            with self.subTest(model=model_name):
                # Check if model has feature importance
                if hasattr(model, 'feature_importances_'):
                    importance = model.feature_importances_
                    
                    # Should have importance for each feature
                    self.assertEqual(len(importance), self.X_train.shape[1])
                    
                    # Importance values should be non-negative
                    self.assertTrue(np.all(importance >= 0))
                    
                    # At least some features should have non-zero importance
                    self.assertTrue(np.any(importance > 0))

    def test_cross_validation_consistency(self):
        """Test that cross-validation results are reasonable and consistent."""
        if not MODEL_MODULES_AVAILABLE:
            self.skipTest("Model modules not available")
        
        from sklearn.model_selection import cross_val_score
        from sklearn.ensemble import RandomForestClassifier
        
        # Create a simple model for testing
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        
        # Perform cross-validation twice with same random state
        cv_scores1 = cross_val_score(model, self.X_train, self.y_train, cv=3, scoring='accuracy', random_state=42)
        cv_scores2 = cross_val_score(model, self.X_train, self.y_train, cv=3, scoring='accuracy', random_state=42)
        
        # Scores should be identical
        np.testing.assert_array_equal(cv_scores1, cv_scores2)
        
        # Scores should be reasonable
        self.assertTrue(np.all(cv_scores1 >= 0))
        self.assertTrue(np.all(cv_scores1 <= 1))


if __name__ == '__main__':
    unittest.main()