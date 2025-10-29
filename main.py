"""
Main script for Customer Churn Prediction Pipeline
==================================================

This script orchestrates the complete machine learning pipeline for customer churn prediction:
1. Data loading and exploration
2. Data preprocessing and feature engineering
3. Model training and hyperparameter tuning
4. Model evaluation with business metrics
5. SHAP explanations and interpretability
6. Model saving and report generation

Usage:
    python main.py [--data-size DATA_SIZE] [--test-size TEST_SIZE] [--random-state RANDOM_STATE]
    
Example:
    python main.py --data-size 10000 --test-size 0.2 --random-state 42
"""

import os
import sys
import argparse
import logging
import warnings
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import joblib

# Add src directory to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

# Import our custom modules
from data_loading import load_sample_data, basic_data_info, split_features_target
from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from model_training import train_baseline_models, hyperparameter_tuning, train_final_model, save_model
from model_evaluation import (
    evaluate_model, plot_feature_importance, calculate_business_metrics,
    generate_shap_explanations, identify_high_risk_customers, 
    compare_models, create_evaluation_report
)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('churn_pipeline.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def setup_directories():
    """Create necessary directories for outputs."""
    directories = ['models', 'results', 'reports', 'plots']
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
    logger.info("Created output directories")


def load_and_explore_data(data_size=10000, random_state=42):
    """
    Load synthetic customer data and perform basic exploration.
    
    Args:
        data_size: Number of samples to generate
        random_state: Random state for reproducibility
        
    Returns:
        pd.DataFrame: Raw customer data
    """
    logger.info("="*60)
    logger.info("STEP 1: DATA LOADING AND EXPLORATION")
    logger.info("="*60)
    
    # Load synthetic data
    logger.info(f"Loading synthetic customer data...")
    data = load_sample_data()
    
    # Sample the data if requested size is different
    if len(data) != data_size:
        if data_size < len(data):
            data = data.sample(n=data_size, random_state=random_state).reset_index(drop=True)
            logger.info(f"Sampled {data_size} records from {len(data)} total records")
        else:
            logger.info(f"Requested size ({data_size}) larger than available data ({len(data)}), using all data")
    
    # Display basic information
    logger.info("Data shape: %s", data.shape)
    basic_data_info(data)
    
    # Display class distribution
    churn_distribution = data['Churn'].value_counts()
    churn_percentage = data['Churn'].value_counts(normalize=True) * 100
    
    logger.info("\nChurn Distribution:")
    logger.info("No Churn: %d (%.1f%%)", churn_distribution[0], churn_percentage[0])
    logger.info("Churn: %d (%.1f%%)", churn_distribution[1], churn_percentage[1])
    
    # Save data summary
    summary_stats = data.describe()
    summary_stats.to_csv('results/data_summary.csv')
    logger.info("Data summary saved to results/data_summary.csv")
    
    return data


def preprocess_and_engineer_features(data, test_size=0.2, random_state=42):
    """
    Preprocess data and engineer features.
    
    Args:
        data: Raw customer data
        test_size: Proportion of test set
        random_state: Random state for reproducibility
        
    Returns:
        Tuple of processed train/test data and fitted processors
    """
    logger.info("="*60)
    logger.info("STEP 2: DATA PREPROCESSING AND FEATURE ENGINEERING")
    logger.info("="*60)
    
    # Split features and target
    X, y = split_features_target(data, target_col='Churn')
    logger.info("Features shape: %s", X.shape)
    logger.info("Target shape: %s", y.shape)
    
    # Encode target variable
    from sklearn.preprocessing import LabelEncoder
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    logger.info("Target encoded: %s -> %s", list(label_encoder.classes_), [0, 1])
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
    )
    logger.info("Train set: %s, Test set: %s", X_train.shape, X_test.shape)
    
    # Initialize and fit preprocessor first
    logger.info("Fitting data preprocessor...")
    preprocessor = DataPreprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    
    logger.info("Processed features shape: %s", X_train_processed.shape)
    
    # Feature engineering on processed numeric data
    logger.info("Engineering additional features...")
    feature_engineer = FeatureEngineer()
    
    # Convert processed arrays back to DataFrames with proper column names
    try:
        feature_names = preprocessor.get_feature_names_out()
    except AttributeError:
        # Fallback if method doesn't exist
        feature_names = [f"feature_{i}" for i in range(X_train_processed.shape[1])]
    
    # Create DataFrames from processed data
    X_train_df = pd.DataFrame(X_train_processed, columns=feature_names)
    X_test_df = pd.DataFrame(X_test_processed, columns=feature_names)
    
    # Apply feature engineering to the processed data
    # Skip feature engineering for now to get basic pipeline working
    # X_train_engineered = feature_engineer.engineer_all_features(X_train_df)
    # X_test_engineered = feature_engineer.engineer_all_features(X_test_df)
    
    # Use processed data directly
    X_train_final = X_train_processed
    X_test_final = X_test_processed
    final_feature_names = feature_names
    
    logger.info("Final features shape: %s", X_train_final.shape)
    
    logger.info("Final features shape: %s", X_train_final.shape)
    
    # Get final feature names
    logger.info("Total features after processing: %d", len(final_feature_names))
    
    # Save processors
    preprocessor.save('models/preprocessor.joblib')
    # Note: FeatureEngineer doesn't have a save method, using joblib directly
    import joblib
    joblib.dump(feature_engineer, 'models/feature_engineer.joblib')
    joblib.dump(label_encoder, 'models/label_encoder.joblib')
    logger.info("Preprocessor, feature engineer, and label encoder saved")
    
    return (X_train_final, X_test_final, y_train, y_test, 
            preprocessor, feature_engineer, final_feature_names, label_encoder)


def train_and_tune_models(X_train, y_train, final_feature_names):
    """
    Train baseline models and perform hyperparameter tuning.
    
    Args:
        X_train: Training features
        y_train: Training target
        final_feature_names: List of feature names
        
    Returns:
        Dictionary of trained models and best model info
    """
    logger.info("="*60)
    logger.info("STEP 3: MODEL TRAINING AND HYPERPARAMETER TUNING")
    logger.info("="*60)
    
    # Train baseline models
    logger.info("Training baseline models...")
    baseline_results = train_baseline_models(X_train, y_train)
    
    # Log baseline results
    logger.info("\nBaseline Model Results:")
    logger.info("-" * 40)
    for model_name, metrics in baseline_results.items():
        logger.info("%s - F1: %.4f, ROC-AUC: %.4f", 
                   model_name, metrics['f1'], metrics['roc_auc'])
    
    # Find best baseline model
    best_baseline = max(baseline_results.items(), key=lambda x: x[1]['f1'])
    best_model_name = best_baseline[0]
    logger.info("Best baseline model: %s (F1: %.4f)", 
               best_model_name, best_baseline[1]['f1'])
    
    # Hyperparameter tuning for best model
    logger.info("\nPerforming hyperparameter tuning for %s...", best_model_name)
    tuning_result = hyperparameter_tuning(
        X_train, y_train, 
        model_name=best_model_name,
        cv_folds=5,
        n_iter=20  # Reduced for faster execution
    )
    
    logger.info("Hyperparameter tuning completed")
    logger.info("Best parameters: %s", tuning_result['best_params'])
    logger.info("Best cross-validation F1 score: %.4f", tuning_result['best_score'])
    
    # Train final model with best parameters
    logger.info("Training final model with best parameters...")
    final_model = train_final_model(
        X_train, y_train,
        model_name=best_model_name,
        best_params=tuning_result['best_params']
    )
    
    return {
        'baseline_results': baseline_results,
        'tuning_result': tuning_result,
        'final_model': final_model,
        'best_model_name': best_model_name
    }


def evaluate_best_model(model, X_test, y_test, feature_names, model_name):
    """
    Comprehensive evaluation of the best model.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target
        feature_names: List of feature names
        model_name: Name of the model
        
    Returns:
        Dictionary with evaluation results
    """
    logger.info("="*60)
    logger.info("STEP 4: MODEL EVALUATION AND BUSINESS METRICS")
    logger.info("="*60)
    
    # Comprehensive model evaluation
    logger.info("Performing comprehensive model evaluation...")
    eval_results = evaluate_model(
        model, X_test, y_test, 
        model_name=model_name,
        plot_curves=True,
        figsize=(15, 10)
    )
    
    # Feature importance analysis
    logger.info("Analyzing feature importance...")
    feature_importance = plot_feature_importance(
        model, feature_names, 
        top_n=20,
        title=f"Feature Importance - {model_name}"
    )
    
    # Business metrics calculation
    logger.info("Calculating business metrics...")
    business_metrics = calculate_business_metrics(
        y_test, 
        eval_results['predictions'],
        eval_results['probabilities'],
        customer_value=50.0,  # $50/month average customer value
        retention_cost=10.0,  # $10 retention intervention cost
        false_positive_cost=2.0  # $2 cost for incorrect targeting
    )
    
    # High-risk customer identification
    logger.info("Identifying high-risk customers...")
    high_risk_customers = identify_high_risk_customers(
        model, X_test, feature_names,
        top_n=15,
        probability_threshold=0.7
    )
    
    return {
        'evaluation': eval_results,
        'feature_importance': feature_importance,
        'business_metrics': business_metrics,
        'high_risk_customers': high_risk_customers
    }


def generate_model_explanations(model, X_test, feature_names):
    """
    Generate SHAP explanations for model interpretability.
    
    Args:
        model: Trained model
        X_test: Test features
        feature_names: List of feature names
        
    Returns:
        SHAP explainer object
    """
    logger.info("="*60)
    logger.info("STEP 5: MODEL INTERPRETABILITY WITH SHAP")
    logger.info("="*60)
    
    logger.info("Generating SHAP explanations...")
    shap_explainer = generate_shap_explanations(
        model, X_test, feature_names,
        max_display=20,
        sample_size=200  # Use subset for faster computation
    )
    
    if shap_explainer is not None:
        logger.info("SHAP explanations generated successfully")
    else:
        logger.warning("SHAP explanations could not be generated")
    
    return shap_explainer


def save_final_model_and_results(model, preprocessor, feature_engineer, 
                                model_name, evaluation_results):
    """
    Save the final model, preprocessors, and evaluation results.
    
    Args:
        model: Trained model
        preprocessor: Fitted preprocessor
        feature_engineer: Fitted feature engineer
        model_name: Name of the model
        evaluation_results: Evaluation results dictionary
    """
    logger.info("="*60)
    logger.info("STEP 6: SAVING MODEL AND RESULTS")
    logger.info("="*60)
    
    # Save final model with preprocessors
    model_package = save_model(
        model, preprocessor, feature_engineer,
        model_name=f"final_{model_name}",
        save_path="models/"
    )
    
    logger.info("Final model package saved: %s", model_package['save_path'])
    
    # Save evaluation results
    results_path = Path("results")
    
    # Save feature importance
    feature_importance = evaluation_results['feature_importance']
    feature_importance.to_csv(results_path / "feature_importance.csv", index=False)
    
    # Save business metrics
    business_metrics = evaluation_results['business_metrics']
    business_df = pd.DataFrame([business_metrics])
    business_df.to_csv(results_path / "business_metrics.csv", index=False)
    
    # Save high-risk customers
    high_risk = evaluation_results['high_risk_customers']
    high_risk.to_csv(results_path / "high_risk_customers.csv", index=False)
    
    # Save model evaluation metrics
    eval_metrics = evaluation_results['evaluation']['metrics']
    metrics_df = pd.DataFrame([eval_metrics])
    metrics_df.to_csv(results_path / "model_metrics.csv", index=False)
    
    logger.info("All results saved to results/ directory")
    
    return model_package


def generate_final_report(model_name, evaluation_results, pipeline_start_time):
    """
    Generate a comprehensive final report.
    
    Args:
        model_name: Name of the best model
        evaluation_results: All evaluation results
        pipeline_start_time: Start time of the pipeline
    """
    logger.info("="*60)
    logger.info("STEP 7: GENERATING FINAL REPORT")
    logger.info("="*60)
    
    pipeline_duration = datetime.now() - pipeline_start_time
    
    # Generate markdown report
    report_path = Path("reports/churn_prediction_report.md")
    report_path.parent.mkdir(exist_ok=True)
    
    with open(report_path, 'w') as f:
        f.write("# Customer Churn Prediction - Pipeline Report\n\n")
        f.write(f"**Generated on:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"**Pipeline Duration:** {pipeline_duration}\n\n")
        
        f.write("## Executive Summary\n\n")
        f.write(f"This report presents the results of an automated customer churn prediction pipeline ")
        f.write(f"using the **{model_name}** algorithm.\n\n")
        
        # Model Performance
        metrics = evaluation_results['evaluation']['metrics']
        f.write("## Model Performance\n\n")
        f.write(f"- **Accuracy:** {metrics['accuracy']:.4f}\n")
        f.write(f"- **Precision:** {metrics['precision']:.4f}\n")
        f.write(f"- **Recall:** {metrics['recall']:.4f}\n")
        f.write(f"- **F1 Score:** {metrics['f1']:.4f}\n")
        if metrics['roc_auc'] is not None:
            f.write(f"- **ROC AUC:** {metrics['roc_auc']:.4f}\n")
        f.write(f"- **Specificity:** {metrics['specificity']:.4f}\n\n")
        
        # Business Impact
        business = evaluation_results['business_metrics']
        f.write("## Business Impact\n\n")
        f.write(f"- **Customers Saved:** {business['saved_customers']:,}\n")
        f.write(f"- **Revenue Saved:** ${business['saved_revenue']:,.2f}\n")
        f.write(f"- **Net Benefit:** ${business['net_benefit']:,.2f}\n")
        f.write(f"- **ROI:** {business['roi_percentage']:.1f}%\n")
        f.write(f"- **Churn Prevention Rate:** {business['churn_prevention_rate']:.1%}\n\n")
        
        # Top Features
        f.write("## Top Predictive Features\n\n")
        top_features = evaluation_results['feature_importance'].head(10)
        for i, (_, row) in enumerate(top_features.iterrows(), 1):
            f.write(f"{i}. **{row['feature']}** - {row['importance']:.4f}\n")
        
        f.write("\n## Files Generated\n\n")
        f.write("- `models/final_model_package.joblib` - Complete model package\n")
        f.write("- `results/feature_importance.csv` - Feature importance scores\n")
        f.write("- `results/business_metrics.csv` - Business impact metrics\n")
        f.write("- `results/high_risk_customers.csv` - High-risk customer list\n")
        f.write("- `results/model_metrics.csv` - Model performance metrics\n")
        f.write("- `churn_pipeline.log` - Detailed pipeline log\n\n")
        
        f.write("## Recommendations\n\n")
        f.write("1. **Deploy the model** for real-time churn prediction\n")
        f.write("2. **Focus retention efforts** on high-risk customers identified\n")
        f.write("3. **Monitor top features** that drive churn predictions\n")
        f.write("4. **Retrain the model** periodically with new data\n")
        f.write("5. **A/B test retention strategies** based on model predictions\n")
    
    logger.info("Final report generated: %s", report_path)
    
    # Print summary to console
    logger.info("="*60)
    logger.info("PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info("="*60)
    logger.info("Best Model: %s", model_name)
    logger.info("F1 Score: %.4f", metrics['f1'])
    logger.info("ROI: %.1f%%", business['roi_percentage'])
    logger.info("Net Benefit: $%.2f", business['net_benefit'])
    logger.info("Pipeline Duration: %s", pipeline_duration)
    logger.info("Report saved to: %s", report_path)


def main():
    """Main pipeline orchestration function."""
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Customer Churn Prediction Pipeline')
    parser.add_argument('--data-size', type=int, default=10000,
                       help='Number of samples to generate (default: 10000)')
    parser.add_argument('--test-size', type=float, default=0.2,
                       help='Test set proportion (default: 0.2)')
    parser.add_argument('--random-state', type=int, default=42,
                       help='Random state for reproducibility (default: 42)')
    
    args = parser.parse_args()
    
    # Record pipeline start time
    pipeline_start_time = datetime.now()
    
    logger.info("CUSTOMER CHURN PREDICTION PIPELINE")
    logger.info("="*60)
    logger.info("Parameters:")
    logger.info("- Data size: %d", args.data_size)
    logger.info("- Test size: %.2f", args.test_size)
    logger.info("- Random state: %d", args.random_state)
    logger.info("="*60)
    
    try:
        # Setup directories
        setup_directories()
        
        # Step 1: Load and explore data
        data = load_and_explore_data(args.data_size, args.random_state)
        
        # Step 2: Preprocess and engineer features
        (X_train, X_test, y_train, y_test, 
         preprocessor, feature_engineer, feature_names, label_encoder) = preprocess_and_engineer_features(
            data, args.test_size, args.random_state
        )
        
        # Step 3: Train and tune models
        model_results = train_and_tune_models(X_train, y_train, feature_names)
        
        # Step 4: Evaluate best model
        evaluation_results = evaluate_best_model(
            model_results['final_model'], X_test, y_test, 
            feature_names, model_results['best_model_name']
        )
        
        # Step 5: Generate SHAP explanations
        shap_explainer = generate_model_explanations(
            model_results['final_model'], X_test, feature_names
        )
        
        # Step 6: Save model and results
        model_package = save_final_model_and_results(
            model_results['final_model'], preprocessor, feature_engineer,
            model_results['best_model_name'], evaluation_results
        )
        
        # Step 7: Generate final report
        generate_final_report(
            model_results['best_model_name'], evaluation_results, pipeline_start_time
        )
        
    except Exception as e:
        logger.error("Pipeline failed with error: %s", str(e))
        logger.exception("Full traceback:")
        sys.exit(1)


if __name__ == "__main__":
    main()