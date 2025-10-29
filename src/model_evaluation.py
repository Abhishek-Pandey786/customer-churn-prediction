"""
Model evaluation utilities for customer churn prediction project.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any, Optional, Union
import warnings
warnings.filterwarnings('ignore')

# Scikit-learn imports
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    f1_score, recall_score, precision_score, accuracy_score,
    roc_curve, precision_recall_curve, auc
)

# SHAP for model explainability
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("Warning: SHAP not available. Install with: pip install shap")


def evaluate_model(model: Any, 
                  X_test: Union[pd.DataFrame, np.ndarray], 
                  y_test: pd.Series,
                  model_name: str = "Model",
                  plot_curves: bool = True,
                  figsize: Tuple[int, int] = (15, 10)) -> Dict[str, Any]:
    """
    Generate comprehensive model evaluation including classification report, 
    confusion matrix, ROC curve, and precision-recall curve.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target
        model_name: Name of the model for display
        plot_curves: Whether to plot ROC and PR curves
        figsize: Figure size for plots
        
    Returns:
        Dictionary containing all evaluation metrics and plots
    """
    print(f"Evaluating {model_name}...")
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Calculate basic metrics
    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'specificity': None,
        'roc_auc': None
    }
    
    # Calculate confusion matrix and derived metrics
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Calculate specificity (true negative rate)
    metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    # Calculate ROC AUC if probabilities available
    if y_pred_proba is not None:
        metrics['roc_auc'] = roc_auc_score(y_test, y_pred_proba)
    
    # Print evaluation results
    print(f"\n{model_name} Evaluation Results:")
    print("="*50)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")
    print(f"Specificity: {metrics['specificity']:.4f}")
    if metrics['roc_auc'] is not None:
        print(f"ROC AUC:   {metrics['roc_auc']:.4f}")
    
    # Generate classification report
    class_report = classification_report(y_test, y_pred, output_dict=True)
    print(f"\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Create plots if requested
    if plot_curves and y_pred_proba is not None:
        fig, axes = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle(f'{model_name} Evaluation', fontsize=16, fontweight='bold')
        
        # 1. Confusion Matrix
        ax1 = axes[0, 0]
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1)
        ax1.set_title('Confusion Matrix')
        ax1.set_xlabel('Predicted')
        ax1.set_ylabel('Actual')
        ax1.set_xticklabels(['No Churn', 'Churn'])
        ax1.set_yticklabels(['No Churn', 'Churn'])
        
        # 2. ROC Curve
        ax2 = axes[0, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        ax2.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
        ax2.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        ax2.set_xlim([0.0, 1.0])
        ax2.set_ylim([0.0, 1.05])
        ax2.set_xlabel('False Positive Rate')
        ax2.set_ylabel('True Positive Rate')
        ax2.set_title('ROC Curve')
        ax2.legend(loc="lower right")
        ax2.grid(True, alpha=0.3)
        
        # 3. Precision-Recall Curve
        ax3 = axes[1, 0]
        precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
        pr_auc = auc(recall, precision)
        ax3.plot(recall, precision, color='green', lw=2, label=f'PR curve (AUC = {pr_auc:.4f})')
        ax3.axhline(y=y_test.mean(), color='red', linestyle='--', label=f'Baseline ({y_test.mean():.3f})')
        ax3.set_xlim([0.0, 1.0])
        ax3.set_ylim([0.0, 1.05])
        ax3.set_xlabel('Recall')
        ax3.set_ylabel('Precision')
        ax3.set_title('Precision-Recall Curve')
        ax3.legend(loc="lower left")
        ax3.grid(True, alpha=0.3)
        
        # 4. Probability Distribution
        ax4 = axes[1, 1]
        # Plot probability distributions for both classes
        churn_probs = y_pred_proba[y_test == 1]
        no_churn_probs = y_pred_proba[y_test == 0]
        
        ax4.hist(no_churn_probs, bins=30, alpha=0.7, label='No Churn', color='blue', density=True)
        ax4.hist(churn_probs, bins=30, alpha=0.7, label='Churn', color='red', density=True)
        ax4.axvline(x=0.5, color='black', linestyle='--', label='Threshold (0.5)')
        ax4.set_xlabel('Predicted Probability')
        ax4.set_ylabel('Density')
        ax4.set_title('Probability Distribution by Class')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    # Prepare return dictionary
    evaluation_results = {
        'metrics': metrics,
        'confusion_matrix': cm,
        'classification_report': class_report,
        'predictions': y_pred,
        'probabilities': y_pred_proba,
        'model_name': model_name
    }
    
    return evaluation_results


def plot_feature_importance(model: Any, 
                          feature_names: List[str],
                          top_n: int = 20,
                          figsize: Tuple[int, int] = (10, 8),
                          title: str = None) -> pd.DataFrame:
    """
    Plot feature importance for tree-based models.
    
    Args:
        model: Trained model with feature_importances_ or coef_
        feature_names: List of feature names
        top_n: Number of top features to display
        figsize: Figure size
        title: Plot title
        
    Returns:
        DataFrame with feature importance
    """
    # Get feature importance
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
        importance_type = "Feature Importance"
    elif hasattr(model, 'coef_'):
        importance = np.abs(model.coef_[0])
        importance_type = "Coefficient Magnitude"
    else:
        print("Model does not have feature importance or coefficients")
        return pd.DataFrame()
    
    # Create DataFrame
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    # Get top N features
    top_features = importance_df.head(top_n)
    
    # Create plot
    plt.figure(figsize=figsize)
    bars = plt.barh(range(len(top_features)), top_features['importance'], color='skyblue')
    plt.yticks(range(len(top_features)), top_features['feature'])
    plt.xlabel(importance_type)
    plt.title(title or f'Top {top_n} Features by {importance_type}')
    plt.gca().invert_yaxis()
    
    # Add value labels on bars
    for i, (bar, value) in enumerate(zip(bars, top_features['importance'])):
        plt.text(value + max(top_features['importance']) * 0.01, i, f'{value:.4f}', 
                va='center', fontsize=9)
    
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    print(f"\nTop {top_n} Features:")
    print("-" * 40)
    for i, (_, row) in enumerate(top_features.iterrows(), 1):
        print(f"{i:2d}. {row['feature']:<25} {row['importance']:.6f}")
    
    return importance_df


def calculate_business_metrics(y_true: pd.Series, 
                             y_pred: np.ndarray,
                             y_pred_proba: Optional[np.ndarray] = None,
                             customer_value: float = 50.0,
                             retention_cost: float = 10.0,
                             false_positive_cost: float = 5.0) -> Dict[str, float]:
    """
    Calculate business metrics including cost savings and ROI.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities (optional)
        customer_value: Average monthly value of a customer
        retention_cost: Cost to retain a customer (intervention cost)
        false_positive_cost: Cost of incorrectly targeting a non-churning customer
        
    Returns:
        Dictionary with business metrics
    """
    # Calculate confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Business calculations
    # True Positives: Correctly identified churners (saved customers)
    saved_customers = tp
    saved_revenue = saved_customers * customer_value * 12  # Assume 1-year retention
    
    # False Negatives: Missed churners (lost revenue)
    lost_customers = fn
    lost_revenue = lost_customers * customer_value * 12
    
    # Total intervention costs
    total_interventions = tp + fp  # All customers we tried to retain
    intervention_costs = total_interventions * retention_cost
    
    # False positive costs
    fp_costs = fp * false_positive_cost
    
    # Calculate metrics
    total_costs = intervention_costs + fp_costs
    total_savings = saved_revenue
    net_benefit = total_savings - total_costs
    
    # ROI calculation
    roi = (net_benefit / total_costs * 100) if total_costs > 0 else 0
    
    # Cost per correctly identified churner
    cost_per_save = total_costs / saved_customers if saved_customers > 0 else float('inf')
    
    # Baseline scenario (no model - lose all churners)
    total_churners = (y_true == 1).sum()
    baseline_lost_revenue = total_churners * customer_value * 12
    
    # Model effectiveness
    churn_prevention_rate = saved_customers / total_churners if total_churners > 0 else 0
    
    business_metrics = {
        'saved_customers': saved_customers,
        'lost_customers': lost_customers,
        'saved_revenue': saved_revenue,
        'lost_revenue': lost_revenue,
        'intervention_costs': intervention_costs,
        'false_positive_costs': fp_costs,
        'total_costs': total_costs,
        'net_benefit': net_benefit,
        'roi_percentage': roi,
        'cost_per_save': cost_per_save,
        'baseline_lost_revenue': baseline_lost_revenue,
        'churn_prevention_rate': churn_prevention_rate,
        'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
        'recall': tp / (tp + fn) if (tp + fn) > 0 else 0
    }
    
    # Print business summary
    print("Business Impact Analysis")
    print("=" * 50)
    print(f"Customers Saved: {saved_customers:,}")
    print(f"Customers Lost: {lost_customers:,}")
    print(f"Revenue Saved: ${saved_revenue:,.2f}")
    print(f"Revenue Lost: ${lost_revenue:,.2f}")
    print(f"Total Costs: ${total_costs:,.2f}")
    print(f"Net Benefit: ${net_benefit:,.2f}")
    print(f"ROI: {roi:.1f}%")
    print(f"Churn Prevention Rate: {churn_prevention_rate:.1%}")
    print(f"Cost per Saved Customer: ${cost_per_save:.2f}")
    
    return business_metrics


def generate_shap_explanations(model: Any,
                             X_test: Union[pd.DataFrame, np.ndarray],
                             feature_names: List[str],
                             max_display: int = 20,
                             sample_size: int = 100) -> Optional[Any]:
    """
    Create SHAP summary plots and individual explanations.
    
    Args:
        model: Trained model
        X_test: Test features
        feature_names: List of feature names
        max_display: Maximum number of features to display
        sample_size: Number of samples to use for SHAP analysis
        
    Returns:
        SHAP explainer object if successful, None otherwise
    """
    if not SHAP_AVAILABLE:
        print("SHAP is not available. Please install with: pip install shap")
        return None
    
    print("Generating SHAP explanations...")
    
    try:
        # Convert to DataFrame if numpy array
        if isinstance(X_test, np.ndarray):
            X_test_df = pd.DataFrame(X_test, columns=feature_names)
        else:
            X_test_df = X_test.copy()
        
        # Sample data for efficiency
        if len(X_test_df) > sample_size:
            X_sample = X_test_df.sample(n=sample_size, random_state=42)
        else:
            X_sample = X_test_df
        
        # Create explainer based on model type
        model_type = type(model).__name__
        
        if 'XGB' in model_type or 'LGBM' in model_type or 'LightGBM' in model_type:
            explainer = shap.TreeExplainer(model)
        elif 'RandomForest' in model_type or 'Forest' in model_type:
            explainer = shap.TreeExplainer(model)
        else:
            # For linear models and others, use KernelExplainer
            explainer = shap.KernelExplainer(model.predict_proba, X_sample.iloc[:50])
        
        # Calculate SHAP values
        print("Calculating SHAP values...")
        shap_values = explainer.shap_values(X_sample)
        
        # Handle different SHAP value formats
        if isinstance(shap_values, list):
            # For binary classification, take the positive class
            shap_values = shap_values[1]
        
        # Create summary plot
        plt.figure(figsize=(10, 8))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, 
                         max_display=max_display, show=False)
        plt.title("SHAP Summary Plot - Feature Impact on Churn Prediction")
        plt.tight_layout()
        plt.show()
        
        # Create feature importance plot
        plt.figure(figsize=(10, 6))
        shap.summary_plot(shap_values, X_sample, feature_names=feature_names, 
                         plot_type="bar", max_display=max_display, show=False)
        plt.title("SHAP Feature Importance")
        plt.tight_layout()
        plt.show()
        
        print(f"SHAP analysis completed for {len(X_sample)} samples")
        print(f"Top features by mean absolute SHAP value:")
        
        # Calculate mean absolute SHAP values
        mean_shap = np.abs(shap_values).mean(axis=0)
        feature_importance = pd.DataFrame({
            'feature': feature_names,
            'mean_abs_shap': mean_shap
        }).sort_values('mean_abs_shap', ascending=False)
        
        print(feature_importance.head(10))
        
        return explainer
    
    except Exception as e:
        print(f"Error generating SHAP explanations: {str(e)}")
        return None


def identify_high_risk_customers(model: Any,
                                X_test: Union[pd.DataFrame, np.ndarray],
                                feature_names: List[str],
                                top_n: int = 10,
                                probability_threshold: float = 0.7) -> pd.DataFrame:
    """
    Identify top N high-risk customers and reasons for their high churn probability.
    
    Args:
        model: Trained model
        X_test: Test features
        feature_names: List of feature names
        top_n: Number of top high-risk customers to identify
        probability_threshold: Minimum probability to consider high-risk
        
    Returns:
        DataFrame with high-risk customers and their characteristics
    """
    print(f"Identifying top {top_n} high-risk customers...")
    
    # Get predictions
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Convert to DataFrame if numpy array
    if isinstance(X_test, np.ndarray):
        X_test_df = pd.DataFrame(X_test, columns=feature_names)
    else:
        X_test_df = X_test.copy()
    
    # Add predictions to dataframe
    X_test_df = X_test_df.copy()
    X_test_df['churn_probability'] = y_pred_proba
    X_test_df['customer_id'] = range(len(X_test_df))
    
    # Filter high-risk customers
    high_risk = X_test_df[X_test_df['churn_probability'] >= probability_threshold]
    
    if len(high_risk) == 0:
        print(f"No customers found with probability >= {probability_threshold}")
        # Lower threshold and try again
        probability_threshold = np.percentile(y_pred_proba, 90)
        high_risk = X_test_df[X_test_df['churn_probability'] >= probability_threshold]
        print(f"Using 90th percentile threshold: {probability_threshold:.3f}")
    
    # Get top N highest risk customers
    top_risk = high_risk.nlargest(top_n, 'churn_probability')
    
    # Analyze characteristics of high-risk customers
    risk_analysis = []
    
    for idx, customer in top_risk.iterrows():
        customer_analysis = {
            'customer_id': customer['customer_id'],
            'churn_probability': customer['churn_probability'],
            'risk_factors': []
        }
        
        # Identify key risk factors based on common churn indicators
        if 'tenure_segment_num' in feature_names and customer.get('tenure_segment_num', 0) <= 0:
            customer_analysis['risk_factors'].append('New customer (low tenure)')
        
        if 'is_month_to_month' in feature_names and customer.get('is_month_to_month', 0) == 1:
            customer_analysis['risk_factors'].append('Month-to-month contract')
        
        if 'high_risk_flag' in feature_names and customer.get('high_risk_flag', 0) == 1:
            customer_analysis['risk_factors'].append('High monthly charges + month-to-month')
        
        if 'spending_efficiency' in feature_names:
            spending_eff = customer.get('spending_efficiency', 0)
            if spending_eff > X_test_df['spending_efficiency'].quantile(0.75):
                customer_analysis['risk_factors'].append('High spending efficiency')
        
        if 'total_services' in feature_names:
            total_services = customer.get('total_services', 0)
            if total_services <= 2:
                customer_analysis['risk_factors'].append('Low service adoption')
        
        # Add generic high-value features
        if hasattr(model, 'feature_importances_'):
            # Get top 5 most important features for this customer
            importance_idx = np.argsort(model.feature_importances_)[-5:]
            top_features = [feature_names[i] for i in importance_idx]
            
            for feature in top_features:
                if feature in customer.index:
                    value = customer[feature]
                    if isinstance(value, (int, float)) and value > X_test_df[feature].median():
                        customer_analysis['risk_factors'].append(f'High {feature}')
        
        risk_analysis.append(customer_analysis)
    
    # Create summary DataFrame
    summary_data = []
    for analysis in risk_analysis:
        summary_data.append({
            'Customer_ID': analysis['customer_id'],
            'Churn_Probability': f"{analysis['churn_probability']:.3f}",
            'Risk_Level': 'Critical' if analysis['churn_probability'] > 0.9 else 'High',
            'Primary_Risk_Factors': '; '.join(analysis['risk_factors'][:3]),
            'Total_Risk_Factors': len(analysis['risk_factors'])
        })
    
    summary_df = pd.DataFrame(summary_data)
    
    print(f"\nTop {len(top_risk)} High-Risk Customers:")
    print("=" * 80)
    print(summary_df.to_string(index=False))
    
    # Print detailed analysis for top 3
    print(f"\nDetailed Risk Analysis (Top 3):")
    print("-" * 50)
    for i, analysis in enumerate(risk_analysis[:3], 1):
        print(f"\n{i}. Customer {analysis['customer_id']} (Probability: {analysis['churn_probability']:.3f})")
        print(f"   Risk Factors: {', '.join(analysis['risk_factors']) if analysis['risk_factors'] else 'General model prediction'}")
    
    return summary_df


def compare_models(evaluation_results: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Compare multiple model evaluation results.
    
    Args:
        evaluation_results: List of evaluation result dictionaries
        
    Returns:
        DataFrame comparing all models
    """
    comparison_data = []
    
    for result in evaluation_results:
        metrics = result['metrics']
        model_name = result['model_name']
        
        comparison_data.append({
            'Model': model_name,
            'Accuracy': metrics['accuracy'],
            'Precision': metrics['precision'],
            'Recall': metrics['recall'],
            'F1_Score': metrics['f1'],
            'Specificity': metrics['specificity'],
            'ROC_AUC': metrics.get('roc_auc', 'N/A')
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    
    # Round numeric columns
    numeric_cols = comparison_df.select_dtypes(include=[np.number]).columns
    comparison_df[numeric_cols] = comparison_df[numeric_cols].round(4)
    
    # Sort by F1 score
    comparison_df = comparison_df.sort_values('F1_Score', ascending=False)
    
    print("Model Comparison:")
    print("=" * 80)
    print(comparison_df.to_string(index=False))
    
    return comparison_df


def create_evaluation_report(model: Any,
                           X_test: Union[pd.DataFrame, np.ndarray],
                           y_test: pd.Series,
                           feature_names: List[str],
                           model_name: str = "Model",
                           include_shap: bool = True,
                           customer_value: float = 50.0) -> Dict[str, Any]:
    """
    Create a comprehensive evaluation report.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: Test target
        feature_names: List of feature names
        model_name: Name of the model
        include_shap: Whether to include SHAP analysis
        customer_value: Average customer value for business metrics
        
    Returns:
        Dictionary with complete evaluation results
    """
    print(f"Creating comprehensive evaluation report for {model_name}")
    print("=" * 60)
    
    # 1. Basic model evaluation
    eval_results = evaluate_model(model, X_test, y_test, model_name)
    
    # 2. Feature importance
    print("\n" + "="*60)
    feature_importance = plot_feature_importance(model, feature_names, top_n=15)
    
    # 3. Business metrics
    print("\n" + "="*60)
    business_metrics = calculate_business_metrics(
        y_test, eval_results['predictions'], eval_results['probabilities'], customer_value
    )
    
    # 4. High-risk customers
    print("\n" + "="*60)
    high_risk_customers = identify_high_risk_customers(model, X_test, feature_names)
    
    # 5. SHAP analysis (optional)
    shap_explainer = None
    if include_shap:
        print("\n" + "="*60)
        shap_explainer = generate_shap_explanations(model, X_test, feature_names)
    
    # Compile complete report
    complete_report = {
        'model_evaluation': eval_results,
        'feature_importance': feature_importance,
        'business_metrics': business_metrics,
        'high_risk_customers': high_risk_customers,
        'shap_explainer': shap_explainer,
        'model_name': model_name
    }
    
    print(f"\n{'='*60}")
    print("Evaluation report completed!")
    
    return complete_report