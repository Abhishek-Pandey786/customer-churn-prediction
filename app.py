"""
Customer Churn Prediction Dashboard
===================================

A professional Streamlit dashboard for predicting customer churn using our trained ML model.
This dashboard provides both individual customer analysis and batch prediction capabilities.

Author: AI Assistant
Date: October 2025
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional
import warnings
warnings.filterwarnings('ignore')

# Handle Plotly imports with dynamic imports to avoid Pylance errors
PLOTLY_AVAILABLE = False
px = None
go = None
make_subplots = None
PlotlyFigure = None

try:
    px = __import__('plotly.express', fromlist=[''])
    go = __import__('plotly.graph_objects', fromlist=[''])
    make_subplots_module = __import__('plotly.subplots', fromlist=['make_subplots'])
    make_subplots = make_subplots_module.make_subplots
    PLOTLY_AVAILABLE = True
    PlotlyFigure = go.Figure
except ImportError:
    PLOTLY_AVAILABLE = False
    # Create dummy objects to prevent errors
    class DummyPlotly:
        def __getattr__(self, name):
            return lambda *args, **kwargs: None
        def Figure(self, *args, **kwargs):
            return None
    px = DummyPlotly()
    go = DummyPlotly()
    make_subplots = lambda *args, **kwargs: None
    PlotlyFigure = Any

# Add src directory to path
sys.path.append(str(Path(__file__).parent / "src"))

# Import our custom modules
try:
    from data_loading import load_sample_data
    from preprocessing import DataPreprocessor
    from feature_engineering import FeatureEngineer
    from model_evaluation import calculate_business_metrics, identify_high_risk_customers
except ImportError as e:
    st.error(f"Error importing modules: {e}")
    st.stop()

# Optional SHAP import
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

# Page configuration
st.set_page_config(
    page_title="Customer Churn Prediction Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for professional styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
        border-bottom: 3px solid #1f77b4;
        padding-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        border-left: 5px solid #1f77b4;
        margin: 1rem 0;
    }
    .risk-high {
        background-color: #ffe6e6;
        border-left: 5px solid #ff4444;
        padding: 1rem;
        border-radius: 10px;
    }
    .risk-medium {
        background-color: #fff3e0;
        border-left: 5px solid #ff9800;
        padding: 1rem;
        border-radius: 10px;
    }
    .risk-low {
        background-color: #e8f5e8;
        border-left: 5px solid #4caf50;
        padding: 1rem;
        border-radius: 10px;
    }
    .recommendation-box {
        background-color: #e3f2fd;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 5px solid #2196f3;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model_package():
    """Load the trained model package."""
    model_path = Path("models/final_model_package.joblib")
    
    if not model_path.exists():
        st.error("""
        🚨 **Model not found!**
        
        Please run the training pipeline first:
        ```bash
        python main.py
        ```
        
        This will generate the required model files.
        """)
        st.stop()
    
    try:
        model_package = joblib.load(model_path)
        return model_package
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.stop()


@st.cache_data
def load_sample_customer_data():
    """Load sample customer data for reference."""
    try:
        data = load_sample_data()
        return data.head(100)  # Return first 100 customers for reference
    except Exception as e:
        st.error(f"Error loading sample data: {e}")
        return pd.DataFrame()


def predict_churn_probability(model_package: Dict, customer_data: pd.DataFrame) -> tuple:
    """
    Predict churn probability for customer data.
    
    Args:
        model_package: Loaded model package
        customer_data: Customer features DataFrame
        
    Returns:
        Tuple of (probabilities, predictions, processed_data)
    """
    try:
        # Extract components
        model = model_package['model']
        preprocessor = model_package['preprocessor']
        
        # Remove target column if present
        if 'Churn' in customer_data.columns:
            customer_data = customer_data.drop('Churn', axis=1)
        
        # Apply preprocessing
        X_processed = preprocessor.transform(customer_data)
        
        # Get feature names after preprocessing
        feature_names = preprocessor.get_feature_names_out()
        X_processed_df = pd.DataFrame(X_processed, columns=feature_names)
        
        # Make predictions
        probabilities = model.predict_proba(X_processed_df)[:, 1]
        predictions = model.predict(X_processed_df)
        
        return probabilities, predictions, X_processed_df
        
    except Exception as e:
        st.error(f"Error making predictions: {e}")
        return None, None, None


def get_risk_level(probability: float) -> tuple:
    """Get risk level and color based on probability."""
    if probability >= 0.7:
        return "🔴 HIGH RISK", "risk-high", "#ff4444"
    elif probability >= 0.4:
        return "🟡 MEDIUM RISK", "risk-medium", "#ff9800"
    else:
        return "🟢 LOW RISK", "risk-low", "#4caf50"


def create_probability_gauge(probability: float) -> Any:
    """Create a gauge chart for churn probability."""
    if not PLOTLY_AVAILABLE:
        st.error("📊 Plotly is required for charts. Install with: pip install plotly>=5.10.0")
        return None
    
    risk_level, _, color = get_risk_level(probability)
    
    try:
        fig = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=probability * 100,
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Churn Probability (%)"},
            delta={'reference': 50, 'position': "top"},
            gauge={
                'axis': {'range': [None, 100]},
                'bar': {'color': color},
                'steps': [
                    {'range': [0, 40], 'color': "lightgreen"},
                    {'range': [40, 70], 'color': "yellow"},
                    {'range': [70, 100], 'color': "lightcoral"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ))
        
        fig.update_layout(height=300, font={'color': "darkblue", 'family': "Arial"})
        return fig
    except Exception as e:
        st.error(f"Error creating gauge chart: {e}")
        return None


def generate_business_recommendations(probability: float, customer_data: pd.Series) -> List[str]:
    """Generate business recommendations based on churn probability and customer features."""
    recommendations = []
    
    # High risk recommendations
    if probability >= 0.7:
        recommendations.extend([
            "🎯 **Immediate Action Required**: This customer has a very high churn risk",
            "📞 **Personal Outreach**: Schedule a retention call within 24-48 hours",
            "💰 **Retention Offer**: Consider a special discount or loyalty reward",
            "🔧 **Service Review**: Investigate any recent service issues or complaints"
        ])
    
    # Medium risk recommendations
    elif probability >= 0.4:
        recommendations.extend([
            "⚠️ **Monitor Closely**: This customer shows moderate churn signals",
            "📧 **Engagement Campaign**: Include in targeted email campaigns",
            "📋 **Satisfaction Survey**: Send customer satisfaction survey",
            "🎁 **Value-Added Services**: Offer complementary services or upgrades"
        ])
    
    # Low risk recommendations
    else:
        recommendations.extend([
            "✅ **Stable Customer**: Low churn risk, focus on value maximization",
            "📈 **Upsell Opportunity**: Consider offering premium services",
            "🏆 **Loyalty Program**: Enroll in loyalty or referral programs",
            "📊 **Feedback Collection**: Use for testimonials and case studies"
        ])
    
    # Feature-specific recommendations
    try:
        if hasattr(customer_data, 'Contract') and customer_data.get('Contract') == 'Month-to-month':
            recommendations.append("📋 **Contract Upgrade**: Offer incentives for longer-term contracts")
        
        if hasattr(customer_data, 'tenure') and customer_data.get('tenure', 0) < 12:
            recommendations.append("🤝 **New Customer Support**: Provide enhanced onboarding and support")
        
        if hasattr(customer_data, 'MonthlyCharges') and customer_data.get('MonthlyCharges', 0) > 75:
            recommendations.append("💡 **Cost Optimization**: Review billing and suggest cost-effective alternatives")
        
        if hasattr(customer_data, 'PaymentMethod') and customer_data.get('PaymentMethod') == 'Electronic check':
            recommendations.append("💳 **Payment Method**: Encourage automatic payment methods with incentives")
    
    except Exception:
        pass  # Skip feature-specific recommendations if data is not available
    
    return recommendations


def create_feature_importance_plot(model_package: Dict) -> Any:
    """Create feature importance plot."""
    if not PLOTLY_AVAILABLE:
        st.error("📊 Plotly is required for charts. Install with: pip install plotly>=5.10.0")
        return None
    
    try:
        model = model_package['model']
        feature_names = model_package.get('feature_names', [])
        
        if hasattr(model, 'feature_importances_') and feature_names:
            importance = model.feature_importances_
            
            # Create DataFrame and sort
            df_importance = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importance
            }).sort_values('Importance', ascending=True).tail(15)
            
            fig = px.bar(
                df_importance,
                x='Importance',
                y='Feature',
                orientation='h',
                title="Top 15 Feature Importance",
                color='Importance',
                color_continuous_scale='Blues'
            )
            
            fig.update_layout(height=500, showlegend=False)
            return fig
    except Exception as e:
        st.warning(f"Could not create feature importance plot: {e}")
    
    return None


def render_individual_prediction():
    """Render the individual customer prediction interface."""
    st.markdown("## 👤 Individual Customer Analysis")
    
    # Create input form
    with st.form("customer_input"):
        st.markdown("### Customer Information")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            customer_id = st.text_input("Customer ID", value="CUST_001")
            tenure = st.slider("Tenure (months)", 0, 72, 24, help="How long the customer has been with the company")
            monthly_charges = st.slider("Monthly Charges ($)", 18.0, 118.0, 65.0, step=0.5)
            total_charges = st.number_input("Total Charges ($)", 0.0, 8500.0, value=float(tenure * monthly_charges))
        
        with col2:
            contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
            payment_method = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check", 
                "Bank transfer (automatic)", "Credit card (automatic)"
            ])
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        
        with col3:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Has Partner", ["No", "Yes"])
            dependents = st.selectbox("Has Dependents", ["No", "Yes"])
            phone_service = st.selectbox("Phone Service", ["No", "Yes"])
        
        submitted = st.form_submit_button("🔍 Analyze Customer", use_container_width=True)
    
    if submitted:
        # Create customer DataFrame
        customer_data = pd.DataFrame({
            'CustomerID': [customer_id],
            'tenure': [tenure],
            'MonthlyCharges': [monthly_charges],
            'TotalCharges': [total_charges],
            'Contract': [contract],
            'PaymentMethod': [payment_method],
            'InternetService': [internet_service],
            'gender': [gender],
            'SeniorCitizen': [1 if senior_citizen == "Yes" else 0],
            'Partner': [partner],
            'Dependents': [dependents],
            'PhoneService': [phone_service]
        })
        
        # Load model and make prediction
        model_package = load_model_package()
        probabilities, predictions, processed_data = predict_churn_probability(model_package, customer_data)
        
        if probabilities is not None:
            probability = probabilities[0]
            risk_level, risk_class, risk_color = get_risk_level(probability)
            
            # Display results
            st.markdown("---")
            st.markdown("## 📊 Prediction Results")
            
            col1, col2 = st.columns([1, 2])
            
            with col1:
                # Probability gauge
                fig_gauge = create_probability_gauge(probability)
                if fig_gauge is not None:
                    st.plotly_chart(fig_gauge, use_container_width=True)
                else:
                    # Fallback display when Plotly is not available
                    st.markdown(f"""
                    <div class="metric-card">
                        <h2 style="text-align: center; color: {risk_color};">
                            Churn Probability<br>
                            <span style="font-size: 3rem;">{probability:.1%}</span>
                        </h2>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Risk level display
                st.markdown(f"""
                <div class="{risk_class}">
                    <h3>{risk_level}</h3>
                    <p><strong>Churn Probability:</strong> {probability:.1%}</p>
                    <p><strong>Prediction:</strong> {'Will Churn' if predictions[0] == 1 else 'Will Stay'}</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                # Business recommendations
                recommendations = generate_business_recommendations(probability, customer_data.iloc[0])
                
                st.markdown("""
                <div class="recommendation-box">
                    <h3>💡 Business Recommendations</h3>
                </div>
                """, unsafe_allow_html=True)
                
                for rec in recommendations:
                    st.markdown(f"• {rec}")
            
            # Business impact analysis
            st.markdown("### 💰 Business Impact Analysis")
            
            col1, col2, col3, col4 = st.columns(4)
            
            # Calculate potential values
            customer_value = monthly_charges * 12  # Annual value
            retention_cost = 10  # Assumed retention cost
            
            with col1:
                st.metric("Annual Customer Value", f"${customer_value:,.0f}")
            with col2:
                st.metric("Retention Cost", f"${retention_cost}")
            with col3:
                potential_loss = customer_value if probability > 0.5 else 0
                st.metric("Potential Annual Loss", f"${potential_loss:,.0f}")
            with col4:
                roi = ((customer_value - retention_cost) / retention_cost * 100) if retention_cost > 0 else 0
                st.metric("Retention ROI", f"{roi:.0f}%")


def render_batch_prediction():
    """Render the batch prediction interface."""
    st.markdown("## 📁 Batch Prediction")
    
    st.markdown("""
    Upload a CSV file with customer data to get churn predictions for multiple customers at once.
    
    **Required columns:** CustomerID, tenure, MonthlyCharges, TotalCharges, Contract, PaymentMethod, 
    InternetService, gender, SeniorCitizen, Partner, Dependents, PhoneService
    """)
    
    # File upload
    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type="csv",
        help="Upload a CSV file with customer data"
    )
    
    if uploaded_file is not None:
        try:
            # Read the uploaded file
            batch_data = pd.read_csv(uploaded_file)
            
            st.markdown("### 📋 Data Preview")
            st.dataframe(batch_data.head(), use_container_width=True)
            
            if st.button("🚀 Generate Batch Predictions", use_container_width=True):
                # Load model and make predictions
                model_package = load_model_package()
                probabilities, predictions, processed_data = predict_churn_probability(model_package, batch_data)
                
                if probabilities is not None:
                    # Add predictions to the data
                    results_df = batch_data.copy()
                    results_df['Churn_Probability'] = probabilities
                    results_df['Churn_Prediction'] = ['Will Churn' if pred == 1 else 'Will Stay' for pred in predictions]
                    results_df['Risk_Level'] = [get_risk_level(prob)[0] for prob in probabilities]
                    
                    # Display results
                    st.markdown("### 📊 Batch Prediction Results")
                    st.dataframe(results_df, use_container_width=True)
                    
                    # Summary statistics
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        total_customers = len(results_df)
                        st.metric("Total Customers", total_customers)
                    
                    with col2:
                        high_risk = sum(prob >= 0.7 for prob in probabilities)
                        st.metric("High Risk", high_risk)
                    
                    with col3:
                        predicted_churn = sum(predictions)
                        st.metric("Predicted Churners", predicted_churn)
                    
                    with col4:
                        avg_probability = np.mean(probabilities)
                        st.metric("Average Churn Probability", f"{avg_probability:.1%}")
                    
                    # Risk distribution chart
                    if PLOTLY_AVAILABLE:
                        risk_counts = results_df['Risk_Level'].value_counts()
                        fig_risk = px.pie(
                            values=risk_counts.values,
                            names=risk_counts.index,
                            title="Risk Level Distribution",
                            color_discrete_map={
                                "🔴 HIGH RISK": "#ff4444",
                                "🟡 MEDIUM RISK": "#ff9800",
                                "🟢 LOW RISK": "#4caf50"
                            }
                        )
                        st.plotly_chart(fig_risk, use_container_width=True)
                    else:
                        # Fallback chart using basic Streamlit
                        st.markdown("### Risk Level Distribution")
                        risk_counts = results_df['Risk_Level'].value_counts()
                        st.bar_chart(risk_counts)
                    
                    # Download button for results
                    csv = results_df.to_csv(index=False)
                    st.download_button(
                        label="📥 Download Results as CSV",
                        data=csv,
                        file_name="churn_predictions.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
        
        except Exception as e:
            st.error(f"Error processing file: {e}")


def render_model_insights():
    """Render model insights and analytics."""
    st.markdown("## 🧠 Model Insights")
    
    model_package = load_model_package()
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Model information
        st.markdown("### 📋 Model Information")
        model_info = model_package.get('metadata', {})
        
        st.markdown(f"""
        <div class="metric-card">
            <p><strong>Model Type:</strong> {type(model_package['model']).__name__}</p>
            <p><strong>Training Date:</strong> {model_info.get('training_date', 'Unknown')}</p>
            <p><strong>Features:</strong> {len(model_package.get('feature_names', []))}</p>
            <p><strong>Model Version:</strong> {model_info.get('version', '1.0')}</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        # Performance metrics
        st.markdown("### 📈 Model Performance")
        metrics = model_info.get('performance_metrics', {})
        
        if metrics:
            col2a, col2b = st.columns(2)
            with col2a:
                st.metric("Accuracy", f"{metrics.get('accuracy', 0):.3f}")
                st.metric("Precision", f"{metrics.get('precision', 0):.3f}")
            with col2b:
                st.metric("Recall", f"{metrics.get('recall', 0):.3f}")
                st.metric("F1 Score", f"{metrics.get('f1_score', 0):.3f}")
    
    # Feature importance
    fig_importance = create_feature_importance_plot(model_package)
    if fig_importance is not None and hasattr(fig_importance, 'data') and fig_importance.data:
        st.plotly_chart(fig_importance, use_container_width=True)
    else:
        st.info("📊 Feature importance chart requires Plotly. Install with: pip install plotly>=5.10.0")


def main():
    """Main application function."""
    # App header
    st.markdown("""
    <div class="main-header">
        📊 Customer Churn Prediction Dashboard
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    Welcome to the **Customer Churn Prediction Dashboard**! This tool helps you identify customers 
    at risk of churning and provides actionable business recommendations.
    
    **Features:**
    - 👤 Individual customer analysis with risk assessment
    - 📁 Batch prediction for multiple customers
    - 💡 Business recommendations and retention strategies
    - 📊 Model insights and feature importance
    """)
    
    # Sidebar navigation
    st.sidebar.markdown("## 🎯 Navigation")
    page = st.sidebar.selectbox(
        "Choose Analysis Type",
        ["Individual Prediction", "Batch Prediction", "Model Insights"]
    )
    
    # Model status check
    st.sidebar.markdown("## 🔧 Model Status")
    model_path = Path("models/final_model_package.joblib")
    if model_path.exists():
        st.sidebar.success("✅ Model Ready")
        model_size = model_path.stat().st_size / (1024*1024)
        st.sidebar.caption(f"Model size: {model_size:.1f} MB")
    else:
        st.sidebar.error("❌ Model Not Found")
        st.sidebar.markdown("Run `python main.py` to train the model")
    
    # Render selected page
    if page == "Individual Prediction":
        render_individual_prediction()
    elif page == "Batch Prediction":
        render_batch_prediction()
    elif page == "Model Insights":
        render_model_insights()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; margin-top: 2rem;">
        🚀 Customer Churn Prediction Dashboard | Built with Streamlit | © 2025
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()