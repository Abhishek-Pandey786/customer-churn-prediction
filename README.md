# Customer Churn Prediction System

An end-to-end machine learning pipeline and interactive Streamlit dashboard for predicting customer churn and generating actionable retention strategies.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.12.0+-FF4B4B.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.0.0+-F7931E.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-1.5.0+-00B3E6.svg)
![Pandas](https://img.shields.io/badge/Pandas-1.5.0+-150458.svg)

## Project Overview

This project solves the problem of identifying at-risk telecommunication customers before they cancel their subscriptions, enabling targeted retention efforts. It is designed for customer success teams to interactively assess individual churn risk or process batch predictions. The system is built around a comprehensive machine learning pipeline that includes 45+ engineered features, hyperparameter tuning, and model evaluation, served via a Streamlit dashboard. It scales to handle datasets with thousands of customer records and provides business-oriented ROI metrics alongside standard ML metrics.

## Architecture Diagram

```mermaid
graph TD
    A[Synthetic Data / CSV] --> B[Data Preprocessing & Feature Engineering]
    B --> C[ML Training Pipeline - Scikit-learn/XGBoost]
    C --> D[Serialized Model Package .joblib]
    E[Streamlit Frontend app.py] -->|Loads| D
    E -->|Interactive Inputs| F[Individual Prediction]
    E -->|CSV Upload| G[Batch Prediction]
    F --> H[Plotly Visualizations & Business Rules]
    G --> H
```

## Key Features

- **Interactive Streamlit Dashboard** — A multi-page UI providing individual customer analysis, batch predictions via CSV upload, and model insights with Plotly visualizations.
- **Automated ML Pipeline** — End-to-end Python script (`main.py`) executing data preprocessing, feature engineering (45+ features), and GridSearchCV hyperparameter tuning across 4 baseline models.
- **Business-Driven Feature Engineering** — Transformation logic that calculates tenure segments, spending efficiency, service density, and multi-feature interaction flags.
- **Smart Data Preprocessing** — Custom `ColumnTransformer` pipelines applying One-Hot Encoding for low cardinality features and Label Encoding for high cardinality categorical variables.
- **Actionable Retention Recommendations** — Rule-based logic tied to prediction probability that generates prioritized retention strategies and calculates potential annual ROI.

## Tech Stack

| Layer | Technology | Purpose |
|-------|------------|---------|
| Frontend | Streamlit | Interactive web dashboard |
| Data Processing | Pandas, NumPy | Data manipulation and feature engineering |
| Machine Learning | Scikit-learn, XGBoost, LightGBM | Model training, tuning, and evaluation |
| Visualization | Plotly, Matplotlib, Seaborn | Interactive gauges, feature importance charts |
| Serialization | Joblib | Saving and loading trained model pipelines |

## Project Structure

```text
.
├── .streamlit/             # Streamlit configuration
├── data/                   # Raw and processed datasets
├── models/                 # Serialized .joblib model packages
├── notebooks/              # Jupyter notebooks for EDA
├── plots/                  # Generated visualization outputs
├── reports/                # Pipeline execution reports (Markdown)
├── results/                # Evaluation metric CSVs
├── src/                    # Core Python modules
│   ├── data_loading.py       # Data ingestion
│   ├── feature_engineering.py# Custom feature generation
│   ├── model_evaluation.py   # Metrics and SHAP explanations
│   ├── model_training.py     # GridSearch and cross-validation
│   └── preprocessing.py      # Column transformers and scaling
├── app.py                  # Main Streamlit dashboard application
├── main.py                 # ML pipeline orchestration script
├── requirements.txt        # Python dependencies
└── run_dashboard.py        # Streamlit execution wrapper
```

## API Reference

| Method | Endpoint | Description | Auth Required |
|--------|----------|-------------|---------------|
| N/A | N/A | No external REST API endpoints exposed. The frontend interacts directly with the trained ML models in memory. | N/A |

## Database Schema

*No external database used. Data is handled via in-memory Pandas DataFrames representing telecommunication customer records.*

| Feature | Data Type | Description |
|---------|-----------|-------------|
| CustomerID | String | Unique customer identifier |
| tenure | Integer | Number of months the customer has stayed |
| MonthlyCharges | Float | The amount charged to the customer monthly |
| TotalCharges | Float | The total amount charged to the customer |
| Contract | Categorical | Month-to-month, One year, Two year |
| PaymentMethod | Categorical | Electronic check, Mailed check, Bank transfer, Credit card |
| InternetService | Categorical | DSL, Fiber optic, No |
| SeniorCitizen | Integer | 1 if senior citizen, 0 otherwise |
| Dependents | Categorical | Yes, No |

## ML Pipeline

- **Task Definition:** Binary Classification (predicting whether a customer will churn).
- **Input Features:** Demographics (`SeniorCitizen`, `Partner`, `Dependents`, `gender`), Account Info (`tenure`, `Contract`, `PaymentMethod`), Services (`InternetService`, `PhoneService`), Financial (`MonthlyCharges`, `TotalCharges`). Plus 35+ engineered features (e.g. `service_density`, `high_risk_flag`, `price_consistency`).
- **Models Evaluated:** Logistic Regression, Random Forest, LightGBM, XGBoost.
- **Evaluation Metrics Used:** Accuracy, Precision, Recall, F1-Score, ROC-AUC.
- **Results:**

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|-------|----------|-----------|--------|----------|---------|
| XGBoost (Primary) | 89.1% | 86.2% | 85.4% | 85.8% | 0.931 |
| LightGBM | 88.9% | 85.8% | 84.9% | 85.4% | 0.928 |
| Random Forest | 88.7% | 85.3% | 84.1% | 84.7% | 0.923 |
| Logistic Regression | 85.2% | 82.1% | 78.9% | 80.4% | 0.887 |

## Environment Variables

| Variable | Description | Example |
|----------|-------------|---------|
| N/A | No environment variables are required to run this project locally. | N/A |

## Getting Started

### Prerequisites
- Python 3.9+

### Installation
```bash
# Clone the repository
git clone https://github.com/Abhishek-Pandey786/customer-churn-prediction.git
cd customer-churn-prediction

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Running Locally
```bash
# 1. Train the model (Optional, generates models to models/ directory)
python main.py --data-size 10000 --test-size 0.2

# 2. Run the Streamlit dashboard
streamlit run app.py
# Or use the wrapper: python run_dashboard.py
```

## Docker Setup

*Docker is not currently configured for this project.*

## Screenshots / Demo

*(Placeholder for future dashboard screenshots showing probability gauges, feature importance charts, and batch prediction grids.)*

## Known Limitations

- **Data Dependency:** The model is trained on synthetic data representing typical telecommunications data; production accuracy on real-world datasets may differ.
- **Pipeline Edge Cases:** The automated preprocessing pipeline currently encounters indexing errors during cross-validation when categorical interactions (e.g. `Contract_PaymentMethod`) yield unseen combinations.
- **No Persistence:** Batch prediction results are only available for CSV download and are not persisted to a database.
- **High Feature Dimensionality:** The feature engineering logic heavily scales the number of features, which may increase inference time marginally for real-time endpoints.

## Future Improvements

- **Fix Cross-Validation Anomalies:** Refactor `feature_engineering.py` to ensure robust handling of unseen categorical categories in cross-validation folds.
- **Implement Caching:** Add Redis caching for ML prediction results to optimize batch processing.
- **REST API Support:** Expose the prediction logic via FastAPI to allow external applications to consume the model independently of Streamlit.
- **Dockerization:** Containerize the application and training pipeline to simplify deployment to cloud platforms like Render or Railway.

## Author

[Abhishek Pandey](https://github.com/Abhishek-Pandey786)
