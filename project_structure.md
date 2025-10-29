# Customer Churn Prediction Project - Final Structure

## Project Overview

A complete machine learning pipeline for predicting customer churn with an interactive Streamlit dashboard.

## Directory Structure

```
customer-churn/
├── .gitignore                    # Git ignore file
├── README.md                     # Project documentation
├── requirements.txt              # Python dependencies
├── main.py                       # Main ML pipeline orchestrator
├── app.py                        # Streamlit dashboard application
├── run_dashboard.py              # Dashboard launcher script
├── run_tests.py                  # Test runner script
├── sample_customers.csv          # Sample data for testing
├── model_card.md                 # Model documentation
├── churn_pipeline.log            # Pipeline execution log
├──
├── data/                         # Data directory
│   ├── raw/                      # Raw data files
│   ├── processed/                # Processed data files
│   └── external/                 # External data sources
│
├── src/                          # Source code modules
│   ├── __init__.py
│   ├── data_loader.py            # Data loading utilities
│   ├── preprocessing.py          # Data preprocessing
│   ├── feature_engineering.py    # Feature engineering
│   ├── model_training.py         # Model training and evaluation
│   ├── model_evaluation.py       # Model evaluation metrics
│   └── utils.py                  # Utility functions (includes SimplePreprocessor)
│
├── models/                       # Trained models
│   └── final_model_package.joblib # Complete model package for dashboard
│
├── notebooks/                    # Jupyter notebooks
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_model_evaluation.ipynb
│
├── tests/                        # Test files
│   ├── __init__.py
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   ├── test_feature_engineering.py
│   └── test_model_training.py
│
├── plots/                        # Generated visualizations
├── reports/                      # Analysis reports
├── results/                      # Experiment results
├── .streamlit/                   # Streamlit configuration
│   └── config.toml
└── venv/                         # Virtual environment (excluded from git)
```

## Key Features Implemented

### 1. Main Pipeline (main.py)

- Complete ML pipeline from data loading to model training
- Proper preprocessing order (preprocessing → feature engineering → training)
- Target label encoding for string values
- Model comparison and selection
- Logging and error handling

### 2. Interactive Dashboard (app.py)

- Individual customer churn prediction
- Batch CSV file processing
- Model performance metrics display
- Feature importance visualization
- Professional UI with error handling

### 3. Modular Architecture

- Separate modules for each ML pipeline component
- Reusable utility functions
- Comprehensive test coverage
- Clear separation of concerns

### 4. Model Package

- Complete model package in `models/final_model_package.joblib`
- Includes trained model, preprocessor, label encoder, and metadata
- Compatible with dashboard requirements

## Usage

### Run the Complete Pipeline

```bash
python main.py
```

### Launch Dashboard

```bash
streamlit run app.py
```

### Run Tests

```bash
python -m pytest tests/
```

## Model Performance

- Best performing model: Random Forest Classifier
- Key metrics available in dashboard
- Feature importance analysis included

## Dependencies

All dependencies listed in `requirements.txt` with specific versions for reproducibility.

## Status: ✅ Complete and Functional

- All components working properly
- Dashboard loads and makes predictions successfully
- No redundant files remaining
- Clean project structure ready for production
