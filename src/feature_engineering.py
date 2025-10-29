"""
Feature engineering utilities for customer churn prediction project.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional, Union, Any
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')


"""
Feature engineering utilities for customer churn prediction project.
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional, Union, Any
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """
    A comprehensive feature engineering class for customer churn prediction.
    Creates business-relevant features to improve model performance.
    """
    
    def __init__(self):
        """Initialize the FeatureEngineer."""
        self.engineered_features = []
        self.original_features = []
        self.feature_descriptions = {}
        
    def create_tenure_segment(self, data: pd.DataFrame, tenure_col: str = 'tenure') -> pd.DataFrame:
        """
        Create tenure segments based on customer tenure.
        
        Args:
            data: Input DataFrame
            tenure_col: Name of the tenure column
            
        Returns:
            DataFrame with tenure_segment feature added
        """
        data_copy = data.copy()
        
        # Create tenure segments
        data_copy['tenure_segment'] = pd.cut(
            data_copy[tenure_col],
            bins=[0, 12, 24, float('inf')],
            labels=['New (0-12m)', 'Established (12-24m)', 'Loyal (24m+)'],
            include_lowest=True
        )
        
        # Also create numerical version
        tenure_segments_num = pd.cut(
            data_copy[tenure_col],
            bins=[0, 12, 24, float('inf')],
            labels=[0, 1, 2],
            include_lowest=True
        )
        # Handle NaN values before converting to int
        data_copy['tenure_segment_num'] = tenure_segments_num.cat.add_categories([-1]).fillna(-1).astype(int)
        
        self.engineered_features.extend(['tenure_segment', 'tenure_segment_num'])
        self.feature_descriptions['tenure_segment'] = 'Customer tenure grouped into segments'
        self.feature_descriptions['tenure_segment_num'] = 'Numerical version of tenure segments'
        
        return data_copy
    
    def create_spending_efficiency(self, data: pd.DataFrame, 
                                 total_charges_col: str = 'TotalCharges',
                                 tenure_col: str = 'tenure') -> pd.DataFrame:
        """
        Create spending efficiency metric.
        
        Args:
            data: Input DataFrame
            total_charges_col: Name of the total charges column
            tenure_col: Name of the tenure column
            
        Returns:
            DataFrame with spending_efficiency feature added
        """
        data_copy = data.copy()
        
        # Handle missing or non-numeric TotalCharges
        if data_copy[total_charges_col].dtype == 'object':
            data_copy[total_charges_col] = pd.to_numeric(data_copy[total_charges_col], errors='coerce')
        
        # Fill missing TotalCharges with 0
        data_copy[total_charges_col] = data_copy[total_charges_col].fillna(0)
        
        # Create spending efficiency (avoid division by zero)
        data_copy['spending_efficiency'] = data_copy[total_charges_col] / (data_copy[tenure_col] + 1)
        
        # Create spending efficiency categories
        data_copy['spending_efficiency_category'] = pd.qcut(
            data_copy['spending_efficiency'],
            q=4,
            labels=['Low', 'Medium', 'High', 'Very High'],
            duplicates='drop'
        )
        
        self.engineered_features.extend(['spending_efficiency', 'spending_efficiency_category'])
        self.feature_descriptions['spending_efficiency'] = 'Total charges per month of tenure'
        self.feature_descriptions['spending_efficiency_category'] = 'Spending efficiency quartiles'
        
        return data_copy
    
    def create_high_risk_flags(self, data: pd.DataFrame,
                             contract_col: str = 'Contract',
                             monthly_charges_col: str = 'MonthlyCharges') -> pd.DataFrame:
        """
        Create high-risk customer flags.
        
        Args:
            data: Input DataFrame
            contract_col: Name of the contract column
            monthly_charges_col: Name of the monthly charges column
            
        Returns:
            DataFrame with high-risk flags added
        """
        data_copy = data.copy()
        
        # Calculate high monthly charges threshold (75th percentile)
        high_charges_threshold = data_copy[monthly_charges_col].quantile(0.75)
        
        # Create individual risk flags
        data_copy['is_month_to_month'] = (data_copy[contract_col] == 'Month-to-month').astype(int)
        data_copy['is_high_monthly_charges'] = (data_copy[monthly_charges_col] > high_charges_threshold).astype(int)
        
        # Create combined high-risk flag
        data_copy['high_risk_flag'] = (
            (data_copy[contract_col] == 'Month-to-month') & 
            (data_copy[monthly_charges_col] > high_charges_threshold)
        ).astype(int)
        
        # Create additional risk indicators
        data_copy['risk_score'] = (
            data_copy['is_month_to_month'] * 2 +  # Higher weight for month-to-month
            data_copy['is_high_monthly_charges'] * 1
        )
        
        self.engineered_features.extend([
            'is_month_to_month', 'is_high_monthly_charges', 
            'high_risk_flag', 'risk_score'
        ])
        
        self.feature_descriptions.update({
            'is_month_to_month': 'Flag for month-to-month contract customers',
            'is_high_monthly_charges': 'Flag for customers with high monthly charges',
            'high_risk_flag': 'Combined high-risk flag (month-to-month + high charges)',
            'risk_score': 'Composite risk score (0-3)'
        })
        
        return data_copy
    
    def create_service_density(self, data: pd.DataFrame,
                             tenure_col: str = 'tenure') -> pd.DataFrame:
        """
        Create service density metrics.
        
        Args:
            data: Input DataFrame
            tenure_col: Name of the tenure column
            
        Returns:
            DataFrame with service density features added
        """
        data_copy = data.copy()
        
        # Define service columns (assuming standard churn dataset)
        service_columns = [
            'PhoneService', 'MultipleLines', 'InternetService',
            'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
            'TechSupport', 'StreamingTV', 'StreamingMovies'
        ]
        
        # Count additional services (excluding basic phone and internet)
        additional_services = []
        for col in service_columns:
            if col in data_copy.columns:
                if col in ['PhoneService', 'InternetService']:
                    # For basic services, count if they have it
                    additional_services.append((data_copy[col] == 'Yes').astype(int))
                elif col == 'MultipleLines':
                    # Multiple lines only counts if they have phone service
                    additional_services.append((data_copy[col] == 'Yes').astype(int))
                else:
                    # For add-on services, count if they have it
                    additional_services.append((data_copy[col] == 'Yes').astype(int))
        
        if additional_services:
            data_copy['total_services'] = sum(additional_services)
        else:
            data_copy['total_services'] = 0
        
        # Create service density (services per month of tenure)
        data_copy['service_density'] = data_copy['total_services'] / (data_copy[tenure_col] + 1)
        
        # Create service adoption categories
        data_copy['service_adoption_level'] = pd.cut(
            data_copy['total_services'],
            bins=[-1, 2, 5, 8, float('inf')],
            labels=['Low (0-2)', 'Medium (3-5)', 'High (6-8)', 'Very High (9+)']
        )
        
        # Create service engagement flag
        data_copy['high_service_engagement'] = (data_copy['total_services'] >= 5).astype(int)
        
        self.engineered_features.extend([
            'total_services', 'service_density', 
            'service_adoption_level', 'high_service_engagement'
        ])
        
        self.feature_descriptions.update({
            'total_services': 'Total number of services subscribed',
            'service_density': 'Number of services per month of tenure',
            'service_adoption_level': 'Service adoption categorized by count',
            'high_service_engagement': 'Flag for customers with high service engagement'
        })
        
        return data_copy
    
    def create_interaction_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction features between important categorical variables.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with interaction features added
        """
        data_copy = data.copy()
        
        # Contract and Payment Method interaction
        if 'Contract' in data_copy.columns and 'PaymentMethod' in data_copy.columns:
            data_copy['contract_payment_interaction'] = (
                data_copy['Contract'].astype(str) + '_' + data_copy['PaymentMethod'].astype(str)
            )
            
            # High-risk combination: Month-to-month + Electronic check
            data_copy['high_risk_contract_payment'] = (
                (data_copy['Contract'] == 'Month-to-month') & 
                (data_copy['PaymentMethod'] == 'Electronic check')
            ).astype(int)
        
        # Internet Service and Streaming interaction
        if 'InternetService' in data_copy.columns:
            streaming_cols = ['StreamingTV', 'StreamingMovies']
            streaming_features = []
            
            for col in streaming_cols:
                if col in data_copy.columns:
                    streaming_features.append(col)
            
            if streaming_features:
                # Create streaming usage flag
                data_copy['has_streaming'] = 0
                for col in streaming_features:
                    data_copy['has_streaming'] += (data_copy[col] == 'Yes').astype(int)
                data_copy['has_streaming'] = (data_copy['has_streaming'] > 0).astype(int)
                
                # Internet + Streaming interaction
                data_copy['internet_streaming_interaction'] = (
                    data_copy['InternetService'].astype(str) + '_streaming_' + 
                    data_copy['has_streaming'].astype(str)
                )
        
        # Senior Citizen and Contract interaction
        if 'SeniorCitizen' in data_copy.columns and 'Contract' in data_copy.columns:
            data_copy['senior_contract_interaction'] = (
                data_copy['SeniorCitizen'].astype(str) + '_' + data_copy['Contract'].astype(str)
            )
        
        # Family status and services interaction
        if 'Partner' in data_copy.columns and 'Dependents' in data_copy.columns:
            # Create family status
            data_copy['family_status'] = 'Single'
            data_copy.loc[
                (data_copy['Partner'] == 'Yes') & (data_copy['Dependents'] == 'No'), 
                'family_status'
            ] = 'Couple'
            data_copy.loc[
                (data_copy['Dependents'] == 'Yes'), 
                'family_status'
            ] = 'Family'
            
            # Family and service interaction
            if 'total_services' in data_copy.columns:
                data_copy['family_service_interaction'] = (
                    data_copy['family_status'] + '_services_' + 
                    pd.cut(data_copy['total_services'], 
                          bins=[-1, 3, 6, float('inf')], 
                          labels=['low', 'medium', 'high']).astype(str)
                )
        
        # Tenure and Contract interaction
        if 'tenure_segment' in data_copy.columns and 'Contract' in data_copy.columns:
            data_copy['tenure_contract_interaction'] = (
                data_copy['tenure_segment'].astype(str) + '_' + data_copy['Contract'].astype(str)
            )
        
        new_interaction_features = [
            'contract_payment_interaction', 'high_risk_contract_payment',
            'has_streaming', 'internet_streaming_interaction',
            'senior_contract_interaction', 'family_status',
            'family_service_interaction', 'tenure_contract_interaction'
        ]
        
        # Only add features that were actually created
        created_features = [f for f in new_interaction_features if f in data_copy.columns]
        self.engineered_features.extend(created_features)
        
        self.feature_descriptions.update({
            'contract_payment_interaction': 'Contract type and payment method combination',
            'high_risk_contract_payment': 'High-risk contract-payment combination flag',
            'has_streaming': 'Flag for customers with any streaming service',
            'internet_streaming_interaction': 'Internet service and streaming usage combination',
            'senior_contract_interaction': 'Senior citizen status and contract type combination',
            'family_status': 'Family composition (Single/Couple/Family)',
            'family_service_interaction': 'Family status and service adoption combination',
            'tenure_contract_interaction': 'Tenure segment and contract type combination'
        })
        
        return data_copy
    
    def create_advanced_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Create additional advanced features for better predictions.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with advanced features added
        """
        data_copy = data.copy()
        
        # Monthly charges to total charges ratio (indicates pricing changes)
        if 'MonthlyCharges' in data_copy.columns and 'TotalCharges' in data_copy.columns:
            # Handle TotalCharges formatting
            if data_copy['TotalCharges'].dtype == 'object':
                data_copy['TotalCharges'] = pd.to_numeric(data_copy['TotalCharges'], errors='coerce')
            data_copy['TotalCharges'] = data_copy['TotalCharges'].fillna(0)
            
            # Avoid division by zero
            data_copy['price_consistency'] = np.where(
                data_copy['TotalCharges'] > 0,
                (data_copy['MonthlyCharges'] * data_copy['tenure']) / data_copy['TotalCharges'],
                1.0
            )
            
            # Price increase indicator
            data_copy['likely_price_increase'] = (data_copy['price_consistency'] < 0.9).astype(int)
        
        # Customer lifetime value estimate
        if 'MonthlyCharges' in data_copy.columns and 'tenure' in data_copy.columns:
            data_copy['estimated_clv'] = data_copy['MonthlyCharges'] * (data_copy['tenure'] + 12)  # Estimate 1 year forward
        
        # Service change indicator
        if 'tenure' in data_copy.columns and 'total_services' in data_copy.columns:
            data_copy['service_acquisition_rate'] = data_copy['total_services'] / (data_copy['tenure'] + 1)
        
        # Technology adoption score
        tech_services = ['InternetService', 'OnlineSecurity', 'OnlineBackup', 
                        'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies']
        tech_score = 0
        tech_count = 0
        
        for service in tech_services:
            if service in data_copy.columns:
                tech_count += 1
                if service == 'InternetService':
                    tech_score += (data_copy[service] != 'No').astype(int) * 2  # Higher weight for internet
                else:
                    tech_score += (data_copy[service] == 'Yes').astype(int)
        
        if tech_count > 0:
            data_copy['technology_adoption_score'] = tech_score / tech_count
        
        advanced_features = [
            'price_consistency', 'likely_price_increase', 'estimated_clv',
            'service_acquisition_rate', 'technology_adoption_score'
        ]
        
        # Only add features that were actually created
        created_features = [f for f in advanced_features if f in data_copy.columns]
        self.engineered_features.extend(created_features)
        
        self.feature_descriptions.update({
            'price_consistency': 'Ratio indicating pricing consistency over time',
            'likely_price_increase': 'Flag for customers who likely experienced price increases',
            'estimated_clv': 'Estimated customer lifetime value',
            'service_acquisition_rate': 'Rate of service acquisition per month',
            'technology_adoption_score': 'Score reflecting technology service adoption'
        })
        
        return data_copy
    
    def engineer_all_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply all feature engineering transformations.
        
        Args:
            data: Input DataFrame
            
        Returns:
            DataFrame with all engineered features
        """
        self.original_features = data.columns.tolist()
        self.engineered_features = []
        
        print("Starting feature engineering...")
        
        # Apply all feature engineering methods
        data = self.create_tenure_segment(data)
        print("✓ Created tenure segments")
        
        data = self.create_spending_efficiency(data)
        print("✓ Created spending efficiency metrics")
        
        data = self.create_high_risk_flags(data)
        print("✓ Created high-risk flags")
        
        data = self.create_service_density(data)
        print("✓ Created service density features")
        
        data = self.create_interaction_features(data)
        print("✓ Created interaction features")
        
        data = self.create_advanced_features(data)
        print("✓ Created advanced features")
        
        print(f"\nFeature engineering completed!")
        print(f"Original features: {len(self.original_features)}")
        print(f"New features created: {len(self.engineered_features)}")
        print(f"Total features: {len(data.columns)}")
        
        return data
    
    def get_feature_list(self) -> Dict[str, List[str]]:
        """
        Get categorized list of all features.
        
        Returns:
            Dictionary with original and engineered features
        """
        return {
            'original_features': self.original_features,
            'engineered_features': self.engineered_features,
            'all_features': self.original_features + self.engineered_features
        }
    
    def get_feature_descriptions(self) -> Dict[str, str]:
        """
        Get descriptions of all engineered features.
        
        Returns:
            Dictionary mapping feature names to descriptions
        """
        return self.feature_descriptions
    
    def get_feature_importance_groups(self) -> Dict[str, List[str]]:
        """
        Group features by business importance for modeling.
        
        Returns:
            Dictionary with feature groups
        """
        groups = {
            'demographic': [f for f in self.original_features if f in ['gender', 'SeniorCitizen', 'Partner', 'Dependents']],
            'account_info': [f for f in self.original_features if f in ['tenure', 'Contract', 'PaymentMethod']],
            'services': [f for f in self.original_features if 'Service' in f or 'Streaming' in f or 'Security' in f or 'Backup' in f or 'Protection' in f or 'Support' in f],
            'financial': [f for f in self.original_features if 'Charges' in f],
            'tenure_features': [f for f in self.engineered_features if 'tenure' in f.lower()],
            'risk_features': [f for f in self.engineered_features if 'risk' in f.lower() or 'flag' in f.lower()],
            'service_features': [f for f in self.engineered_features if 'service' in f.lower()],
            'interaction_features': [f for f in self.engineered_features if 'interaction' in f.lower()],
            'advanced_features': [f for f in self.engineered_features if f in ['price_consistency', 'estimated_clv', 'technology_adoption_score']]
        }
        
        return groups


def engineer_churn_features(data: pd.DataFrame) -> Tuple[pd.DataFrame, FeatureEngineer]:
    """
    Convenience function to engineer all churn-related features.
    
    Args:
        data: Input DataFrame
        
    Returns:
        Tuple of (engineered_data, feature_engineer_instance)
    """
    engineer = FeatureEngineer()
    engineered_data = engineer.engineer_all_features(data)
    
    return engineered_data, engineer


def get_final_feature_list(data: pd.DataFrame, 
                          target_column: str = 'Churn',
                          exclude_features: List[str] = None) -> List[str]:
    """
    Get the final list of features for modeling (excluding target and specified features).
    
    Args:
        data: DataFrame with all features
        target_column: Name of the target column to exclude
        exclude_features: Additional features to exclude
        
    Returns:
        List of feature names for modeling
    """
    exclude_features = exclude_features or []
    exclude_features.append(target_column)
    
    # Also exclude string categorical features that should be encoded
    string_features = data.select_dtypes(include=['object']).columns.tolist()
    exclude_features.extend(string_features)
    
    final_features = [col for col in data.columns if col not in exclude_features]
    
    print(f"Final feature list for modeling:")
    print(f"Total features: {len(final_features)}")
    print(f"Excluded features: {exclude_features}")
    
    return final_features