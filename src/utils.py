"""
Utility functions for Project Nova
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple
import warnings

class NovaSchemaValidator:
    """Validates data schema for NovaScore pipeline"""
    
    def __init__(self):
        self.required_columns = [
            'partner_id', 'age', 'gender', 'region', 'education_level', 
            'partner_type', 'registration_date'
        ]
        self.optional_columns = [
            'trips_completed_weekly', 'customer_rating_avg_all_time',
            'weekly_income', 'wallet_balance_d1'
        ]
    
    def validate_schema(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Validate DataFrame schema"""
        results = {
            'valid': True,
            'missing_required': [],
            'missing_optional': [],
            'data_types': {}
        }
        
        # Check required columns
        for col in self.required_columns:
            if col not in df.columns:
                results['missing_required'].append(col)
                results['valid'] = False
        
        # Check optional columns
        for col in self.optional_columns:
            if col not in df.columns:
                results['missing_optional'].append(col)
        
        # Check data types
        for col in df.columns:
            results['data_types'][col] = str(df[col].dtype)
        
        return results

def validate_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate DataFrame for quality and completeness"""
    validation_results = {
        'shape': df.shape,
        'missing_values': df.isnull().sum().to_dict(),
        'duplicate_rows': df.duplicated().sum(),
        'data_types': df.dtypes.to_dict(),
        'memory_usage': df.memory_usage(deep=True).sum(),
        'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
        'categorical_columns': df.select_dtypes(include=['object']).columns.tolist()
    }
    
    return validation_results

def validate_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """Comprehensive data quality validation"""
    quality_results = {
        'completeness': {},
        'consistency': {},
        'accuracy': {},
        'validity': {}
    }
    
    # Completeness checks
    quality_results['completeness'] = {
        'total_missing': df.isnull().sum().sum(),
        'missing_percentage': (df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100,
        'columns_with_missing': df.columns[df.isnull().any()].tolist()
    }
    
    # Consistency checks
    quality_results['consistency'] = {
        'duplicate_rows': df.duplicated().sum(),
        'duplicate_percentage': (df.duplicated().sum() / len(df)) * 100
    }
    
    # Validity checks
    validity_issues = []
    
    # Check for negative values in positive-only columns
    positive_columns = ['age', 'trips_completed_weekly', 'customer_rating_avg_all_time']
    for col in positive_columns:
        if col in df.columns:
            negative_count = (df[col] < 0).sum()
            if negative_count > 0:
                validity_issues.append(f"{col}: {negative_count} negative values")
    
    # Check for impossible values
    if 'age' in df.columns:
        impossible_age = ((df['age'] < 18) | (df['age'] > 100)).sum()
        if impossible_age > 0:
            validity_issues.append(f"age: {impossible_age} impossible values")
    
    quality_results['validity'] = {
        'issues': validity_issues,
        'total_issues': len(validity_issues)
    }
    
    return quality_results
