"""
Quality Assurance checks for Project Nova
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List
import warnings

class QAValidator:
    """Quality Assurance validator for NovaScore pipeline"""
    
    def __init__(self):
        self.constraint_violations = []
        self.data_quality_issues = []
    
    def check_constraints(self, df: pd.DataFrame) -> List[str]:
        """Check for business logic constraint violations"""
        violations = []
        
        # Check on_time_trips <= trips_completed
        if 'on_time_trips_weekly' in df.columns and 'trips_completed_weekly' in df.columns:
            violation_count = (df['on_time_trips_weekly'] > df['trips_completed_weekly']).sum()
            if violation_count > 0:
                violations.append(f"on_time_trips_weekly > trips_completed_weekly: {violation_count} violations")
        
        # Check surge_trips_accepted <= surge_trips_offered
        if 'surge_trips_accepted' in df.columns and 'surge_trips_offered' in df.columns:
            violation_count = (df['surge_trips_accepted'] > df['surge_trips_offered']).sum()
            if violation_count > 0:
                violations.append(f"surge_trips_accepted > surge_trips_offered: {violation_count} violations")
        
        # Check upsell_successes <= upsell_attempts
        if 'upsell_successes' in df.columns and 'upsell_attempts' in df.columns:
            violation_count = (df['upsell_successes'] > df['upsell_attempts']).sum()
            if violation_count > 0:
                violations.append(f"upsell_successes > upsell_attempts: {violation_count} violations")
        
        # Check rating bounds
        if 'customer_rating_avg_all_time' in df.columns:
            rating_violations = ((df['customer_rating_avg_all_time'] < 1) | 
                               (df['customer_rating_avg_all_time'] > 5)).sum()
            if rating_violations > 0:
                violations.append(f"customer_rating_avg_all_time out of bounds (1-5): {rating_violations} violations")
        
        return violations
    
    def check_data_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Comprehensive data quality checks"""
        quality_issues = {
            'missing_data': {},
            'outliers': {},
            'data_types': {},
            'consistency': {}
        }
        
        # Missing data analysis
        missing_data = df.isnull().sum()
        quality_issues['missing_data'] = {
            'total_missing': missing_data.sum(),
            'columns_with_missing': missing_data[missing_data > 0].to_dict(),
            'missing_percentage': (missing_data.sum() / (len(df) * len(df.columns))) * 100
        }
        
        # Outlier detection for numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col in df.columns:
                Q1 = df[col].quantile(0.25)
                Q3 = df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
                if outliers > 0:
                    quality_issues['outliers'][col] = {
                        'count': outliers,
                        'percentage': (outliers / len(df)) * 100,
                        'bounds': [lower_bound, upper_bound]
                    }
        
        # Data type consistency
        quality_issues['data_types'] = {
            'numeric_columns': len(df.select_dtypes(include=[np.number]).columns),
            'categorical_columns': len(df.select_dtypes(include=['object']).columns),
            'datetime_columns': len(df.select_dtypes(include=['datetime']).columns)
        }
        
        # Consistency checks
        quality_issues['consistency'] = {
            'duplicate_rows': df.duplicated().sum(),
            'duplicate_percentage': (df.duplicated().sum() / len(df)) * 100
        }
        
        return quality_issues
    
    def generate_qa_report(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate comprehensive QA report"""
        report = {
            'summary': {
                'total_rows': len(df),
                'total_columns': len(df.columns),
                'data_size_mb': df.memory_usage(deep=True).sum() / (1024 * 1024)
            },
            'constraint_violations': self.check_constraints(df),
            'data_quality': self.check_data_quality(df),
            'recommendations': []
        }
        
        # Generate recommendations
        if report['constraint_violations']:
            report['recommendations'].append("Review and fix constraint violations")
        
        if report['data_quality']['missing_data']['total_missing'] > 0:
            report['recommendations'].append("Address missing data issues")
        
        if report['data_quality']['consistency']['duplicate_rows'] > 0:
            report['recommendations'].append("Remove duplicate rows")
        
        if not report['recommendations']:
            report['recommendations'].append("Data quality is good - proceed with modeling")
        
        return report

def run_qa_validation(df: pd.DataFrame) -> Dict[str, Any]:
    """Run comprehensive QA validation"""
    validator = QAValidator()
    return validator.generate_qa_report(df)
