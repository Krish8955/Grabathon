"""
Feature Engineering Module
=========================

Comprehensive feature engineering functions for Project Nova.
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from src.streamlit_utils import *

def engineer_features(df):
    """Engineer features following the comprehensive notebook pipeline methodology"""
    st.subheader("🔧 Comprehensive Feature Engineering")
    
    with st.spinner("Engineering comprehensive features following notebook methodology..."):
        df_engineered = df.copy()
        
        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # 1. Core Financial Health Features (following notebook methodology)
        status_text.text("💰 Creating Financial Health Features...")
        progress_bar.progress(10)
        
        # Income stability and volatility features (enhanced from notebook)
        weekly_income_cols = [col for col in df.columns if col.startswith('weekly_income_wk_')]
        if len(weekly_income_cols) >= 4:
            df_engineered['income_mean'] = df[weekly_income_cols].mean(axis=1, skipna=True)
            df_engineered['income_volatility'] = df[weekly_income_cols].std(axis=1, skipna=True)
            df_engineered['income_volatility_ratio'] = df_engineered['income_volatility'] / (df_engineered['income_mean'] + 1e-6)
            df_engineered['income_volatility_ratio'].fillna(0, inplace=True)
            st.write("   ✅ Income stability features created")
        
        # Wallet balance features (enhanced from notebook)
        wallet_cols = [col for col in df.columns if col.startswith('wallet_balance_d')]
        if len(wallet_cols) >= 3:
            df_engineered['avg_wallet_balance'] = df[wallet_cols].mean(axis=1, skipna=True)
            df_engineered['wallet_balance_std'] = df[wallet_cols].std(axis=1, skipna=True)
            df_engineered['min_wallet_balance'] = df[wallet_cols].min(axis=1, skipna=True)
            st.write("   ✅ Wallet balance features created")
        
        # 2. Platform Activity & Reliability Features (following notebook methodology)
        status_text.text("🚗 Creating Platform Activity Features...")
        progress_bar.progress(30)
        
        # Trip completion and reliability features (enhanced from notebook)
        if 'trips_completed_weekly' in df.columns and 'trips_cancelled_weekly' in df.columns:
            total_trips = df['trips_completed_weekly'] + df['trips_cancelled_weekly']
            df_engineered['cancellation_rate'] = np.where(total_trips > 0, 
                                                        df['trips_cancelled_weekly'] / total_trips, 0.0)
            df_engineered['completion_rate'] = np.where(total_trips > 0, 
                                                      df['trips_completed_weekly'] / total_trips, 0.0)
            st.write("   ✅ Trip completion features created")
        
        if 'on_time_trips_weekly' in df.columns and 'trips_completed_weekly' in df.columns:
            df_engineered['on_time_rate'] = df['on_time_trips_weekly'] / (df['trips_completed_weekly'] + 1e-6)
            st.write("   ✅ On-time performance features created")
        
        # Surge acceptance features (enhanced from notebook)
        if 'surge_trips_offered' in df.columns and 'surge_trips_accepted' in df.columns:
            df_engineered['surge_acceptance_rate'] = np.where(df['surge_trips_offered'] > 0, 
                                                            df['surge_trips_accepted'] / df['surge_trips_offered'], 0.0)
            st.write("   ✅ Surge acceptance features created")
        
        # Reliability indicators (enhanced from notebook)
        if 'trips_cancelled_weekly' in df.columns and 'trips_completed_weekly' in df.columns:
            df_engineered['unreliable_cancellations'] = (df['trips_cancelled_weekly'] > df['trips_completed_weekly']).astype(int)
            st.write("   ✅ Reliability indicators created")
        
        # 3. Partner Tenure & Experience Features (following notebook methodology)
        status_text.text("🗓️ Creating Tenure & Experience Features...")
        progress_bar.progress(50)
        
        # Tenure and experience features (enhanced from notebook)
        if 'registration_date' in df.columns:
            df_engineered['years_since_registration'] = (pd.to_datetime('2024-01-01') - pd.to_datetime(df['registration_date'])).dt.days / 365.25
            df_engineered['is_veteran'] = (df_engineered['years_since_registration'] > 3).astype(int)
            df_engineered['is_new_partner'] = (df_engineered['years_since_registration'] < 0.5).astype(int)
            st.write("   ✅ Tenure-based features created")
        
        # Activity consistency features (enhanced from notebook)
        if 'days_active_this_week' in df.columns:
            df_engineered['activity_consistency'] = df['days_active_this_week'] / 7.0
            st.write("   ✅ Activity consistency features created")
        
        # 4. Risk Indicators (following notebook methodology)
        status_text.text("🚨 Creating Risk Indicators...")
        progress_bar.progress(70)
        
        # Financial risk indicators (enhanced from notebook)
        if 'days_with_balance_below_threshold' in df.columns:
            df_engineered['frequent_low_balance'] = (df['days_with_balance_below_threshold'] > 3).astype(int)
            st.write("   ✅ Financial risk indicators created")
        
        # Platform risk indicators (map to notebook feature names)
        if 'platform_fee_late_payment_flag' in df.columns:
            df_engineered['payment_risk'] = df['platform_fee_late_payment_flag']
            st.write("   ✅ Platform risk indicators created")
        
        # 5. Aggregated Features (following notebook methodology)
        status_text.text("📊 Creating Aggregated Features...")
        progress_bar.progress(90)
        
        # Cashout behavior features (enhanced from notebook)
        cashout_cols = [col for col in df.columns if col.startswith('cashout_amount_')]
        if len(cashout_cols) >= 3:
            df_engineered['total_cashouts'] = df[cashout_cols].sum(axis=1, skipna=True)
            df_engineered['cashout_frequency'] = (df[cashout_cols] > 0).sum(axis=1)
            st.write("   ✅ Cashout behavior features created")
        
        # Rating consistency features (enhanced from notebook)
        if 'customer_rating_avg_all_time' in df.columns and 'customer_rating_last_trip' in df.columns:
            df_engineered['rating_consistency'] = 1 - abs(df['customer_rating_avg_all_time'] - df['customer_rating_last_trip'])
            st.write("   ✅ Rating consistency features created")
        
        # Customer satisfaction metrics
        if 'customer_rating_avg_all_time' in df.columns:
            df_engineered['rating_excellence'] = (df['customer_rating_avg_all_time'] >= 4.5).astype(int)
            st.write("   ✅ Customer satisfaction features created")
        
        # Business performance (for merchants)
        if 'upsell_attempts' in df.columns and 'upsell_successes' in df.columns:
            df_engineered['upsell_success_rate'] = df['upsell_successes'] / (df['upsell_attempts'] + 1e-6)
            st.write("   ✅ Business performance features created")
        
        # 6. Additional Advanced Features (following notebook methodology)
        status_text.text("🔬 Creating Advanced Features...")
        
        # Income trend analysis
        if len(weekly_income_cols) >= 4:
            # Calculate income trend (increasing, decreasing, stable)
            income_trend = np.polyfit(range(len(weekly_income_cols)), df[weekly_income_cols].values.T, 1)[0]
            df_engineered['income_trend'] = income_trend
            st.write("   ✅ Income trend analysis created")
        
        # Wallet balance volatility
        if len(wallet_cols) >= 3:
            df_engineered['wallet_volatility_ratio'] = df_engineered['wallet_balance_std'] / (df_engineered['avg_wallet_balance'] + 1e-6)
            st.write("   ✅ Wallet volatility features created")
        
        # Performance consistency
        if 'customer_rating_avg_all_time' in df.columns and 'customer_rating_count' in df.columns:
            df_engineered['rating_reliability'] = df['customer_rating_count'] * df['customer_rating_avg_all_time']
            st.write("   ✅ Performance consistency features created")
        
        progress_bar.progress(100)
        status_text.text("Feature engineering complete!")
        
        # Display engineered features
        new_features = [col for col in df_engineered.columns if col not in df.columns]
        
        st.success(f"✅ Engineered {len(new_features)} comprehensive features")
        
        # Enhanced feature information display
        if new_features:
            st.subheader("🆕 New Features Created")
            feature_descriptions = {
                'income_mean': 'Average weekly income across 4 weeks',
                'income_volatility': 'Standard deviation of weekly income',
                'income_volatility_ratio': 'Income volatility relative to mean income',
                'income_trend': 'Linear trend in weekly income (slope)',
                'avg_wallet_balance': 'Average wallet balance across days',
                'wallet_balance_std': 'Standard deviation of wallet balance',
                'min_wallet_balance': 'Minimum wallet balance across days',
                'wallet_volatility_ratio': 'Wallet balance volatility relative to mean',
                'cancellation_rate': 'Ratio of cancelled to total trips',
                'completion_rate': 'Ratio of completed to total trips',
                'on_time_rate': 'Ratio of on-time to completed trips',
                'surge_acceptance_rate': 'Ratio of accepted to offered surge trips',
                'unreliable_cancellations': 'Binary indicator for unreliable cancellation patterns',
                'years_since_registration': 'Years since partner registration',
                'is_veteran': 'Binary indicator for veteran partners (>3 years)',
                'is_new_partner': 'Binary indicator for new partners (<0.5 years)',
                'activity_consistency': 'Ratio of active days to total days in week',
                'frequent_low_balance': 'Binary indicator for frequent low balance days',
                'payment_risk': 'Late payment flag',
                'total_cashouts': 'Total cashout amount across periods',
                'cashout_frequency': 'Number of periods with cashouts',
                'rating_consistency': 'Consistency between average and last trip rating',
                'rating_excellence': 'Binary indicator for high ratings (>=4.5)',
                'rating_reliability': 'Combined rating count and quality score',
                'upsell_success_rate': 'Ratio of successful to attempted upsells'
            }
            
            feature_info = pd.DataFrame({
                'Feature': new_features,
                'Description': [feature_descriptions.get(f, 'Custom engineered feature') for f in new_features],
                'Category': [
                    'Financial' if 'income' in f or 'wallet' in f or 'cashout' in f else
                    'Activity' if 'trip' in f or 'surge' in f or 'activity' in f else
                    'Tenure' if 'year' in f or 'veteran' in f or 'new' in f else
                    'Risk' if 'risk' in f or 'low' in f or 'unreliable' in f else
                    'Rating' if 'rating' in f else
                    'Business' if 'upsell' in f else
                    'Other'
                    for f in new_features
                ]
            })
            st.dataframe(feature_info, use_container_width=True)
            
            # Feature category summary
            st.subheader("📊 Feature Category Summary")
            category_summary = feature_info['Category'].value_counts()
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Financial Features", category_summary.get('Financial', 0))
            with col2:
                st.metric("Activity Features", category_summary.get('Activity', 0))
            with col3:
                st.metric("Risk Features", category_summary.get('Risk', 0))
        
        return df_engineered

def prepare_modeling_data(df):
    """Prepare data for modeling using comprehensive feature selection from notebook methodology"""
    st.subheader("📊 Comprehensive Data Preparation for Modeling")
    
    with st.spinner("Preparing data for modeling following notebook methodology..."):
        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # 1. Feature Selection (following comprehensive notebook approach)
        status_text.text("🎯 Selecting features for NovaScore calculation...")
        progress_bar.progress(20)
        
        # Exact feature list from notebook (excluding cashout features that dominate)
        novascore_features = [
            # Financial health
            'income_mean', 'income_volatility_ratio', 'avg_wallet_balance',
            # Platform activity
            'cancellation_rate', 'surge_acceptance_rate', 'unreliable_cancellations',
            # Tenure and experience
            'years_since_registration', 'is_veteran', 'is_new_partner',
            # Risk indicators
            'platform_fee_late_payment_flag', 'days_with_balance_below_threshold',
            'frequent_low_balance', 'payment_risk',
            # Customer satisfaction
            'customer_rating_avg_all_time', 'customer_rating_count', 'rating_consistency',
            # Activity metrics
            'months_active', 'trips_completed_weekly', 'activity_consistency'
        ]
        
        # Filter to only include features that exist in the dataset
        feature_cols = [f for f in novascore_features if f in df.columns]
        
        st.write(f"   ✅ Selected {len(feature_cols)} features for modeling (exact notebook selection)")
        st.write(f"   • Features: {feature_cols}")
        
        # Categorize features for reporting
        financial_count = len([f for f in feature_cols if f in ['income_mean', 'income_volatility_ratio', 'avg_wallet_balance']])
        activity_count = len([f for f in feature_cols if f in ['cancellation_rate', 'surge_acceptance_rate', 'unreliable_cancellations', 'trips_completed_weekly', 'activity_consistency']])
        tenure_count = len([f for f in feature_cols if f in ['years_since_registration', 'is_veteran', 'is_new_partner', 'months_active']])
        risk_count = len([f for f in feature_cols if f in ['platform_fee_late_payment_flag', 'days_with_balance_below_threshold', 'frequent_low_balance', 'payment_risk']])
        rating_count = len([f for f in feature_cols if f in ['customer_rating_avg_all_time', 'customer_rating_count', 'rating_consistency']])
        
        st.write(f"   • Financial Health: {financial_count}")
        st.write(f"   • Platform Activity: {activity_count}")
        st.write(f"   • Tenure & Experience: {tenure_count}")
        st.write(f"   • Risk Indicators: {risk_count}")
        st.write(f"   • Customer Satisfaction: {rating_count}")
        
        # 2. Demographic Information Separation (following notebook approach)
        status_text.text("👥 Separating demographic information...")
        progress_bar.progress(40)
        
        demographic_cols = ['gender', 'region', 'education_level', 'partner_type']
        demographic_info = df[demographic_cols].copy()
        
        # 3. Feature Matrix Preparation (following notebook approach)
        status_text.text("🔧 Preparing feature matrix...")
        progress_bar.progress(60)
        
        # Select features for modeling
        X = df[feature_cols].copy()
        
        # 4. Missing Value Handling (following notebook methodology)
        status_text.text("🔍 Handling missing values...")
        progress_bar.progress(80)
        
        missing_counts = X.isnull().sum()
        if missing_counts.sum() > 0:
            st.write("**Missing Value Analysis:**")
            missing_analysis = pd.DataFrame({
                'Feature': missing_counts[missing_counts > 0].index,
                'Missing_Count': missing_counts[missing_counts > 0].values,
                'Missing_Percentage': (missing_counts[missing_counts > 0] / len(X) * 100).round(2)
            })
            st.dataframe(missing_analysis, use_container_width=True)
            
            # Handle missing values with median imputation (following notebook approach)
            for col in missing_counts[missing_counts > 0].index:
                median_val = X[col].median()
                X[col].fillna(median_val, inplace=True)
                st.write(f"   • {col}: imputed {missing_counts[col]} values with median ({median_val:.2f})")
        else:
            st.success("   ✅ No missing values found")
        
        # 5. Feature Scaling (following notebook methodology)
        status_text.text("📏 Scaling features...")
        progress_bar.progress(90)
        
        # Scale features using RobustScaler (following notebook approach)
        scaler = RobustScaler()
        X_scaled = scaler.fit_transform(X)
        X_scaled_df = pd.DataFrame(X_scaled, columns=feature_cols, index=X.index)
        
        progress_bar.progress(100)
        status_text.text("Data preparation complete!")
        
        st.success(f"✅ Prepared {len(feature_cols)} features for modeling")
        
        # Enhanced feature statistics display
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Features Selected", len(feature_cols))
        with col2:
            st.metric("Samples", len(X_scaled_df))
        with col3:
            st.metric("Missing Values", missing_counts.sum())
        with col4:
            st.metric("Demographic Groups", len(demographic_cols))
        
        # Feature category breakdown
        st.subheader("📊 Feature Category Breakdown")
        category_counts = {
            'Financial Health': financial_count,
            'Platform Activity': activity_count,
            'Tenure & Experience': tenure_count,
            'Risk Indicators': risk_count,
            'Customer Satisfaction': rating_count
        }
        
        category_df = pd.DataFrame({
            'Category': list(category_counts.keys()),
            'Count': list(category_counts.values()),
            'Percentage': [count/len(feature_cols)*100 for count in category_counts.values()]
        })
        st.dataframe(category_df, use_container_width=True)
        
        # Show feature scaling statistics (enhanced)
        st.subheader("📊 Feature Scaling Statistics")
        scaling_stats = pd.DataFrame({
            'Feature': feature_cols,
            'Original_Mean': X.mean().round(3),
            'Scaled_Mean': X_scaled_df.mean().round(3),
            'Original_Std': X.std().round(3),
            'Scaled_Std': X_scaled_df.std().round(3),
            'Original_Min': X.min().round(3),
            'Original_Max': X.max().round(3)
        })
        st.dataframe(scaling_stats.head(15), use_container_width=True)
        
        # Feature correlation analysis
        if len(feature_cols) > 1:
            st.subheader("📈 Feature Correlation Analysis")
            corr_matrix = X_scaled_df.corr()
            high_corr_pairs = []
            
            for i in range(len(corr_matrix.columns)):
                for j in range(i+1, len(corr_matrix.columns)):
                    corr_val = corr_matrix.iloc[i, j]
                    if abs(corr_val) > 0.8:  # High correlation threshold
                        high_corr_pairs.append({
                            'Feature_1': corr_matrix.columns[i],
                            'Feature_2': corr_matrix.columns[j],
                            'Correlation': corr_val
                        })
            
            if high_corr_pairs:
                st.write("**High Correlation Pairs (>0.8):**")
                high_corr_df = pd.DataFrame(high_corr_pairs)
                st.dataframe(high_corr_df, use_container_width=True)
            else:
                st.success("✅ No high correlation pairs found - good feature independence")
        
        return X_scaled_df, demographic_info, scaler
