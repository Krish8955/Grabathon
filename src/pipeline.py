"""
Data Processing and Modeling Pipeline
====================================

Core pipeline functions for data processing, feature engineering, and modeling.
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler, MinMaxScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from scipy import stats
from src.visualizations import *
from src.streamlit_utils import *

def load_and_validate_data(uploaded_file=None, use_demo=False):
    """Load and validate uploaded data or demo data following comprehensive notebook methodology"""
    try:
        if use_demo:
            df = load_demo_data()
            if df is None:
                return None
            st.info("🎯 Using Project Nova Demo Dataset")
        else:
            if uploaded_file is None:
                st.error("Please upload a file or use demo data")
                return None
                
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            elif uploaded_file.name.endswith('.xlsx'):
                df = pd.read_excel(uploaded_file)
            else:
                st.error("Please upload a CSV or Excel file")
                return None
        
        st.success(f"✅ Data loaded successfully! Shape: {df.shape}")
        
        # Enhanced data overview with progress bar (following notebook methodology)
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Basic validation (comprehensive QA checks from notebook)
        st.subheader("📊 Data Overview & Quality Assessment")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Rows", f"{len(df):,}")
        with col2:
            st.metric("Total Columns", len(df.columns))
        with col3:
            st.metric("Missing Values", f"{df.isnull().sum().sum():,}")
        with col4:
            st.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / (1024*1024):.1f} MB")
        
        # Additional quality metrics (from notebook)
        col5, col6, col7, col8 = st.columns(4)
        with col5:
            st.metric("Duplicate Rows", f"{df.duplicated().sum():,}")
        with col6:
            st.metric("Missing Rate", f"{(df.isnull().sum().sum() / (len(df) * len(df.columns)) * 100):.1f}%")
        with col7:
            st.metric("Complete Records", f"{len(df.dropna()):,}")
        with col8:
            st.metric("Data Quality Score", f"{(1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100:.1f}%")
        
        progress_bar.progress(25)
        status_text.text("Analyzing data types and constraints...")
        
        # Enhanced data types analysis (following notebook approach)
        st.subheader("📋 Column Information & Data Types")
        col_info = pd.DataFrame({
            'Column': df.columns,
            'Data Type': df.dtypes,
            'Non-Null Count': df.count(),
            'Missing Count': df.isnull().sum(),
            'Missing %': (df.isnull().sum() / len(df) * 100).round(2),
            'Unique Values': [df[col].nunique() for col in df.columns],
            'Memory Usage (KB)': [df[col].memory_usage(deep=True) / 1024 for col in df.columns]
        })
        st.dataframe(col_info, use_container_width=True)
        
        # Data type summary (from notebook)
        st.subheader("📊 Data Type Summary")
        dtype_counts = df.dtypes.value_counts()
        dtype_df = pd.DataFrame({
            'Data Type': dtype_counts.index,
            'Count': dtype_counts.values,
            'Percentage': (dtype_counts.values / len(df.columns) * 100).round(1)
        })
        st.dataframe(dtype_df, use_container_width=True)
        
        progress_bar.progress(50)
        status_text.text("Running comprehensive QA checks...")
        
        # Comprehensive QA validation (following notebook methodology)
        st.subheader("🔍 Comprehensive Quality Assurance Checks")
        
        # Sanity checks
        st.write("**Sanity Checks:**")
        sanity_issues = []
        
        # Check for negative values where they shouldn't exist
        non_negative_cols = ['age', 'weekly_income', 'customer_rating_avg_all_time', 
                            'trips_completed_weekly', 'months_active']
        for col in non_negative_cols:
            if col in df.columns:
                negative_count = (df[col] < 0).sum()
                if negative_count > 0:
                    sanity_issues.append(f"{col}: {negative_count} negative values")
        
        # Check for impossible values
        if 'age' in df.columns:
            impossible_age = ((df['age'] < 18) | (df['age'] > 100)).sum()
            if impossible_age > 0:
                sanity_issues.append(f"age: {impossible_age} values outside 18-100 range")
        
        # Check for duplicate partner IDs
        if 'partner_id' in df.columns:
            duplicate_ids = df['partner_id'].duplicated().sum()
            if duplicate_ids > 0:
                sanity_issues.append(f"partner_id: {duplicate_ids} duplicate IDs")
        
        if sanity_issues:
            for issue in sanity_issues:
                st.warning(f"⚠️ {issue}")
        else:
            st.success("✅ All sanity checks passed")
        
        # Constraint violations check (from notebook)
        st.write("**Constraint Violations:**")
        violations = []
        
        if 'on_time_trips_weekly' in df.columns and 'trips_completed_weekly' in df.columns:
            violation_count = (df['on_time_trips_weekly'] > df['trips_completed_weekly']).sum()
            if violation_count > 0:
                violations.append(f"on_time_trips_weekly > trips_completed_weekly: {violation_count} violations")
        
        if 'surge_trips_accepted' in df.columns and 'surge_trips_offered' in df.columns:
            violation_count = (df['surge_trips_accepted'] > df['surge_trips_offered']).sum()
            if violation_count > 0:
                violations.append(f"surge_trips_accepted > surge_trips_offered: {violation_count} violations")
        
        if violations:
            for violation in violations:
                st.warning(f"⚠️ {violation}")
        else:
            st.success("✅ No constraint violations detected")
        
        progress_bar.progress(75)
        status_text.text("Creating comprehensive visualizations...")
        
        # Enhanced visualizations (preserving good-looking graphs)
        st.subheader("📈 Data Visualizations")
        
        # Correlation heatmap
        if len(df.select_dtypes(include=[np.number]).columns) > 1:
            st.write("**Feature Correlation Matrix**")
            corr_fig = create_correlation_heatmap(df)
            if corr_fig:
                st.plotly_chart(corr_fig, use_container_width=True, key="correlation_heatmap")
        
        # Distribution plots
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            st.write("**Feature Distributions**")
            dist_fig = create_distribution_plots(df, numeric_cols[:6])
            st.plotly_chart(dist_fig, use_container_width=True, key="distribution_plots")
        
        # Demographic analysis (enhanced from notebook)
        demographic_cols = ['gender', 'region', 'education_level', 'partner_type']
        available_demo_cols = [col for col in demographic_cols if col in df.columns]
        
        if available_demo_cols:
            st.write("**Demographic Analysis**")
            demo_figs = create_demographic_analysis(df, available_demo_cols)
            
            for i, (key, fig) in enumerate(demo_figs.items()):
                if i % 2 == 0:
                    col1, col2 = st.columns(2)
                    with col1:
                        st.plotly_chart(fig, use_container_width=True, key=f"demo_{key}_col1")
                else:
                    with col2:
                        st.plotly_chart(fig, use_container_width=True, key=f"demo_{key}_col2")
        
        progress_bar.progress(100)
        status_text.text("Data loading and validation complete!")
        
        # Display sample data with better formatting
        st.subheader("🔍 Data Preview")
        st.dataframe(df.head(10), use_container_width=True)
        
        # Summary statistics (enhanced from notebook)
        st.subheader("📊 Summary Statistics")
        if len(numeric_cols) > 0:
            # Enhanced statistics including skewness and kurtosis
            stats_df = df[numeric_cols].describe().T
            stats_df['skewness'] = df[numeric_cols].skew()
            stats_df['kurtosis'] = df[numeric_cols].kurtosis()
            st.dataframe(stats_df.round(3), use_container_width=True)
        
        return df
        
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None
