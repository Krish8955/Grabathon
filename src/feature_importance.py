"""
Feature Importance Analysis Module
=================================

Comprehensive feature importance analysis following the notebook methodology.
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from src.visualizations import create_feature_importance_plot
from src.streamlit_utils import *

def analyze_feature_importance(X_scaled_df, nova_scores, top_n=15):
    """
    Analyze feature importance using surrogate model following notebook methodology
    
    Args:
        X_scaled_df: Scaled feature matrix
        nova_scores: NovaScore values
        top_n: Number of top features to display
    
    Returns:
        dict: Feature importance results and model performance
    """
    
    st.subheader("🔍 Feature Importance Analysis")
    
    with st.spinner("Training surrogate model to explain NovaScore..."):
        # Train surrogate model following notebook methodology
        surrogate_model = RandomForestRegressor(
            n_estimators=50,  # Same as notebook
            random_state=42, 
            n_jobs=-1
        )
        surrogate_model.fit(X_scaled_df, nova_scores)
        
        # Calculate model performance
        r2_score_val = surrogate_model.score(X_scaled_df, nova_scores)
        
        st.write("**Surrogate Model Performance:**")
        st.write(f"🔍 Explaining the NovaScore with feature importance...")
        st.write(f"Surrogate model R² to explain the NovaScore: {r2_score_val:.3f}")
        
        # Get feature importance
        feature_importance = pd.DataFrame({
            'feature': X_scaled_df.columns,
            'importance': surrogate_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Display top features
        st.write(f"**Top {top_n} Most Important Features:**")
        top_features = feature_importance.head(top_n)
        
        # Create formatted display
        for idx, row in top_features.iterrows():
            st.write(f"   • {row['feature']}: {row['importance']:.3f}")
        
        # Create feature importance plot
        importance_fig = create_feature_importance_plot(
            top_features['importance'].values,
            top_features['feature'].values,
            "Feature Importance for NovaScore"
        )
        st.plotly_chart(importance_fig, use_container_width=True, key="feature_importance_analysis")
        
        # Display detailed table
        st.write("**Detailed Feature Importance Table:**")
        st.dataframe(top_features, use_container_width=True)
        
        # Feature category analysis
        st.subheader("📊 Feature Importance by Category")
        
        # Categorize features
        feature_categories = categorize_features(top_features['feature'].tolist())
        
        # Calculate category importance
        category_importance = {}
        for category, features in feature_categories.items():
            category_importance[category] = top_features[
                top_features['feature'].isin(features)
            ]['importance'].sum()
        
        # Display category importance
        category_df = pd.DataFrame({
            'Category': list(category_importance.keys()),
            'Total_Importance': list(category_importance.values()),
            'Feature_Count': [len(features) for features in feature_categories.values()]
        }).sort_values('Total_Importance', ascending=False)
        
        st.dataframe(category_df, use_container_width=True)
        
        # Create category importance visualization
        if len(category_df) > 0:
            import plotly.express as px
            
            fig = px.bar(
                category_df,
                x='Category',
                y='Total_Importance',
                title="Feature Importance by Category",
                color='Total_Importance',
                color_continuous_scale='viridis'
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True, key="category_importance")
        
        # Model interpretability insights
        st.subheader("💡 Model Interpretability Insights")
        
        # Top 3 features analysis
        top_3_features = top_features.head(3)
        st.write("**Top 3 Most Important Features:**")
        for idx, row in top_3_features.iterrows():
            feature_name = row['feature']
            importance = row['importance']
            
            # Provide interpretation
            interpretation = get_feature_interpretation(feature_name, importance)
            st.write(f"   • **{feature_name}** ({importance:.3f}): {interpretation}")
        
        # Feature importance distribution
        st.write("**Feature Importance Distribution:**")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Mean Importance", f"{feature_importance['importance'].mean():.3f}")
        with col2:
            st.metric("Std Importance", f"{feature_importance['importance'].std():.3f}")
        with col3:
            st.metric("Max Importance", f"{feature_importance['importance'].max():.3f}")
        
        # Importance concentration analysis
        top_5_importance = feature_importance.head(5)['importance'].sum()
        total_importance = feature_importance['importance'].sum()
        concentration = top_5_importance / total_importance
        
        st.write(f"**Importance Concentration:** Top 5 features account for {concentration:.1%} of total importance")
        
        if concentration > 0.7:
            st.success("✅ High concentration - model is driven by a few key features")
        elif concentration > 0.5:
            st.info("ℹ️ Moderate concentration - balanced feature importance")
        else:
            st.warning("⚠️ Low concentration - model relies on many features")
        
        return {
            'model': surrogate_model,
            'r2_score': r2_score_val,
            'feature_importance': feature_importance,
            'top_features': top_features,
            'category_importance': category_importance,
            'concentration': concentration
        }

def categorize_features(feature_names):
    """Categorize features into logical groups based on notebook methodology"""
    
    # Exact categorization from notebook
    categories = {
        'Financial Health': [
            'income_mean', 'income_volatility_ratio', 'avg_wallet_balance'
        ],
        'Platform Activity': [
            'cancellation_rate', 'surge_acceptance_rate', 'unreliable_cancellations',
            'trips_completed_weekly', 'activity_consistency'
        ],
        'Tenure & Experience': [
            'years_since_registration', 'is_veteran', 'is_new_partner', 'months_active'
        ],
        'Risk Indicators': [
            'platform_fee_late_payment_flag', 'days_with_balance_below_threshold',
            'frequent_low_balance', 'payment_risk'
        ],
        'Customer Satisfaction': [
            'customer_rating_avg_all_time', 'customer_rating_count', 'rating_consistency'
        ]
    }
    
    # Assign features to categories
    result_categories = {category: [] for category in categories.keys()}
    result_categories['Other'] = []
    
    for feature in feature_names:
        assigned = False
        for category, category_features in categories.items():
            if feature in category_features:
                result_categories[category].append(feature)
                assigned = True
                break
        
        if not assigned:
            result_categories['Other'].append(feature)
    
    # Remove empty categories
    return {k: v for k, v in result_categories.items() if v}

def get_feature_interpretation(feature_name, importance):
    """Provide interpretation for feature importance"""
    
    interpretations = {
        'trips_completed_weekly': f"Trip completion is the strongest predictor (importance: {importance:.3f}). Higher trip completion indicates reliable partners.",
        'income_volatility_ratio': f"Income stability is crucial (importance: {importance:.3f}). Lower volatility indicates financial reliability.",
        'rating_consistency': f"Rating consistency matters (importance: {importance:.3f}). Consistent high ratings show service quality.",
        'income_mean': f"Average income level is important (importance: {importance:.3f}). Higher income suggests earning capacity.",
        'days_with_balance_below_threshold': f"Financial stress indicator (importance: {importance:.3f}). Fewer low-balance days indicate stability.",
        'avg_wallet_balance': f"Wallet balance shows financial health (importance: {importance:.3f}). Higher balances indicate better financial management.",
        'customer_rating_avg_all_time': f"Overall service quality (importance: {importance:.3f}). Higher ratings indicate customer satisfaction.",
        'cancellation_rate': f"Reliability indicator (importance: {importance:.3f}). Lower cancellation rates show dependability.",
        'customer_rating_count': f"Experience level (importance: {importance:.3f}). More ratings indicate more experience.",
        'years_since_registration': f"Tenure matters (importance: {importance:.3f}). Longer tenure suggests commitment.",
        'activity_consistency': f"Engagement level (importance: {importance:.3f}). Consistent activity shows reliability.",
        'surge_acceptance_rate': f"Flexibility indicator (importance: {importance:.3f}). Higher acceptance shows adaptability.",
        'unreliable_cancellations': f"Risk indicator (importance: {importance:.3f}). Fewer unreliable cancellations show dependability.",
        'months_active': f"Platform experience (importance: {importance:.3f}). More active months indicate engagement.",
        'frequent_low_balance': f"Financial stress flag (importance: {importance:.3f}). Fewer low-balance periods indicate stability."
    }
    
    return interpretations.get(feature_name, f"Feature importance: {importance:.3f}")

def create_comprehensive_summary_stats(nova_scores, risk_categories):
    """Create comprehensive summary statistics following notebook methodology"""
    
    st.subheader("📈 Comprehensive Summary Statistics")
    
    # Basic statistics
    stats = {
        'Total Partners': len(nova_scores),
        'Average Score': np.mean(nova_scores),
        'Median Score': np.median(nova_scores),
        'Standard Deviation': np.std(nova_scores),
        'Min Score': np.min(nova_scores),
        'Max Score': np.max(nova_scores),
        'Score Range': np.max(nova_scores) - np.min(nova_scores)
    }
    
    # Risk category distribution
    risk_dist = risk_categories.value_counts().sort_index()
    risk_stats = {
        'High Risk %': (risk_dist.get('High Risk', 0) / len(nova_scores) * 100),
        'Medium Risk %': (risk_dist.get('Medium Risk', 0) / len(nova_scores) * 100),
        'Low Risk %': (risk_dist.get('Low Risk', 0) / len(nova_scores) * 100),
        'Very Low Risk %': (risk_dist.get('Very Low Risk', 0) / len(nova_scores) * 100)
    }
    
    # Combine all statistics
    all_stats = {**stats, **risk_stats}
    
    # Display in columns
    col1, col2, col3, col4 = st.columns(4)
    stats_items = list(all_stats.items())
    
    for i, (key, value) in enumerate(stats_items):
        with [col1, col2, col3, col4][i % 4]:
            if isinstance(value, float):
                if 'Score' in key or 'Deviation' in key or 'Range' in key:
                    st.metric(key, f"{value:.1f}")
                else:
                    st.metric(key, f"{value:.1f}%")
            else:
                st.metric(key, f"{value:,}")
    
    # Additional insights
    st.subheader("💡 Key Insights")
    
    # Score distribution insights
    q25, q50, q75 = np.percentile(nova_scores, [25, 50, 75])
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.write("**Score Distribution:**")
        st.write(f"• 25th percentile: {q25:.0f}")
        st.write(f"• 50th percentile: {q50:.0f}")
        st.write(f"• 75th percentile: {q75:.0f}")
    
    with col2:
        st.write("**Risk Distribution:**")
        for category in ['High Risk', 'Medium Risk', 'Low Risk', 'Very Low Risk']:
            count = risk_dist.get(category, 0)
            percentage = count / len(nova_scores) * 100
            st.write(f"• {category}: {count:,} ({percentage:.1f}%)")
    
    with col3:
        st.write("**Score Quality:**")
        cv = np.std(nova_scores) / np.mean(nova_scores)
        st.write(f"• Coefficient of Variation: {cv:.3f}")
        st.write(f"• Score Stability: {'High' if cv < 0.2 else 'Medium' if cv < 0.4 else 'Low'}")
        
        # Normality test
        from scipy import stats
        try:
            shapiro_stat, shapiro_p = stats.shapiro(nova_scores)
            st.write(f"• Distribution: {'Normal' if shapiro_p > 0.05 else 'Non-normal'}")
        except:
            st.write("• Distribution: Unknown")
    
    return all_stats
