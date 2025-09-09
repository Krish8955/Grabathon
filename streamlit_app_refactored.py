"""
Project Nova - Refactored Streamlit Web Application
==================================================

This is the refactored version of the Project Nova Streamlit application,
organized into meaningful modules for better maintainability and code organization.

"""

import streamlit as st
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Import local modules
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.streamlit_utils import *
from src.pipeline import load_and_validate_data
from src.feature_engineering import engineer_features, prepare_modeling_data
from src.modeling import apply_pca_transformation, train_unsupervised_models, calculate_risk_probabilities, calculate_novascore
from src.fairness import assess_fairness_comprehensive, apply_bias_mitigation_comprehensive
from src.feature_importance import analyze_feature_importance, create_comprehensive_summary_stats
from src.visualizations import *

# Set page configuration
st.set_page_config(
    page_title="Project Nova - NovaScore Pipeline",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply custom CSS
st.markdown(get_custom_css(), unsafe_allow_html=True)

def main():
    """Main Streamlit application"""
    
    # Initialize session state
    initialize_session_state()
    
    # Display header
    display_header()
    
    # Display sidebar
    display_sidebar()
    
    # Create tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = create_tabs()
    
    # Tab 1: Data Upload
    with tab1:
        display_section_header("Data Upload & Validation", "📁")
        
        # Data source selection
        st.markdown("### 🎯 Choose Data Source")
        data_source = st.radio(
            "Select your data source:",
            ["Demo Dataset", "Upload Your Own Data"],
            help="Choose between the Project Nova demo dataset or upload your own data"
        )
        
        df = None
        
        if data_source == "Demo Dataset":
             st.markdown("""
             <div class="info-box" style="color: black;">
                 <h4>🎯 Project Nova Demo Dataset</h4>
                 <p>This demo dataset contains 1,000 randomly selected partner records from a larger simulated dataset including:</p>
                 <ul>
                     <li>Partner demographics (age, gender, region, education)</li>
                     <li>Performance metrics (trips, ratings, income)</li>
                     <li>Financial data (wallet balance, cashouts)</li>
                     <li>Behavioral patterns (surge acceptance, upsells)</li>
                 </ul>
             </div>
             """, unsafe_allow_html=True)
            
        if st.button("🚀 Load Demo Dataset", type="primary"):
                with st.spinner("Loading demo dataset..."):
                    df = load_and_validate_data(use_demo=True)
        
        else:
             st.markdown("""
             <div class="info-box" style="color: black;">
                 <h4>📤 Upload Your Own Data</h4>
                 <p>Upload a CSV or Excel file containing partner information. The dataset should include:</p>
                 <ul>
                     <li>Partner ID and demographic information</li>
                     <li>Performance and financial metrics</li>
                     <li>Any additional features relevant to credit scoring</li>
                 </ul>
             </div>
             """, unsafe_allow_html=True)
            
        uploaded_file = st.file_uploader(
                "Upload your dataset (CSV or Excel)",
                type=['csv', 'xlsx'],
                help="Upload the dataset containing partner information for NovaScore calculation"
            )
            
        if uploaded_file is not None:
                with st.spinner("Loading and analyzing your data..."):
                    df = load_and_validate_data(uploaded_file)
        
        if df is not None:
            st.session_state.data['raw_data'] = df
            st.session_state.pipeline_state['data_loaded'] = True
            
            display_success_message("Data Loaded Successfully! Your data has been loaded and analyzed. You can now proceed to the Quality Assurance tab to continue the NovaScore pipeline.")
            
            # Quick stats
            metrics = {
                "Dataset Size": f"{len(df):,} partners",
                "Features": f"{len(df.columns)} columns",
                "Data Quality": f"{(1 - df.isnull().sum().sum() / (len(df) * len(df.columns))) * 100:.1f}% complete"
            }
            display_metric_cards(metrics, columns=3)
        
        else:
             st.markdown("""
             <div style="color: black;">
                 ℹ️ Ready to Start - Please select a data source above to begin the NovaScore pipeline. The demo dataset is recommended for first-time users.
             </div>
             """, unsafe_allow_html=True)
    
    # Tab 2: Quality Assurance
    with tab2:
        display_section_header("Quality Assurance", "🔍")
        
        if not st.session_state.pipeline_state['data_loaded']:
            st.warning("⚠️ Please upload data first")
        else:
            df = st.session_state.data['raw_data']
            
            if st.button("🚀 Run Quality Assurance", type="primary"):
                # Basic QA checks
                qa_results = {
                    'total_rows': len(df),
                    'total_columns': len(df.columns),
                    'missing_values': df.isnull().sum().sum(),
                    'duplicate_rows': df.duplicated().sum(),
                    'data_types': df.dtypes.to_dict()
                }
                
                # Display QA results
                metrics = {
                    "Total Rows": f"{qa_results['total_rows']:,}",
                    "Total Columns": qa_results['total_columns'],
                    "Missing Values": f"{qa_results['missing_values']:,}",
                    "Duplicate Rows": qa_results['duplicate_rows']
                }
                display_metric_cards(metrics, columns=4)
                
                # Constraint violations check
                st.subheader("⚠️ Constraint Violations")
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
                
                st.session_state.data['qa_results'] = qa_results
                st.session_state.pipeline_state['qa_completed'] = True
                
                display_success_message("Quality assurance completed! Proceed to Feature Engineering tab.")
    
    # Tab 3: Feature Engineering
    with tab3:
        display_section_header("Feature Engineering", "🔧")
        
        if not st.session_state.pipeline_state['qa_completed']:
            st.warning("⚠️ Please complete quality assurance first")
        else:
            df = st.session_state.data['raw_data']
            
            if st.button("🚀 Engineer Features", type="primary"):
                df_engineered = engineer_features(df)
                X_scaled_df, demographic_info, scaler = prepare_modeling_data(df_engineered)
                X_pca_df, pca = apply_pca_transformation(X_scaled_df)
                
                st.session_state.data['df_engineered'] = df_engineered
                st.session_state.data['X_scaled_df'] = X_scaled_df
                st.session_state.data['demographic_info'] = demographic_info
                st.session_state.data['X_pca_df'] = X_pca_df
                st.session_state.data['scaler'] = scaler
                st.session_state.data['pca'] = pca
                st.session_state.pipeline_state['features_engineered'] = True
                
                display_success_message("Feature engineering completed! Proceed to Model Training tab.")
    
    # Tab 4: Model Training
    with tab4:
        display_section_header("Model Training", "🤖")
        
        if not st.session_state.pipeline_state['features_engineered']:
            st.warning("⚠️ Please complete feature engineering first")
        else:
            X_pca_df = st.session_state.data['X_pca_df']
            demographic_info = st.session_state.data['demographic_info']
            
            if st.button("🚀 Train Models & Calculate NovaScore", type="primary"):
                models = train_unsupervised_models(X_pca_df, demographic_info)
                risk_probs = calculate_risk_probabilities(X_pca_df, models)
                novascore_results = calculate_novascore(risk_probs)
                
                st.session_state.data['models'] = models
                st.session_state.data['risk_probs'] = risk_probs
                st.session_state.data['novascore_results'] = novascore_results
                st.session_state.pipeline_state['models_trained'] = True
                
                display_success_message("Models trained and NovaScore calculated! Proceed to Fairness Analysis tab.")
    
    # Tab 5: Fairness Analysis
    with tab5:
        display_section_header("Fairness Analysis & Bias Mitigation", "⚖️")
        
        if not st.session_state.pipeline_state['models_trained']:
            st.warning("⚠️ Please complete model training first")
        else:
            novascore_results = st.session_state.data['novascore_results']
            demographic_info = st.session_state.data['demographic_info']
            X_scaled_df = st.session_state.data['X_scaled_df']
            
            if st.button("🚀 Analyze Fairness & Apply Mitigation", type="primary"):
                fairness_results, overall_fair = assess_fairness_comprehensive(novascore_results, demographic_info)
                
                if not overall_fair:
                    final_results = apply_bias_mitigation_comprehensive(
                        X_scaled_df, demographic_info, novascore_results, fairness_results, overall_fair
                    )
                else:
                    final_results = novascore_results
                
                st.session_state.data['fairness_results'] = fairness_results
                st.session_state.data['final_results'] = final_results
                st.session_state.pipeline_state['fairness_applied'] = True
                st.session_state.pipeline_state['results_generated'] = True
                
                display_success_message("Fairness analysis completed! View final results in the Results tab.")
    
    # Tab 6: Results
    with tab6:
        display_section_header("Final Results", "📊")
        
        if not st.session_state.pipeline_state['results_generated']:
            st.warning("⚠️ Please complete the full pipeline first")
        else:
            final_results = st.session_state.data['final_results']
            demographic_info = st.session_state.data['demographic_info']
            df_engineered = st.session_state.data['df_engineered']
            
            # Final NovaScore summary
            st.subheader("🎯 Final NovaScore Summary")
            
            metrics = {
                "Total Partners": f"{len(final_results['novascore']):,}",
                "Average Score": f"{np.mean(final_results['novascore']):.0f}",
                "Score Range": f"{np.min(final_results['novascore']):.0f} - {np.max(final_results['novascore']):.0f}",
                "Bias Mitigation": "✅ Applied" if final_results.get('bias_mitigation_applied', False) else "❌ Not Needed"
            }
            display_metric_cards(metrics, columns=4)
            
            # Risk distribution
            st.subheader("📊 Risk Distribution")
            risk_dist = final_results['risk_category'].value_counts().sort_index()
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.pie(
                    values=risk_dist.values,
                    names=risk_dist.index,
                    title="Risk Category Distribution",
                    color_discrete_sequence=px.colors.qualitative.Set3
                )
                st.plotly_chart(fig, use_container_width=True, key="final_risk_distribution_pie")
            
            with col2:
                fig = px.bar(
                    x=risk_dist.index,
                    y=risk_dist.values,
                    title="Risk Category Counts",
                    color=risk_dist.index,
                    color_discrete_sequence=px.colors.qualitative.Set3
                )
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, use_container_width=True, key="final_risk_distribution_bar")
            
            # Enhanced score distribution by demographics
            st.subheader("📊 Score Distribution by Demographics")
            
            # Create comprehensive bias analysis plots
            bias_figs = create_bias_analysis_plots(
                st.session_state.data.get('fairness_results', {}), 
                demographic_info, 
                final_results['novascore']
            )
            
            for attr in ['gender', 'region', 'education_level']:
                if attr in demographic_info.columns:
                    st.write(f"**{attr.title()} Analysis**")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        if f"{attr}_box" in bias_figs:
                            st.plotly_chart(bias_figs[f"{attr}_box"], use_container_width=True, key=f"bias_{attr}_box")
                    
                    with col2:
                        if f"{attr}_violin" in bias_figs:
                            st.plotly_chart(bias_figs[f"{attr}_violin"], use_container_width=True, key=f"bias_{attr}_violin")
                    
                    # Statistical summary by group
                    plot_df = pd.DataFrame({
                        'NovaScore': final_results['novascore'],
                        attr: demographic_info[attr]
                    })
                    
                    group_stats = plot_df.groupby(attr)['NovaScore'].agg([
                        'count', 'mean', 'std', 'min', 'max'
                    ]).round(2)
                    
                    st.write(f"**Statistical Summary by {attr.title()}:**")
                    st.dataframe(group_stats, use_container_width=True)
            
            # Download results
            st.subheader("💾 Download Results")
            
            # Prepare final dataset
            final_df = df_engineered.copy()
            final_df['NovaScore'] = final_results['novascore']
            final_df['RiskCategory'] = final_results['risk_category']
            
            csv = final_df.to_csv(index=False)
            
            st.download_button(
                label="📥 Download Complete Results (CSV)",
                data=csv,
                file_name="novascore_results.csv",
                mime="text/csv",
                help="Download the complete dataset with NovaScore and risk categories"
            )
            
            # Comprehensive Summary Statistics (following notebook methodology)
            try:
                comprehensive_stats = create_comprehensive_summary_stats(
                    final_results['novascore'], 
                    final_results['risk_category']
                )
            except Exception as e:
                st.warning(f"Could not generate comprehensive statistics: {str(e)}")
                
                # Fallback to basic statistics
                st.subheader("📈 Summary Statistics")
                
                summary_stats = pd.DataFrame({
                    'Metric': ['Total Partners', 'Average Score', 'Median Score', 'Standard Deviation', 
                              'High Risk %', 'Medium Risk %', 'Low Risk %', 'Very Low Risk %'],
                    'Value': [
                        f"{len(final_results['novascore']):,}",
                        f"{np.mean(final_results['novascore']):.1f}",
                        f"{np.median(final_results['novascore']):.1f}",
                        f"{np.std(final_results['novascore']):.1f}",
                        f"{(final_results['risk_category'] == 'High Risk').mean() * 100:.1f}%",
                        f"{(final_results['risk_category'] == 'Medium Risk').mean() * 100:.1f}%",
                        f"{(final_results['risk_category'] == 'Low Risk').mean() * 100:.1f}%",
                        f"{(final_results['risk_category'] == 'Very Low Risk').mean() * 100:.1f}%"
                    ]
                })
                
                st.dataframe(summary_stats, use_container_width=True)
            
            # Feature Importance Analysis (following notebook methodology)
            if 'X_scaled_df' in st.session_state.data:
                X_scaled_df = st.session_state.data['X_scaled_df']
                nova_scores = final_results['novascore']
                
                try:
                    # Use proper feature importance analysis following notebook methodology
                    importance_results = analyze_feature_importance(X_scaled_df, nova_scores, top_n=15)
                    
                except Exception as e:
                    st.warning(f"Could not generate feature importance: {str(e)}")
            
            # Model Performance Metrics
            st.subheader("📈 Model Performance Metrics")
            
            if 'models' in st.session_state.data:
                models = st.session_state.data['models']
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    if 'kmeans' in models:
                        try:
                            from sklearn.metrics import silhouette_score
                            silhouette_avg = silhouette_score(
                                st.session_state.data['X_pca_df'], 
                                models['kmeans'].labels_
                            )
                            st.metric("Clustering Silhouette Score", f"{silhouette_avg:.3f}")
                        except Exception as e:
                            st.metric("Clustering Silhouette Score", "N/A")
                
                with col2:
                    if 'isolation_forest' in models:
                        try:
                            anomaly_scores = models['isolation_forest'].decision_function(
                                st.session_state.data['X_pca_df']
                            )
                            st.metric("Anomaly Detection Score", f"{np.mean(anomaly_scores):.3f}")
                        except Exception as e:
                            st.metric("Anomaly Detection Score", "N/A")
                
                with col3:
                    try:
                        score_std = np.std(final_results['novascore'])
                        st.metric("Score Standard Deviation", f"{score_std:.1f}")
                    except Exception as e:
                        st.metric("Score Standard Deviation", "N/A")
            
            # Risk Distribution Analysis
            st.subheader("📊 Comprehensive Risk Analysis")
            
            risk_analysis_figs = create_risk_distribution_analysis(final_results)
            
            col1, col2 = st.columns(2)
            
            with col1:
                if 'score_histogram' in risk_analysis_figs:
                    st.plotly_chart(risk_analysis_figs['score_histogram'], use_container_width=True, key="final_score_histogram")
            
            with col2:
                if 'risk_pie' in risk_analysis_figs:
                    st.plotly_chart(risk_analysis_figs['risk_pie'], use_container_width=True, key="final_risk_pie")
            
            if 'risk_box' in risk_analysis_figs:
                st.plotly_chart(risk_analysis_figs['risk_box'], use_container_width=True, key="final_risk_box")
            
            # Cluster Visualization
            if 'X_pca_df' in st.session_state.data and 'models' in st.session_state.data:
                st.subheader("🎯 Cluster Visualization")
                
                X_pca_df = st.session_state.data['X_pca_df']
                models = st.session_state.data['models']
                
                if 'kmeans' in models:
                    cluster_fig = create_cluster_visualization(
                        X_pca_df, 
                        models['kmeans'].labels_,
                        "Partner Clusters in 2D Space"
                    )
                    if cluster_fig:
                        st.plotly_chart(cluster_fig, use_container_width=True, key="cluster_visualization")
            
            display_success_message("NovaScore pipeline completed successfully!")

if __name__ == "__main__":
    main()
