"""
Modeling Module
===============

Core modeling functions for unsupervised learning and NovaScore calculation.
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from scipy import stats
from src.visualizations import *
from src.streamlit_utils import *

def apply_pca_transformation(X_scaled_df):
    """Apply PCA transformation following comprehensive notebook methodology"""
    st.subheader("🔄 Comprehensive PCA Transformation")
    
    with st.spinner("Applying PCA transformation following notebook methodology..."):
        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # 1. PCA Analysis (following notebook methodology)
        status_text.text("🔍 Analyzing optimal PCA components...")
        progress_bar.progress(20)
        
        # Apply PCA with comprehensive analysis
        pca = PCA(n_components=0.95, random_state=42)  # Retain 95% variance
        X_pca = pca.fit_transform(X_scaled_df)
        
        # Create PCA DataFrame
        pca_columns = [f'PC{i+1}' for i in range(X_pca.shape[1])]
        X_pca_df = pd.DataFrame(X_pca, columns=pca_columns, index=X_scaled_df.index)
        
        st.success(f"✅ PCA applied: {X_scaled_df.shape[1]} → {X_pca.shape[1]} components")
        
        # Enhanced metrics display
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Original Features", X_scaled_df.shape[1])
        with col2:
            st.metric("PCA Components", X_pca.shape[1])
        with col3:
            st.metric("Variance Retained", f"{pca.explained_variance_ratio_.sum():.1%}")
        with col4:
            st.metric("Dimensionality Reduction", f"{((X_scaled_df.shape[1] - X_pca.shape[1]) / X_scaled_df.shape[1] * 100):.1f}%")
        
        # 2. Comprehensive PCA Analysis (following notebook methodology)
        status_text.text("📊 Analyzing PCA components...")
        progress_bar.progress(50)
        
        # Explained variance analysis
        st.subheader("📈 PCA Explained Variance Analysis")
        
        # Individual component variance
        component_variance = pd.DataFrame({
            'Component': pca_columns,
            'Explained_Variance_Ratio': pca.explained_variance_ratio_,
            'Cumulative_Variance': np.cumsum(pca.explained_variance_ratio_)
        })
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Individual Component Variance:**")
            st.dataframe(component_variance.head(10), use_container_width=True)
        
        with col2:
            st.write("**Top 5 Most Important Components:**")
            top_components = component_variance.head(5)
            st.dataframe(top_components, use_container_width=True)
        
        # 3. Visualization (preserving good-looking graphs)
        status_text.text("📊 Creating visualizations...")
        progress_bar.progress(80)
        
        # Plot explained variance (enhanced)
        fig = create_pca_variance_plots(pca)
        st.pyplot(fig)
        
        # 4. Component Analysis (following notebook methodology)
        status_text.text("🔬 Analyzing component characteristics...")
        progress_bar.progress(90)
        
        # Feature importance in PCA components
        st.subheader("🔍 Feature Importance in PCA Components")
        
        # Get feature loadings for first few components
        feature_loadings = pd.DataFrame(
            pca.components_[:5].T,  # First 5 components
            columns=[f'PC{i+1}' for i in range(5)],
            index=X_scaled_df.columns
        )
        
        # Show top features for each component
        st.write("**Top Features by Component:**")
        for i, col in enumerate(feature_loadings.columns):
            top_features = feature_loadings[col].abs().nlargest(5)
            st.write(f"**{col}:** {', '.join(top_features.index.tolist())}")
        
        # 5. Dimensionality Analysis (following notebook methodology)
        status_text.text("📏 Analyzing dimensionality reduction...")
        progress_bar.progress(100)
        
        # Dimensionality reduction analysis
        st.subheader("📊 Dimensionality Reduction Analysis")
        
        reduction_metrics = {
            'Original_Dimensions': X_scaled_df.shape[1],
            'Reduced_Dimensions': X_pca.shape[1],
            'Reduction_Percentage': f"{((X_scaled_df.shape[1] - X_pca.shape[1]) / X_scaled_df.shape[1] * 100):.1f}%",
            'Variance_Retained': f"{pca.explained_variance_ratio_.sum() * 100:.1f}%",
            'Compression_Ratio': f"{X_scaled_df.shape[1] / X_pca.shape[1]:.1f}:1"
        }
        
        metrics_df = pd.DataFrame(list(reduction_metrics.items()), 
                                 columns=['Metric', 'Value'])
        st.dataframe(metrics_df, use_container_width=True)
        
        # Information loss analysis
        st.write("**Information Loss Analysis:**")
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Information Retained", f"{pca.explained_variance_ratio_.sum() * 100:.1f}%")
        with col2:
            st.metric("Information Lost", f"{(1 - pca.explained_variance_ratio_.sum()) * 100:.1f}%")
        
        status_text.text("PCA transformation complete!")
        
        return X_pca_df, pca

def train_unsupervised_models(X_pca_df, demographic_info):
    """Train unsupervised models following comprehensive notebook methodology"""
    st.subheader("🤖 Comprehensive Unsupervised Model Training")
    
    with st.spinner("Training unsupervised models following notebook methodology..."):
        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        models = {}
        
        # 1. Isolation Forest for Anomaly Detection (following notebook methodology)
        status_text.text("🌲 Training Isolation Forest for anomaly detection...")
        progress_bar.progress(20)
        
        st.write("**Isolation Forest Configuration:**")
        isolation_forest = IsolationForest(
            contamination=0.1,  # 10% contamination rate
            random_state=42,
            n_estimators=100,   # 100 trees for robust detection
            max_samples='auto',
            max_features=1.0,
            bootstrap=False
        )
        isolation_forest.fit(X_pca_df.values)
        models['isolation_forest'] = isolation_forest
        
        # Analyze anomaly detection results
        anomaly_scores = isolation_forest.decision_function(X_pca_df.values)
        anomaly_predictions = isolation_forest.predict(X_pca_df.values)
        
        st.write(f"   ✅ Isolation Forest trained with {isolation_forest.n_estimators} estimators")
        st.write(f"   • Anomaly scores range: {anomaly_scores.min():.3f} to {anomaly_scores.max():.3f}")
        st.write(f"   • Anomalies detected: {(anomaly_predictions == -1).sum()} ({(anomaly_predictions == -1).mean()*100:.1f}%)")
        
        # 2. Comprehensive K-Means Clustering (following notebook methodology)
        status_text.text("🎯 Finding optimal number of clusters...")
        progress_bar.progress(40)
        
        st.write("**K-Means Clustering Analysis:**")
        k_range = range(2, 11)  # Extended range for better analysis
        silhouette_scores = []
        davies_bouldin_scores = []
        calinski_harabasz_scores = []
        
        # Comprehensive clustering evaluation
        for k in k_range:
            kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=20, max_iter=300)
            labels = kmeans_temp.fit_predict(X_pca_df.values)
            
            # Multiple evaluation metrics
            sil_score = silhouette_score(X_pca_df.values, labels)
            db_score = davies_bouldin_score(X_pca_df.values, labels)
            ch_score = calinski_harabasz_score(X_pca_df.values, labels)
            
            silhouette_scores.append(sil_score)
            davies_bouldin_scores.append(db_score)
            calinski_harabasz_scores.append(ch_score)
        
        # Find optimal k using multiple criteria
        optimal_k_sil = k_range[np.argmax(silhouette_scores)]
        optimal_k_db = k_range[np.argmin(davies_bouldin_scores)]
        optimal_k_ch = k_range[np.argmax(calinski_harabasz_scores)]
        
        # Use silhouette score as primary criterion (following notebook approach)
        optimal_k = optimal_k_sil
        
        st.write(f"   ✅ Optimal clusters found: k={optimal_k}")
        st.write(f"   • Silhouette Score: {max(silhouette_scores):.3f}")
        st.write(f"   • Davies-Bouldin Score: {min(davies_bouldin_scores):.3f}")
        st.write(f"   • Calinski-Harabasz Score: {max(calinski_harabasz_scores):.3f}")
        
        # 3. Train Final K-Means Model (following notebook methodology)
        status_text.text("🎯 Training final K-Means model...")
        progress_bar.progress(60)
        
        kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=20, max_iter=300)
        kmeans.fit(X_pca_df.values)
        models['kmeans'] = kmeans
        
        # Analyze clustering results
        cluster_labels = kmeans.labels_
        cluster_centers = kmeans.cluster_centers_
        inertia = kmeans.inertia_
        
        st.write(f"   ✅ K-Means trained with k={optimal_k}")
        st.write(f"   • Inertia: {inertia:.2f}")
        st.write(f"   • Cluster sizes: {np.bincount(cluster_labels)}")
        
        # 4. Comprehensive Model Evaluation (following notebook methodology)
        status_text.text("📊 Evaluating model performance...")
        progress_bar.progress(80)
        
        # Final evaluation metrics
        final_silhouette = silhouette_score(X_pca_df.values, cluster_labels)
        final_db = davies_bouldin_score(X_pca_df.values, cluster_labels)
        final_ch = calinski_harabasz_score(X_pca_df.values, cluster_labels)
        
        st.success(f"✅ Models trained successfully!")
        
        # Enhanced metrics display
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Optimal Clusters", optimal_k)
        with col2:
            st.metric("Silhouette Score", f"{final_silhouette:.3f}")
        with col3:
            st.metric("Davies-Bouldin", f"{final_db:.3f}")
        with col4:
            st.metric("Calinski-Harabasz", f"{final_ch:.3f}")
        
        # 5. Comprehensive Visualization (preserving good-looking graphs)
        status_text.text("📊 Creating comprehensive visualizations...")
        progress_bar.progress(90)
        
        # Multi-metric clustering evaluation plot
        fig = create_clustering_evaluation_plots(k_range, silhouette_scores, davies_bouldin_scores, 
                                               calinski_harabasz_scores, optimal_k, np.bincount(cluster_labels))
        st.pyplot(fig)
        
        # 6. Model Performance Summary (following notebook methodology)
        status_text.text("📋 Generating model performance summary...")
        progress_bar.progress(100)
        
        # Model performance summary
        st.subheader("📊 Model Performance Summary")
        
        performance_summary = pd.DataFrame({
            'Metric': ['Silhouette Score', 'Davies-Bouldin Score', 'Calinski-Harabasz Score', 
                      'Inertia', 'Number of Clusters', 'Anomaly Detection Rate'],
            'Value': [f"{final_silhouette:.3f}", f"{final_db:.3f}", f"{final_ch:.3f}", 
                     f"{inertia:.2f}", f"{optimal_k}", f"{(anomaly_predictions == -1).mean()*100:.1f}%"],
            'Interpretation': [
                'Higher is better (0.5+ is good)',
                'Lower is better (<1.0 is good)',
                'Higher is better',
                'Lower is better',
                'Optimal based on silhouette score',
                'Percentage of data points flagged as anomalies'
            ]
        })
        
        st.dataframe(performance_summary, use_container_width=True)
        
        # Cluster characteristics analysis
        st.subheader("🔍 Cluster Characteristics Analysis")
        
        cluster_analysis = pd.DataFrame({
            'Cluster': range(optimal_k),
            'Size': np.bincount(cluster_labels),
            'Percentage': (np.bincount(cluster_labels) / len(X_pca_df) * 100).round(1),
            'Center_Distance_Mean': [np.mean(np.linalg.norm(X_pca_df.values[cluster_labels == i] - cluster_centers[i], axis=1)) 
                                   for i in range(optimal_k)]
        })
        
        st.dataframe(cluster_analysis, use_container_width=True)
        
        status_text.text("Model training complete!")
        
        return models

def calculate_risk_probabilities(X_pca_df, models):
    """Calculate risk probabilities from ensemble of models following comprehensive notebook methodology"""
    st.subheader("📊 Comprehensive Risk Probability Calculation")
    
    with st.spinner("Calculating comprehensive risk probabilities following notebook methodology..."):
        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # 1. Anomaly Detection Risk Calculation (following notebook methodology)
        status_text.text("🌲 Calculating anomaly-based risk probabilities...")
        progress_bar.progress(25)
        
        # Get anomaly scores (higher = more normal = lower risk)
        anomaly_scores = models['isolation_forest'].decision_function(X_pca_df.values)
        anomaly_predictions = models['isolation_forest'].predict(X_pca_df.values)
        
        # Convert to risk probability (higher = higher risk)
        # Invert and normalize anomaly scores
        anomaly_risk = MinMaxScaler().fit_transform((-anomaly_scores).reshape(-1, 1)).flatten()
        
        st.write(f"   ✅ Anomaly risk calculated for {len(anomaly_scores)} samples")
        st.write(f"   • Anomaly scores range: {anomaly_scores.min():.3f} to {anomaly_scores.max():.3f}")
        st.write(f"   • Anomaly risk range: {anomaly_risk.min():.3f} to {anomaly_risk.max():.3f}")
        st.write(f"   • Anomalies detected: {(anomaly_predictions == -1).sum()} ({(anomaly_predictions == -1).mean()*100:.1f}%)")
        
        # 2. Clustering-based Risk Calculation (following notebook methodology)
        status_text.text("🎯 Calculating cluster-based risk probabilities...")
        progress_bar.progress(50)
        
        # Get cluster assignments and distances
        cluster_labels = models['kmeans'].predict(X_pca_df.values)
        cluster_distances = models['kmeans'].transform(X_pca_df.values)  # distances to each centroid
        min_distances = np.min(cluster_distances, axis=1)
        
        # Convert distances to risk probabilities (higher distance = higher risk)
        cluster_risk = MinMaxScaler().fit_transform(min_distances.reshape(-1, 1)).flatten()
        
        st.write(f"   ✅ Cluster risk calculated for {len(cluster_labels)} samples")
        st.write(f"   • Cluster distances range: {min_distances.min():.3f} to {min_distances.max():.3f}")
        st.write(f"   • Cluster risk range: {cluster_risk.min():.3f} to {cluster_risk.max():.3f}")
        st.write(f"   • Cluster distribution: {np.bincount(cluster_labels)}")
        
        # 3. Ensemble Risk Calculation (following notebook methodology)
        status_text.text("⚖️ Calculating ensemble risk probabilities...")
        progress_bar.progress(75)
        
        # Weighted ensemble of risk probabilities (following notebook approach)
        # Anomaly detection gets higher weight as it's more robust for credit risk
        ensemble_risk_probs = (anomaly_risk * 0.6 + cluster_risk * 0.4)
        
        st.write(f"   ✅ Ensemble risk calculated")
        st.write(f"   • Ensemble risk range: {ensemble_risk_probs.min():.3f} to {ensemble_risk_probs.max():.3f}")
        st.write(f"   • Mean ensemble risk: {ensemble_risk_probs.mean():.3f}")
        st.write(f"   • Risk distribution: {np.percentile(ensemble_risk_probs, [25, 50, 75])}")
        
        # 4. Risk Analysis and Validation (following notebook methodology)
        status_text.text("🔍 Analyzing risk distribution and validation...")
        progress_bar.progress(90)
        
        # Risk distribution analysis
        risk_quartiles = np.percentile(ensemble_risk_probs, [25, 50, 75, 90, 95])
        
        st.subheader("📊 Risk Distribution Analysis")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("25th Percentile", f"{risk_quartiles[0]:.3f}")
        with col2:
            st.metric("50th Percentile (Median)", f"{risk_quartiles[1]:.3f}")
        with col3:
            st.metric("75th Percentile", f"{risk_quartiles[2]:.3f}")
        with col4:
            st.metric("95th Percentile", f"{risk_quartiles[4]:.3f}")
        
        # Risk category distribution
        risk_categories = pd.cut(ensemble_risk_probs, 
                               bins=[0, 0.25, 0.5, 0.75, 1.0], 
                               labels=['Low Risk', 'Medium Risk', 'High Risk', 'Very High Risk'],
                               include_lowest=True)
        
        risk_dist = risk_categories.value_counts().sort_index()
        
        st.subheader("📊 Risk Category Distribution")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Risk Category Counts:**")
            risk_count_df = pd.DataFrame({
                'Risk Category': risk_dist.index,
                'Count': risk_dist.values,
                'Percentage': (risk_dist.values / len(ensemble_risk_probs) * 100).round(1)
            })
            st.dataframe(risk_count_df, use_container_width=True)
        
        with col2:
            # Risk distribution pie chart
            fig = px.pie(
                values=risk_dist.values,
                names=risk_dist.index,
                title="Risk Category Distribution",
                color_discrete_sequence=px.colors.qualitative.Set3
            )
            st.plotly_chart(fig, use_container_width=True, key="risk_probability_distribution_pie")
        
        # 5. Model Performance Metrics (following notebook methodology)
        status_text.text("📈 Calculating model performance metrics...")
        progress_bar.progress(100)
        
        # Calculate additional performance metrics
        risk_std = np.std(ensemble_risk_probs)
        risk_skewness = stats.skew(ensemble_risk_probs)
        risk_kurtosis = stats.kurtosis(ensemble_risk_probs)
        
        st.subheader("📊 Model Performance Metrics")
        
        performance_metrics = pd.DataFrame({
            'Metric': ['Mean Risk', 'Standard Deviation', 'Skewness', 'Kurtosis', 
                      'Min Risk', 'Max Risk', 'Risk Range'],
            'Value': [f"{ensemble_risk_probs.mean():.3f}", f"{risk_std:.3f}", 
                     f"{risk_skewness:.3f}", f"{risk_kurtosis:.3f}",
                     f"{ensemble_risk_probs.min():.3f}", f"{ensemble_risk_probs.max():.3f}",
                     f"{ensemble_risk_probs.max() - ensemble_risk_probs.min():.3f}"],
            'Interpretation': [
                'Average risk level across all samples',
                'Risk variability (higher = more diverse risk levels)',
                'Risk distribution asymmetry (0 = symmetric)',
                'Risk distribution tail heaviness (3 = normal)',
                'Lowest risk level detected',
                'Highest risk level detected',
                'Total risk range span'
            ]
        })
        
        st.dataframe(performance_metrics, use_container_width=True)
        
        # Risk correlation analysis
        st.subheader("📈 Risk Component Correlation Analysis")
        
        risk_correlation = pd.DataFrame({
            'Anomaly_Risk': anomaly_risk,
            'Cluster_Risk': cluster_risk,
            'Ensemble_Risk': ensemble_risk_probs
        }).corr()
        
        st.write("**Risk Component Correlations:**")
        st.dataframe(risk_correlation.round(3), use_container_width=True)
        
        # Risk distribution histogram
        fig = create_risk_probability_histogram(ensemble_risk_probs)
        st.plotly_chart(fig, use_container_width=True, key="risk_distribution_histogram")
        
        st.success("✅ Comprehensive risk probabilities calculated successfully!")
        
        return {
            'ensemble_risk_prob': ensemble_risk_probs,
            'anomaly_prob': anomaly_risk,
            'cluster_risk_prob': cluster_risk,
            'cluster_labels': cluster_labels,
            'anomaly_scores': anomaly_scores,
            'risk_categories': risk_categories,
            'performance_metrics': performance_metrics
        }

def calculate_novascore(risk_probs, scale_min=300, scale_max=850):
    """Convert risk probability to NovaScore scale following comprehensive notebook methodology"""
    st.subheader("🎯 Comprehensive NovaScore Calculation")
    
    with st.spinner("Calculating comprehensive NovaScore following notebook methodology..."):
        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # 1. NovaScore Calculation (following notebook methodology)
        status_text.text("🎯 Converting risk probabilities to NovaScore scale...")
        progress_bar.progress(25)
        
        # Convert risk probability to NovaScore (higher risk = lower score)
        ensemble_risk = risk_probs['ensemble_risk_prob']
        novascore = scale_min + (1 - ensemble_risk) * (scale_max - scale_min)
        
        st.write(f"   ✅ NovaScore calculated for {len(novascore)} samples")
        st.write(f"   • Score range: {novascore.min():.0f} - {novascore.max():.0f}")
        st.write(f"   • Mean score: {novascore.mean():.0f}")
        st.write(f"   • Score scale: {scale_min} - {scale_max}")
        
        # 2. Risk Category Assignment (following notebook methodology)
        status_text.text("📊 Assigning risk categories...")
        progress_bar.progress(50)
        
        # Create risk categories using quantiles for balanced buckets (following notebook approach)
        risk_categories = pd.cut(
            novascore,
            bins=[0, 500, 650, 750, 1000],
            labels=['High Risk', 'Medium Risk', 'Low Risk', 'Very Low Risk'],
            include_lowest=True
        )
        
        st.write(f"   ✅ Risk categories assigned")
        st.write(f"   • Category distribution: {risk_categories.value_counts().to_dict()}")
        
        # 3. Comprehensive Score Analysis (following notebook methodology)
        status_text.text("📈 Analyzing score distribution...")
        progress_bar.progress(75)
        
        # Calculate comprehensive statistics
        score_stats = {
            'count': len(novascore),
            'mean': novascore.mean(),
            'std': novascore.std(),
            'min': novascore.min(),
            'max': novascore.max(),
            'median': np.median(novascore),
            'q25': np.percentile(novascore, 25),
            'q75': np.percentile(novascore, 75),
            'q90': np.percentile(novascore, 90),
            'q95': np.percentile(novascore, 95),
            'skewness': stats.skew(novascore),
            'kurtosis': stats.kurtosis(novascore)
        }
        
        st.success("✅ NovaScore calculated successfully!")
        
        # Enhanced metrics display
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Min Score", f"{score_stats['min']:.0f}")
        with col2:
            st.metric("Mean Score", f"{score_stats['mean']:.0f}")
        with col3:
            st.metric("Max Score", f"{score_stats['max']:.0f}")
        with col4:
            st.metric("Std Dev", f"{score_stats['std']:.0f}")
        
        # Additional comprehensive statistics
        st.subheader("📊 Comprehensive Score Distribution Analysis")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("25th Percentile", f"{score_stats['q25']:.0f}")
        with col2:
            st.metric("50th Percentile (Median)", f"{score_stats['median']:.0f}")
        with col3:
            st.metric("75th Percentile", f"{score_stats['q75']:.0f}")
        with col4:
            st.metric("95th Percentile", f"{score_stats['q95']:.0f}")
        
        # Score quality metrics
        st.subheader("📊 Score Quality Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Skewness", f"{score_stats['skewness']:.3f}")
        with col2:
            st.metric("Kurtosis", f"{score_stats['kurtosis']:.3f}")
        with col3:
            st.metric("Score Range", f"{score_stats['max'] - score_stats['min']:.0f}")
        with col4:
            st.metric("Coefficient of Variation", f"{score_stats['std'] / score_stats['mean']:.3f}")
        
        # 4. Risk Category Analysis (following notebook methodology)
        status_text.text("📊 Analyzing risk category distribution...")
        progress_bar.progress(90)
        
        # Risk distribution analysis
        risk_dist = risk_categories.value_counts().sort_index()
        
        st.subheader("📊 Risk Category Distribution")
        
        # Risk category statistics
        risk_stats = pd.DataFrame({
            'Risk Category': risk_dist.index,
            'Count': risk_dist.values,
            'Percentage': (risk_dist.values / len(novascore) * 100).round(1),
            'Mean Score': [novascore[risk_categories == cat].mean() for cat in risk_dist.index],
            'Score Range': [f"{novascore[risk_categories == cat].min():.0f}-{novascore[risk_categories == cat].max():.0f}" 
                          for cat in risk_dist.index]
        })
        
        st.dataframe(risk_stats, use_container_width=True)
        
        # 5. Comprehensive Visualizations (preserving good-looking graphs)
        status_text.text("📊 Creating comprehensive visualizations...")
        progress_bar.progress(100)
        
        # Risk category distribution charts
        col1, col2 = st.columns(2)
        
        with col1:
            fig = px.pie(
                values=risk_dist.values,
                names=risk_dist.index,
                title="Risk Category Distribution",
                color_discrete_sequence=px.colors.qualitative.Set3
            )
            st.plotly_chart(fig, use_container_width=True, key="novascore_risk_distribution_pie")
        
        with col2:
            fig = px.bar(
                x=risk_dist.index,
                y=risk_dist.values,
                title="Risk Category Counts",
                color=risk_dist.index,
                color_discrete_sequence=px.colors.qualitative.Set3
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True, key="novascore_risk_distribution_bar")
        
        # Score distribution histogram with enhanced features
        fig_hist = create_enhanced_score_histogram(novascore, score_stats)
        st.plotly_chart(fig_hist, use_container_width=True, key="score_distribution_histogram")
        
        # Score vs Risk Category box plot
        plot_df = pd.DataFrame({
            'NovaScore': novascore,
            'RiskCategory': risk_categories
        })
        
        fig_box = px.box(
            plot_df,
            x='RiskCategory',
            y='NovaScore',
            title="NovaScore Distribution by Risk Category",
            color='RiskCategory',
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        st.plotly_chart(fig_box, use_container_width=True, key="score_risk_category_box")
        
        # 6. Score Validation and Quality Assessment (following notebook methodology)
        st.subheader("🔍 Score Validation and Quality Assessment")
        
        # Score distribution normality test
        try:
            shapiro_stat, shapiro_p = stats.shapiro(novascore)
            is_normal = shapiro_p > 0.05
        except:
            shapiro_stat, shapiro_p = 0, 0
            is_normal = False
        
        # Score stability analysis
        score_cv = score_stats['std'] / score_stats['mean']
        score_stability = "Stable" if score_cv < 0.3 else "Moderate" if score_cv < 0.5 else "Variable"
        
        validation_metrics = pd.DataFrame({
            'Validation Metric': ['Normality Test (Shapiro-Wilk)', 'P-value', 'Distribution Type', 
                                'Coefficient of Variation', 'Score Stability', 'Score Range Coverage'],
            'Value': [f"{shapiro_stat:.3f}", f"{shapiro_p:.3f}", 
                     "Normal" if is_normal else "Non-normal",
                     f"{score_cv:.3f}", score_stability,
                     f"{(score_stats['max'] - score_stats['min']) / (scale_max - scale_min) * 100:.1f}%"],
            'Interpretation': [
                'Higher is better for normality',
                '>0.05 indicates normal distribution',
                'Distribution shape assessment',
                'Lower is better for stability',
                'Score consistency assessment',
                'Percentage of available score range used'
            ]
        })
        
        st.dataframe(validation_metrics, use_container_width=True)
        
        # 7. Business Impact Analysis (following notebook methodology)
        st.subheader("💼 Business Impact Analysis")
        
        # Credit decision thresholds
        high_risk_threshold = 500
        medium_risk_threshold = 650
        low_risk_threshold = 750
        
        high_risk_count = (novascore < high_risk_threshold).sum()
        medium_risk_count = ((novascore >= high_risk_threshold) & (novascore < medium_risk_threshold)).sum()
        low_risk_count = ((novascore >= medium_risk_threshold) & (novascore < low_risk_threshold)).sum()
        very_low_risk_count = (novascore >= low_risk_threshold).sum()
        
        business_impact = pd.DataFrame({
            'Credit Decision': ['Decline', 'High Interest', 'Standard Rate', 'Preferred Rate'],
            'Score Range': ['<500', '500-649', '650-749', '750+'],
            'Count': [high_risk_count, medium_risk_count, low_risk_count, very_low_risk_count],
            'Percentage': [high_risk_count/len(novascore)*100, medium_risk_count/len(novascore)*100, 
                          low_risk_count/len(novascore)*100, very_low_risk_count/len(novascore)*100]
        })
        
        st.dataframe(business_impact, use_container_width=True)
        
        status_text.text("NovaScore calculation complete!")
        
        return {
            'novascore': novascore,
            'risk_category': risk_categories,
            'ensemble_risk_prob': ensemble_risk,
            'anomaly_risk_prob': risk_probs['anomaly_prob'],
            'cluster_risk_prob': risk_probs['cluster_risk_prob'],
            'cluster_labels': risk_probs['cluster_labels'],
            'anomaly_scores': risk_probs['anomaly_scores'],
            'score_stats': score_stats,
            'business_impact': business_impact
        }
