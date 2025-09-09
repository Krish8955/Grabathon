"""
Visualization Functions for Project Nova
========================================

All visualization functions for the Project Nova Streamlit application.
"""

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.figure_factory as ff
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np

def create_correlation_heatmap(df, title="Feature Correlation Matrix"):
    """Create interactive correlation heatmap"""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) < 2:
        return None
    
    corr_matrix = df[numeric_cols].corr()
    
    fig = px.imshow(
        corr_matrix,
        title=title,
        color_continuous_scale='RdBu_r',
        aspect='auto',
        text_auto=True
    )
    fig.update_layout(
        width=800,
        height=600,
        font=dict(size=10)
    )
    return fig

def create_distribution_plots(df, columns=None, title="Feature Distributions"):
    """Create distribution plots for selected columns"""
    if columns is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        columns = numeric_cols[:6]  # Limit to 6 columns for readability
    
    fig = make_subplots(
        rows=2, cols=3,
        subplot_titles=columns,
        specs=[[{"secondary_y": False}] * 3] * 2
    )
    
    for i, col in enumerate(columns):
        row = (i // 3) + 1
        col_pos = (i % 3) + 1
        
        fig.add_trace(
            go.Histogram(x=df[col], name=col, showlegend=False),
            row=row, col=col_pos
        )
    
    fig.update_layout(
        title=title,
        height=600,
        showlegend=False
    )
    
    return fig

def create_demographic_analysis(df, demographic_cols):
    """Create demographic analysis visualizations"""
    figs = {}
    
    for col in demographic_cols:
        if col in df.columns:
            # Count plot
            counts = df[col].value_counts()
            fig = px.bar(
                x=counts.index,
                y=counts.values,
                title=f"{col.title()} Distribution",
                labels={'x': col.title(), 'y': 'Count'},
                color=counts.values,
                color_continuous_scale='viridis'
            )
            fig.update_layout(showlegend=False)
            figs[f"{col}_count"] = fig
            
            # Pie chart
            fig_pie = px.pie(
                values=counts.values,
                names=counts.index,
                title=f"{col.title()} Distribution (Percentage)"
            )
            figs[f"{col}_pie"] = fig_pie
    
    return figs

def create_feature_importance_plot(feature_importance, feature_names, title="Feature Importance"):
    """Create feature importance visualization"""
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=True)
    
    fig = px.bar(
        importance_df,
        x='importance',
        y='feature',
        orientation='h',
        title=title,
        color='importance',
        color_continuous_scale='viridis'
    )
    fig.update_layout(height=400)
    return fig

def create_bias_analysis_plots(fairness_results, demographic_info, nova_scores):
    """Create comprehensive bias analysis visualizations"""
    figs = {}
    
    for attr in ['gender', 'region', 'education_level']:
        if attr in demographic_info.columns:
            # Box plot of scores by demographic group
            plot_df = pd.DataFrame({
                'NovaScore': nova_scores,
                attr: demographic_info[attr]
            })
            
            fig = px.box(
                plot_df,
                x=attr,
                y='NovaScore',
                title=f"NovaScore Distribution by {attr.title()}",
                color=attr,
                points='all'
            )
            figs[f"{attr}_box"] = fig
            
            # Violin plot for better distribution visualization
            fig_violin = px.violin(
                plot_df,
                x=attr,
                y='NovaScore',
                title=f"NovaScore Distribution (Violin) by {attr.title()}",
                color=attr,
                box=True
            )
            figs[f"{attr}_violin"] = fig_violin
    
    return figs

def create_cluster_visualization(X_pca_df, cluster_labels, title="Cluster Visualization"):
    """Create 2D cluster visualization using PCA"""
    if X_pca_df.shape[1] < 2:
        return None
    
    plot_df = pd.DataFrame({
        'PC1': X_pca_df.iloc[:, 0],
        'PC2': X_pca_df.iloc[:, 1],
        'Cluster': cluster_labels
    })
    
    fig = px.scatter(
        plot_df,
        x='PC1',
        y='PC2',
        color='Cluster',
        title=title,
        opacity=0.7,
        size_max=10
    )
    fig.update_layout(height=500)
    return fig

def create_risk_distribution_analysis(novascore_results):
    """Create comprehensive risk distribution analysis"""
    figs = {}
    
    # Score distribution histogram
    fig_hist = px.histogram(
        x=novascore_results['novascore'],
        nbins=50,
        title="NovaScore Distribution",
        labels={'x': 'NovaScore', 'y': 'Frequency'},
        color_discrete_sequence=['#1f77b4']
    )
    fig_hist.add_vline(x=np.mean(novascore_results['novascore']), 
                      line_dash="dash", line_color="red",
                      annotation_text=f"Mean: {np.mean(novascore_results['novascore']):.0f}")
    figs['score_histogram'] = fig_hist
    
    # Risk category distribution
    risk_dist = novascore_results['risk_category'].value_counts()
    fig_pie = px.pie(
        values=risk_dist.values,
        names=risk_dist.index,
        title="Risk Category Distribution",
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    figs['risk_pie'] = fig_pie
    
    # Score vs Risk Category box plot
    plot_df = pd.DataFrame({
        'NovaScore': novascore_results['novascore'],
        'RiskCategory': novascore_results['risk_category']
    })
    
    fig_box = px.box(
        plot_df,
        x='RiskCategory',
        y='NovaScore',
        title="NovaScore by Risk Category",
        color='RiskCategory',
        color_discrete_sequence=px.colors.qualitative.Set3
    )
    figs['risk_box'] = fig_box
    
    return figs

def create_pca_variance_plots(pca, title="PCA Explained Variance"):
    """Create PCA variance analysis plots"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Cumulative variance plot
    cumsum_var = np.cumsum(pca.explained_variance_ratio_)
    ax1.plot(range(1, len(cumsum_var) + 1), cumsum_var, 'bo-', linewidth=2, markersize=6)
    ax1.axhline(y=0.95, color='r', linestyle='--', linewidth=2, label='95% Variance Threshold')
    ax1.axhline(y=0.90, color='orange', linestyle='--', linewidth=1, label='90% Variance Threshold')
    ax1.set_xlabel('Principal Component')
    ax1.set_ylabel('Cumulative Explained Variance Ratio')
    ax1.set_title('PCA Cumulative Explained Variance')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Individual variance plot
    ax2.bar(range(1, len(pca.explained_variance_ratio_) + 1), pca.explained_variance_ratio_, 
            alpha=0.7, color='skyblue', edgecolor='navy')
    ax2.set_xlabel('Principal Component')
    ax2.set_ylabel('Explained Variance Ratio')
    ax2.set_title('Individual Component Variance')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def create_clustering_evaluation_plots(k_range, silhouette_scores, davies_bouldin_scores, 
                                     calinski_harabasz_scores, optimal_k, cluster_sizes):
    """Create comprehensive clustering evaluation plots"""
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    
    # Silhouette scores
    ax1.plot(k_range, silhouette_scores, 'bo-', linewidth=2, markersize=6)
    ax1.axvline(x=optimal_k, color='r', linestyle='--', linewidth=2, label=f'Optimal k={optimal_k}')
    ax1.set_xlabel('Number of Clusters (k)')
    ax1.set_ylabel('Silhouette Score')
    ax1.set_title('Silhouette Score vs Number of Clusters')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Davies-Bouldin scores
    ax2.plot(k_range, davies_bouldin_scores, 'ro-', linewidth=2, markersize=6)
    ax2.axvline(x=optimal_k, color='r', linestyle='--', linewidth=2, label=f'Optimal k={optimal_k}')
    ax2.set_xlabel('Number of Clusters (k)')
    ax2.set_ylabel('Davies-Bouldin Score')
    ax2.set_title('Davies-Bouldin Score vs Number of Clusters')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Calinski-Harabasz scores
    ax3.plot(k_range, calinski_harabasz_scores, 'go-', linewidth=2, markersize=6)
    ax3.axvline(x=optimal_k, color='r', linestyle='--', linewidth=2, label=f'Optimal k={optimal_k}')
    ax3.set_xlabel('Number of Clusters (k)')
    ax3.set_ylabel('Calinski-Harabasz Score')
    ax3.set_title('Calinski-Harabasz Score vs Number of Clusters')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Cluster size distribution
    ax4.bar(range(len(cluster_sizes)), cluster_sizes, alpha=0.7, color='skyblue', edgecolor='navy')
    ax4.set_xlabel('Cluster ID')
    ax4.set_ylabel('Number of Points')
    ax4.set_title('Cluster Size Distribution')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def create_enhanced_score_histogram(novascore, score_stats):
    """Create enhanced score distribution histogram with statistical overlays"""
    fig_hist = px.histogram(
        x=novascore,
        nbins=50,
        title="NovaScore Distribution",
        labels={'x': 'NovaScore', 'y': 'Frequency'},
        color_discrete_sequence=['#1f77b4']
    )
    
    # Add statistical lines
    fig_hist.add_vline(x=score_stats['mean'], 
                      line_dash="dash", line_color="red",
                      annotation_text=f"Mean: {score_stats['mean']:.0f}")
    fig_hist.add_vline(x=score_stats['median'], 
                      line_dash="dot", line_color="green",
                      annotation_text=f"Median: {score_stats['median']:.0f}")
    fig_hist.add_vline(x=score_stats['q25'], 
                      line_dash="dot", line_color="orange",
                      annotation_text=f"Q25: {score_stats['q25']:.0f}")
    fig_hist.add_vline(x=score_stats['q75'], 
                      line_dash="dot", line_color="orange",
                      annotation_text=f"Q75: {score_stats['q75']:.0f}")
    
    return fig_hist

def create_risk_probability_histogram(ensemble_risk_probs):
    """Create risk probability distribution histogram"""
    fig = px.histogram(
        x=ensemble_risk_probs,
        nbins=50,
        title="Ensemble Risk Probability Distribution",
        labels={'x': 'Risk Probability', 'y': 'Frequency'},
        color_discrete_sequence=['#1f77b4']
    )
    fig.add_vline(x=np.mean(ensemble_risk_probs), 
                  line_dash="dash", line_color="red",
                  annotation_text=f"Mean: {np.mean(ensemble_risk_probs):.3f}")
    return fig
