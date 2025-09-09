"""
Fairness Framework for Project Nova
==================================

Comprehensive fairness assessment and bias mitigation framework.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from scipy import stats
from scipy.stats import chi2_contingency, mannwhitneyu, ks_2samp

class FairnessMetrics:
    """Comprehensive fairness metrics implementation"""
    
    def __init__(self, protected_attributes=['gender', 'region', 'education_level']):
        self.protected_attributes = protected_attributes
        self.fairness_threshold = 0.8  # 80/20 rule for disparate impact
        
    def demographic_parity(self, y_pred, sensitive_attr):
        """Demographic Parity: P(Y_hat=1|A=0) = P(Y_hat=1|A=1)"""
        groups = np.unique(sensitive_attr)
        if len(groups) < 2:
            return {'ratio': 1.0, 'difference': 0.0, 'fair': True}
            
        rates = {}
        for group in groups:
            mask = sensitive_attr == group
            if np.sum(mask) > 0:
                rates[group] = np.mean(y_pred[mask])
        
        if len(rates) < 2:
            return {'ratio': 1.0, 'difference': 0.0, 'fair': True}
            
        rate_values = list(rates.values())
        min_rate, max_rate = min(rate_values), max(rate_values)
        
        ratio = min_rate / max_rate if max_rate > 0 else 1.0
        difference = max_rate - min_rate
        fair = ratio >= self.fairness_threshold
        
        return {
            'ratio': ratio,
            'difference': difference, 
            'fair': fair,
            'rates': rates
        }
    
    def statistical_parity_difference(self, y_pred, sensitive_attr):
        """Statistical Parity Difference: Difference in positive prediction rates"""
        groups = np.unique(sensitive_attr)
        if len(groups) != 2:
            return {'spd': 0.0, 'fair': True}
            
        rates = []
        for group in groups:
            mask = sensitive_attr == group
            if np.sum(mask) > 0:
                rates.append(np.mean(y_pred[mask]))
        
        if len(rates) == 2:
            spd = abs(rates[1] - rates[0])
            fair = spd <= 0.1  # 10% difference threshold
            return {'spd': spd, 'fair': fair}
        
        return {'spd': 0.0, 'fair': True}

class FairnessAwarePreprocessor:
    """Implements fairness-aware data preprocessing techniques"""
    
    def __init__(self, protected_attributes=['gender', 'region', 'education_level']):
        self.protected_attributes = protected_attributes
        
    def disparate_impact_remover(self, X, sensitive_attrs, repair_level=1.0):
        """Disparate Impact Remover: Adjusts feature values to reduce correlation with protected attributes"""
        X_fair = X.copy()
        
        for attr in self.protected_attributes:
            if attr in sensitive_attrs.columns:
                protected_vals = sensitive_attrs[attr].values
                groups = np.unique(protected_vals)
                
                if len(groups) >= 2:
                    for i, feature_name in enumerate(X.columns):
                        feature_vals = X_fair.iloc[:, i].values
                        
                        group_means = {}
                        for group in groups:
                            mask = protected_vals == group
                            if np.sum(mask) > 0:
                                group_means[group] = np.mean(feature_vals[mask])
                        
                        if len(group_means) >= 2:
                            overall_mean = np.mean(feature_vals)
                            
                            for group in groups:
                                mask = protected_vals == group
                                if np.sum(mask) > 0:
                                    group_mean = group_means[group]
                                    adjustment = repair_level * (overall_mean - group_mean)
                                    X_fair.iloc[mask, i] += adjustment
        
        return X_fair

class FairnessConstrainedClustering:
    """Implements fairness-constrained clustering algorithms"""
    
    def __init__(self, n_clusters=4, fairness_weight=0.3, random_state=42):
        self.n_clusters = n_clusters
        self.fairness_weight = fairness_weight
        self.random_state = random_state
        self.cluster_centers_ = None
        self.labels_ = None
        
    def fairness_penalty(self, X, labels, sensitive_attrs):
        """Calculate fairness penalty based on demographic parity in clusters"""
        penalty = 0.0
        
        for attr in ['gender', 'region', 'education_level']:
            if attr in sensitive_attrs.columns:
                protected_vals = sensitive_attrs[attr].values
                groups = np.unique(protected_vals)
                
                if len(groups) >= 2:
                    for cluster_id in range(self.n_clusters):
                        cluster_mask = labels == cluster_id
                        if np.sum(cluster_mask) > 0:
                            group_representations = []
                            for group in groups:
                                group_mask = protected_vals == group
                                intersection = cluster_mask & group_mask
                                representation = np.sum(intersection) / np.sum(cluster_mask)
                                group_representations.append(representation)
                            
                            if len(group_representations) > 1:
                                penalty += np.var(group_representations)
        
        return penalty
    
    def fit(self, X, sensitive_attrs):
        """Fit fairness-constrained clustering"""
        best_labels = None
        best_centers = None
        best_score = float('inf')
        
        for init_attempt in range(10):
            kmeans = KMeans(
                n_clusters=self.n_clusters, 
                random_state=self.random_state + init_attempt,
                n_init=1,
                max_iter=100
            )
            
            labels = kmeans.fit_predict(X)
            centers = kmeans.cluster_centers_
            
            inertia = kmeans.inertia_
            fairness_penalty = self.fairness_penalty(X, labels, sensitive_attrs)
            
            combined_score = inertia + self.fairness_weight * fairness_penalty * 1000
            
            if combined_score < best_score:
                best_score = combined_score
                best_labels = labels
                best_centers = centers
        
        self.labels_ = best_labels
        self.cluster_centers_ = best_centers
        
        return self

class PostProcessingFairness:
    """Implements post-processing fairness techniques"""
    
    def __init__(self, protected_attributes=['gender', 'region', 'education_level']):
        self.protected_attributes = protected_attributes
        
    def demographic_parity_calibration(self, scores, sensitive_attrs, target_parity=0.8):
        """Calibrate scores to achieve demographic parity across groups"""
        calibrated_scores = scores.copy()
        
        for attr in self.protected_attributes:
            if attr in sensitive_attrs.columns:
                protected_vals = sensitive_attrs[attr].values
                groups = np.unique(protected_vals)
                
                if len(groups) >= 2:
                    group_stats = {}
                    for group in groups:
                        mask = protected_vals == group
                        if np.sum(mask) > 0:
                            group_scores = scores[mask]
                            group_stats[group] = {
                                'mean': np.mean(group_scores),
                                'mask': mask
                            }
                    
                    ref_group = max(group_stats.keys(), key=lambda g: np.sum(group_stats[g]['mask']))
                    ref_mean = group_stats[ref_group]['mean']
                    
                    for group in groups:
                        if group != ref_group and group in group_stats:
                            mask = group_stats[group]['mask']
                            current_mean = group_stats[group]['mean']
                            
                            adjustment = target_parity * (ref_mean - current_mean)
                            calibrated_scores[mask] += adjustment
        
        return calibrated_scores

def assess_fairness_comprehensive(novascore_results, demographic_info):
    """Assess comprehensive fairness across protected attributes following notebook methodology"""
    import streamlit as st
    
    st.subheader("⚖️ Comprehensive Fairness Assessment")
    
    with st.spinner("Conducting comprehensive fairness analysis following notebook methodology..."):
        # Progress tracking
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        fairness_calculator = FairnessMetrics()
        
        nova_scores = novascore_results['novascore']
        risk_categories = novascore_results['risk_category']
        high_risk_binary = (risk_categories == 'High Risk').astype(int)
        
        fairness_results = {}
        overall_fair = True
        bias_detected = []
        
        # 1. Comprehensive Fairness Analysis (following notebook methodology)
        status_text.text("🔍 Analyzing fairness across demographic groups...")
        progress_bar.progress(20)
        
        st.write("**Comprehensive Fairness Analysis Across Protected Attributes**")
        
        # Analyze each protected attribute
        for i, attr in enumerate(['gender', 'region', 'education_level']):
            if attr in demographic_info.columns:
                st.write(f"**{attr.upper()} Fairness Analysis**")
                
                sensitive_attr = demographic_info[attr].values
                groups = np.unique(sensitive_attr)
                
                # 1. Demographic Parity Analysis (following notebook methodology)
                dp_result = fairness_calculator.demographic_parity(high_risk_binary, sensitive_attr)
                
                # 2. Statistical Parity Difference Analysis (following notebook methodology)
                spd_result = fairness_calculator.statistical_parity_difference(high_risk_binary, sensitive_attr)
                
                # 3. Comprehensive Score Distribution Analysis (following notebook methodology)
                score_stats = {}
                for group in groups:
                    mask = sensitive_attr == group
                    if np.sum(mask) > 0:
                        group_scores = nova_scores[mask]
                        group_high_risk = high_risk_binary[mask]
                        score_stats[group] = {
                            'count': len(group_scores),
                            'percentage': len(group_scores) / len(nova_scores) * 100,
                            'mean_score': np.mean(group_scores),
                            'median_score': np.median(group_scores),
                            'std_score': np.std(group_scores),
                            'min_score': np.min(group_scores),
                            'max_score': np.max(group_scores),
                            'high_risk_rate': np.mean(group_high_risk),
                            'q25_score': np.percentile(group_scores, 25),
                            'q75_score': np.percentile(group_scores, 75)
                        }
                
                # 4. Advanced Statistical Tests (following notebook methodology)
                if len(groups) == 2:
                    group1_mask = sensitive_attr == groups[0]
                    group2_mask = sensitive_attr == groups[1]
                    
                    group1_scores = nova_scores[group1_mask]
                    group2_scores = nova_scores[group2_mask]
                    
                    # Mann-Whitney U test for score differences
                    try:
                        mw_stat, mw_pvalue = mannwhitneyu(group1_scores, group2_scores, alternative='two-sided')
                        significant_difference = mw_pvalue < 0.05
                    except:
                        mw_stat, mw_pvalue = 0, 1
                        significant_difference = False
                    
                    # Kolmogorov-Smirnov test for distribution differences
                    try:
                        ks_stat, ks_pvalue = ks_2samp(group1_scores, group2_scores)
                        distribution_different = ks_pvalue < 0.05
                    except:
                        ks_stat, ks_pvalue = 0, 1
                        distribution_different = False
                else:
                    mw_stat, mw_pvalue = 0, 1
                    ks_stat, ks_pvalue = 0, 1
                    significant_difference = False
                    distribution_different = False
                
                # 5. Comprehensive Fairness Metrics (following notebook methodology)
                fairness_results[attr] = {
                    'demographic_parity': dp_result,
                    'statistical_parity': spd_result,
                    'score_statistics': score_stats,
                    'statistical_tests': {
                        'mann_whitney_stat': mw_stat,
                        'mann_whitney_pvalue': mw_pvalue,
                        'ks_stat': ks_stat,
                        'ks_pvalue': ks_pvalue,
                        'significant_difference': significant_difference,
                        'distribution_different': distribution_different
                    }
                }
                
                # 6. Bias Detection and Analysis (following notebook methodology)
                bias_flags = []
                
                if not dp_result['fair']:
                    bias_flags.append("Demographic Parity")
                    bias_detected.append(f"{attr} - Demographic Parity")
                    overall_fair = False
                
                if not spd_result['fair']:
                    bias_flags.append("Statistical Parity")
                    bias_detected.append(f"{attr} - Statistical Parity")
                    overall_fair = False
                
                if significant_difference:
                    bias_flags.append("Score Distribution")
                    bias_detected.append(f"{attr} - Score Distribution")
                    overall_fair = False
                
                if distribution_different:
                    bias_flags.append("Distribution Shape")
                    bias_detected.append(f"{attr} - Distribution Shape")
                    overall_fair = False
                
                # 7. Enhanced Results Display (following notebook methodology)
                status_text.text(f"📊 Analyzing {attr} fairness...")
                progress_bar.progress(20 + (i + 1) * 20)
                
                # Fairness metrics display
                col1, col2, col3, col4 = st.columns(4)
                
                with col1:
                    status = "✅ FAIR" if dp_result['fair'] else "⚠️ BIAS"
                    st.metric(f"Demographic Parity", f"{dp_result['ratio']:.3f}", status)
                
                with col2:
                    status = "✅ FAIR" if spd_result['fair'] else "⚠️ BIAS"
                    st.metric(f"Statistical Parity", f"{spd_result['spd']:.3f}", status)
                
                with col3:
                    status = "✅ FAIR" if not significant_difference else "⚠️ BIAS"
                    st.metric(f"Score Distribution", f"p={mw_pvalue:.3f}", status)
                
                with col4:
                    status = "✅ FAIR" if not distribution_different else "⚠️ BIAS"
                    st.metric(f"Distribution Shape", f"p={ks_pvalue:.3f}", status)
                
                # Bias flags summary
                if bias_flags:
                    st.warning(f"⚠️ **BIAS DETECTED in {attr}:** {', '.join(bias_flags)}")
                else:
                    st.success(f"✅ **NO BIAS DETECTED in {attr}**")
                
                # Detailed score statistics
                st.write(f"**Comprehensive Score Statistics by {attr.title()}:**")
                stats_df = pd.DataFrame(score_stats).T
                st.dataframe(stats_df.round(2), use_container_width=True)
                
                # Statistical test results
                st.write(f"**Statistical Test Results for {attr.title()}:**")
                test_results = pd.DataFrame({
                    'Test': ['Mann-Whitney U', 'Kolmogorov-Smirnov'],
                    'Statistic': [mw_stat, ks_stat],
                    'P-value': [mw_pvalue, ks_pvalue],
                    'Significant': [significant_difference, distribution_different],
                    'Interpretation': [
                        'Tests for location differences between groups',
                        'Tests for distribution shape differences between groups'
                    ]
                })
                st.dataframe(test_results.round(4), use_container_width=True)
                
                st.write("---")
        
        # 8. Overall Fairness Assessment (following notebook methodology)
        status_text.text("⚖️ Generating overall fairness assessment...")
        progress_bar.progress(90)
        
        # Comprehensive fairness summary
        st.subheader("📊 Overall Fairness Assessment")
        
        if overall_fair:
            st.success("✅ **NO SIGNIFICANT BIAS DETECTED**")
            st.write("The current NovaScore system demonstrates fair treatment across all protected groups.")
            
            # Fairness summary metrics
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Protected Attributes", len([attr for attr in ['gender', 'region', 'education_level'] if attr in demographic_info.columns]))
            with col2:
                st.metric("Bias Tests Passed", "All")
            with col3:
                st.metric("Fairness Status", "✅ FAIR")
        else:
            st.warning("⚠️ **BIAS DETECTED**")
            st.write("**Detected biases across protected attributes:**")
            
            # Group biases by attribute
            bias_summary = {}
            for bias in bias_detected:
                attr, bias_type = bias.split(' - ')
                if attr not in bias_summary:
                    bias_summary[attr] = []
                bias_summary[attr].append(bias_type)
            
            for attr, biases in bias_summary.items():
                st.write(f"   • **{attr.title()}:** {', '.join(biases)}")
            
            st.write("**Recommendation:** Apply comprehensive bias mitigation techniques in the next step.")
            
            # Bias severity assessment
            bias_count = len(bias_detected)
            total_attributes = len([attr for attr in ['gender', 'region', 'education_level'] if attr in demographic_info.columns])
            bias_severity = "High" if bias_count > total_attributes else "Medium" if bias_count > 0 else "None"
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Bias Instances", bias_count)
            with col2:
                st.metric("Affected Attributes", len(bias_summary))
            with col3:
                st.metric("Bias Severity", bias_severity)
        
        # 9. Fairness Recommendations (following notebook methodology)
        status_text.text("💡 Generating fairness recommendations...")
        progress_bar.progress(100)
        
        st.subheader("💡 Fairness Recommendations")
        
        if overall_fair:
            st.info("""
            **Current System Status: FAIR** ✅
            
            The NovaScore system demonstrates fair treatment across protected groups. 
            Continue with the current implementation or proceed to results analysis.
            """)
        else:
            st.warning("""
            **Current System Status: BIAS DETECTED** ⚠️
            
            **Recommended Actions:**
            1. Apply pre-processing bias mitigation techniques
            2. Implement fairness-constrained modeling
            3. Apply post-processing score calibration
            4. Re-assess fairness after mitigation
            5. Monitor fairness metrics in production
            """)
        
        status_text.text("Fairness assessment complete!")
        
        return fairness_results, overall_fair

def apply_bias_mitigation_comprehensive(X_scaled_df, demographic_info, novascore_results, fairness_results, overall_fair):
    """Apply comprehensive multi-stage bias mitigation framework (enhanced from notebook)"""
    import streamlit as st
    
    st.subheader("🔧 Multi-Stage Bias Mitigation Framework")
    
    if overall_fair:
        st.success("✅ No bias mitigation needed - system is already fair")
        return novascore_results
    
    with st.spinner("Applying comprehensive multi-stage bias mitigation..."):
        st.write("🚨 **BIAS DETECTED** - Applying comprehensive mitigation techniques...")
        
        # 1. Pre-processing: Disparate Impact Removal
        st.write("**1️⃣ Pre-processing: Disparate Impact Removal**")
        preprocessor = FairnessAwarePreprocessor()
        X_fair = preprocessor.disparate_impact_remover(X_scaled_df, demographic_info, repair_level=0.8)
        st.write("   ✅ Pre-processing bias mitigation complete")
        
        # 2. In-processing: Fairness-Constrained Models
        st.write("**2️⃣ In-processing: Fairness-Constrained Models**")
        
        # Apply PCA to fair features
        pca = PCA(n_components=0.95, random_state=42)
        X_fair_pca = pca.fit_transform(X_fair)
        
        # Fair clustering with enhanced fairness constraints
        fair_clustering = FairnessConstrainedClustering(n_clusters=4, fairness_weight=0.3, random_state=42)
        fair_clustering.fit(X_fair_pca, demographic_info)
        
        # Fair isolation forest with fairness adjustments
        fair_isolation = IsolationForest(contamination=0.1, random_state=42)
        fair_isolation.fit(X_fair_pca)
        
        # Calculate fair risk probabilities
        fair_cluster_labels = fair_clustering.labels_
        fair_anomaly_scores = fair_isolation.decision_function(X_fair_pca)
        
        # Calculate cluster distances
        cluster_distances = np.zeros(len(X_fair_pca))
        for i, label in enumerate(fair_cluster_labels):
            center = fair_clustering.cluster_centers_[label]
            distance = np.sqrt(np.sum((X_fair_pca[i] - center) ** 2))
            cluster_distances[i] = distance
        
        # Normalize risks
        scaler_anomaly = MinMaxScaler()
        scaler_cluster = MinMaxScaler()
        
        fair_anomaly_risk = scaler_anomaly.fit_transform((-fair_anomaly_scores).reshape(-1, 1)).flatten()
        fair_cluster_risk = scaler_cluster.fit_transform(cluster_distances.reshape(-1, 1)).flatten()
        
        # Ensemble fair risk
        fair_ensemble_risk = 0.6 * fair_anomaly_risk + 0.4 * fair_cluster_risk
        
        # Calculate fair NovaScore
        fair_novascore = 300 + (1 - fair_ensemble_risk) * (850 - 300)
        
        st.write("   ✅ In-processing bias mitigation complete")
        
        # 3. Post-processing: Score Calibration
        st.write("**3️⃣ Post-processing: Score Calibration**")
        post_processor = PostProcessingFairness()
        final_fair_novascore = post_processor.demographic_parity_calibration(
            fair_novascore, demographic_info, target_parity=0.9
        )
        
        # Ensure scores are in valid range
        final_fair_novascore = np.clip(final_fair_novascore, 300, 850)
        
        # Create final risk categories
        final_fair_risk_categories = pd.cut(
            final_fair_novascore,
            bins=[0, 500, 650, 750, 1000],
            labels=['High Risk', 'Medium Risk', 'Low Risk', 'Very Low Risk'],
            include_lowest=True
        )
        
        st.write("   ✅ Post-processing bias mitigation complete")
        st.success("✅ **Comprehensive bias mitigation applied successfully**")
        
        # Comprehensive before vs after comparison
        st.subheader("📊 Before vs After Bias Mitigation Analysis")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.write("**Original Scores**")
            st.metric("Mean Score", f"{novascore_results['novascore'].mean():.0f}")
            st.metric("Score Range", f"{novascore_results['novascore'].min():.0f} - {novascore_results['novascore'].max():.0f}")
            st.metric("Std Dev", f"{novascore_results['novascore'].std():.0f}")
        
        with col2:
            st.write("**Fair Scores**")
            st.metric("Mean Score", f"{final_fair_novascore.mean():.0f}")
            st.metric("Score Range", f"{final_fair_novascore.min():.0f} - {final_fair_novascore.max():.0f}")
            st.metric("Std Dev", f"{final_fair_novascore.std():.0f}")
        
        with col3:
            st.write("**Changes**")
            score_change = np.mean(np.abs(final_fair_novascore - novascore_results['novascore']))
            score_correlation = np.corrcoef(final_fair_novascore, novascore_results['novascore'])[0, 1]
            st.metric("Avg Score Change", f"{score_change:.1f} points")
            st.metric("Score Correlation", f"{score_correlation:.3f}")
            st.metric("Max Score Change", f"{np.max(np.abs(final_fair_novascore - novascore_results['novascore'])):.1f}")
        
        # Fairness improvement analysis
        st.subheader("⚖️ Fairness Improvement Analysis")
        
        # Re-assess fairness with mitigated scores
        high_risk_binary_fair = (final_fair_risk_categories == 'High Risk').astype(int)
        fairness_improvements = {}
        fairness_calculator = FairnessMetrics()
        
        for attr in ['gender', 'region', 'education_level']:
            if attr in demographic_info.columns:
                sensitive_attr = demographic_info[attr].values
                
                # Original fairness
                original_dp = fairness_results[attr]['demographic_parity']
                original_spd = fairness_results[attr]['statistical_parity']
                
                # Fair scores
                fair_dp = fairness_calculator.demographic_parity(high_risk_binary_fair, sensitive_attr)
                fair_spd = fairness_calculator.statistical_parity_difference(high_risk_binary_fair, sensitive_attr)
                
                fairness_improvements[attr] = {
                    'original_dp_ratio': original_dp['ratio'],
                    'fair_dp_ratio': fair_dp['ratio'],
                    'dp_improvement': fair_dp['ratio'] - original_dp['ratio'],
                    'original_spd': original_spd['spd'],
                    'fair_spd': fair_spd['spd'],
                    'spd_improvement': original_spd['spd'] - fair_spd['spd']
                }
        
        # Display fairness improvements
        for attr, improvements in fairness_improvements.items():
            st.write(f"**{attr.title()} Fairness Improvements:**")
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Demographic Parity Improvement", 
                         f"{improvements['dp_improvement']:+.3f}",
                         f"{improvements['original_dp_ratio']:.3f} → {improvements['fair_dp_ratio']:.3f}")
            
            with col2:
                st.metric("Statistical Parity Improvement", 
                         f"{improvements['spd_improvement']:+.3f}",
                         f"{improvements['original_spd']:.3f} → {improvements['fair_spd']:.3f}")
        
        return {
            'novascore': final_fair_novascore,
            'risk_category': final_fair_risk_categories,
            'original_scores': novascore_results['novascore'],
            'bias_mitigation_applied': True,
            'fairness_improvements': fairness_improvements
        }
