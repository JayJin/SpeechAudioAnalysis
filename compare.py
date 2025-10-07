import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def compare_real_vs_synthetic(real_features, synthetic_features, emotion_labels):
    """Real vs Synthetic 특성 비교 분석"""
    comparison_results = {}
    
    for feature_name in real_features.columns:
        if feature_name in synthetic_features.columns:
            # T-test for statistical significance
            real_vals = real_features[feature_name]
            synthetic_vals = synthetic_features[feature_name]
            
            t_stat, p_value = stats.ttest_ind(real_vals, synthetic_vals)
            
            # Effect size (Cohen's d)
            pooled_std = np.sqrt(((len(real_vals)-1)*np.var(real_vals) + 
                                 (len(synthetic_vals)-1)*np.var(synthetic_vals)) / 
                                (len(real_vals)+len(synthetic_vals)-2))
            cohens_d = (np.mean(real_vals) - np.mean(synthetic_vals)) / pooled_std
            
            comparison_results[feature_name] = {
                'real_mean': np.mean(real_vals),
                'synthetic_mean': np.mean(synthetic_vals),
                'real_std': np.std(real_vals),
                'synthetic_std': np.std(synthetic_vals),
                'p_value': p_value,
                'cohens_d': cohens_d,
                'significant': p_value < 0.05
            }
    
    return comparison_results

def emotion_specific_analysis(features_df, emotion_labels, feature_name):
    """감정별 특성 분석"""
    emotion_stats = {}
    unique_emotions = np.unique(emotion_labels)
    
    for emotion in unique_emotions:
        emotion_mask = emotion_labels == emotion
        emotion_features = features_df[emotion_mask][feature_name]
        
        emotion_stats[emotion] = {
            'mean': np.mean(emotion_features),
            'std': np.std(emotion_features),
            'median': np.median(emotion_features),
            'iqr': np.percentile(emotion_features, 75) - np.percentile(emotion_features, 25)
        }
    
    return emotion_stats