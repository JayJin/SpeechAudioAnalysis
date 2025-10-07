def plot_feature_comparison(real_features, synthetic_features, feature_names, emotions):
    """Real vs Synthetic 특성 비교 시각화"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, feature in enumerate(feature_names[:6]):
        # Box plot for comparison
        data_to_plot = [
            real_features[feature],
            synthetic_features[feature]
        ]
        
        axes[i].boxplot(data_to_plot, labels=['Real', 'Synthetic'])
        axes[i].set_title(f'{feature}')
        axes[i].set_ylabel('Value')
        
        # Add statistical significance indicator
        t_stat, p_val = stats.ttest_ind(real_features[feature], 
                                       synthetic_features[feature])
        if p_val < 0.05:
            axes[i].text(0.5, 0.95, f'p={p_val:.3f}*', 
                        transform=axes[i].transAxes, ha='center')
    
    plt.tight_layout()
    plt.show()

def plot_emotion_distributions(features_df, emotions, feature_name):
    """감정별 특성 분포 시각화"""
    plt.figure(figsize=(12, 6))
    
    for emotion in np.unique(emotions):
        emotion_data = features_df[emotions == emotion][feature_name]
        plt.hist(emotion_data, alpha=0.6, label=emotion, bins=20)
    
    plt.xlabel(feature_name)
    plt.ylabel('Frequency')
    plt.title(f'{feature_name} Distribution by Emotion')
    plt.legend()
    plt.show()