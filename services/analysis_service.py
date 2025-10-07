import json
import os
from typing import Dict, Any
import pandas as pd
import numpy as np

from compare import compare_real_vs_synthetic, emotion_specific_analysis

class AnalysisService:
    """통계 분석 서비스 클래스"""
    
    def __init__(self, config: Dict, logger):
        self.config = config
        self.logger = logger
        
    def perform_statistical_analysis(self, real_features: pd.DataFrame, synthetic_features: pd.DataFrame) -> Dict[str, Any]:
        """통계적 비교 분석 수행"""
        self.logger.info("=== Starting Statistical Analysis ===")
        
        feature_categories = self._get_feature_categories()
        analysis_results = {}
        
        # 각 특성 카테고리별 분석
        for category, features in feature_categories.items():
            self.logger.info(f"Analyzing {category} features...")
            
            # Real vs Synthetic 비교
            category_results = self._analyze_category_features(
                real_features, synthetic_features, features
            )
            analysis_results[category] = category_results
            
            # 감정별 분석
            if self.config['analysis']['emotion_specific_analysis']:
                emotion_results = self._analyze_by_emotion(
                    real_features, synthetic_features, features
                )
                analysis_results[f'{category}_by_emotion'] = emotion_results
        
        # 결과 저장
        self._save_analysis_results(analysis_results)
        return analysis_results
    
    def _get_feature_categories(self) -> Dict[str, list]:
        """특성 카테고리 정의"""
        return {
            'prosodic': ['pitch_mean', 'pitch_std', 'pitch_range', 'energy_mean', 'energy_std', 'tempo'],
            'voice_quality': ['jitter', 'shimmer'],
            'spectral': ['spectral_centroid_mean', 'spectral_rolloff_mean', 'spectral_bandwidth_mean', 'zcr_mean'],
            'formant': ['f1_mean', 'f1_std', 'f2_mean', 'f2_std', 'f3_mean', 'f3_std']
        }
    
    def _analyze_category_features(self, real_features: pd.DataFrame, synthetic_features: pd.DataFrame, features: list) -> Dict[str, Any]:
        """카테고리별 특성 분석"""
        category_results = {}
        
        for feature in features:
            if feature in real_features.columns and feature in synthetic_features.columns:
                comparison = compare_real_vs_synthetic(
                    real_features[[feature]], 
                    synthetic_features[[feature]], 
                    real_features['emotion']
                )
                category_results[feature] = comparison[feature]
        
        return category_results
    
    def _analyze_by_emotion(self, real_features: pd.DataFrame, synthetic_features: pd.DataFrame, features: list) -> Dict[str, Any]:
        """감정별 분석"""
        emotion_results = {}
        
        for emotion in real_features['emotion'].unique():
            emotion_results[emotion] = {}
            
            for feature in features:
                if feature in real_features.columns:
                    real_emotion_data = real_features[real_features['emotion'] == emotion]
                    synthetic_emotion_data = synthetic_features[synthetic_features['emotion'] == emotion]
                    
                    if len(real_emotion_data) > 0 and len(synthetic_emotion_data) > 0:
                        emotion_analysis = emotion_specific_analysis(
                            real_emotion_data, real_emotion_data['emotion'], feature
                        )
                        emotion_results[emotion][feature] = emotion_analysis
        
        return emotion_results
    
    def _save_analysis_results(self, results: Dict[str, Any]):
        """분석 결과 저장"""
        output_path = os.path.join(self.config['output']['output_dir'], 'statistical_analysis_results.json')
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        self.logger.info(f"Statistical analysis results saved to {output_path}")
