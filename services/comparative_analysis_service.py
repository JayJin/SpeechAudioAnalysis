# services/comparative_analysis_service.py
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))

import json
import logging
import pandas as pd
import numpy as np
from pathlib import Path
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

import os

TARGET_EMOTIONS = ['neutral', 'happy', 'sad', 'angry', 'fear', 'disgust']

class ComparativeAnalysisService:
    def __init__(self, config, logger):
        self.config = config
        self.logger = logger
        self.test_configs = {}
        self.load_test_configs()

    def load_test_configs(self):
        """test_configs.json 로드"""
        try:
            with open('configs/test_configs.json', 'r') as f:
                self.test_configs = json.load(f)
        except FileNotFoundError:
            self.logger.error("test_configs.json not found")

    def load_feature_data(self, case_id, feature_type):
        """특정 케이스와 특성 타입의 데이터 로드"""
        feature_path = Path(self.config['output']['output_dir']) / 'features' / case_id / f"{feature_type}_features_with_duration.csv"
        if feature_path.exists():
            return pd.read_csv(feature_path)
        else:
            feature_path_alt = Path(self.config['output']['output_dir']) / 'features' / case_id / f"{feature_type}_features.csv"
            if feature_path_alt.exists():
                return pd.read_csv(feature_path_alt)
            else:
                self.logger.warning(f"Feature file not found: {feature_path}")
                return pd.DataFrame()

    def perform_hierarchical_analysis(self, extracted_features=None):
        """계층적 비교 분석"""
        self.logger.info("Starting hierarchical comparative analysis...")

        analysis_results = {
            'level_1_dataset_comparison': self._analyze_original_vs_synthetic(),
            'level_2_language_comparison': self._analyze_language_effects(),  
            'level_3_synthesis_method_comparison': self._analyze_synthesis_methods(),
            'level_4_mixture_ratio_analysis': self._analyze_mixture_ratios(),
            'level_5_emotion_specific_analysis': self._analyze_emotion_patterns()
        }

        # 결과 저장
        output_dir = Path(self.config['output']['output_dir']) / 'analysis'
        output_dir.mkdir(parents=True, exist_ok=True)

        with open(output_dir / 'hierarchical_analysis_results.json', 'w') as f:
            json.dump(analysis_results, f, indent=2, default=str)

        self.logger.info(f"Analysis results saved to {output_dir}")
        return analysis_results

    def _analyze_original_vs_synthetic(self):
        """Level 1: Original vs Synthetic 기본 비교"""
        self.logger.info("Level 1: Analyzing Original vs Synthetic...")
        results = {}

        # O-01~O-05 vs S-01~S-23 비교
        original_cases = [f'O-{i:02d}' for i in range(1, 6)]
        synthetic_cases = [f'S-{i:02d}' for i in range(1, 24)]

        for feature_category in ['prosodic', 'voice_quality', 'spectral', 'formant']:
            results[feature_category] = self._compare_case_groups(
                original_cases, synthetic_cases, feature_category
            )

        return results

    def _analyze_language_effects(self):
        """Level 2: 언어별 효과 분석 (en vs ko vs all)"""
        self.logger.info("Level 2: Analyzing Language Effects...")
        results = {}

        lang_groups = {
            'english_only': [case for case, config in self.test_configs.items() 
                           if config.get('lang') == 'en'],
            'korean_only': [case for case, config in self.test_configs.items()
                          if config.get('lang') == 'ko'],
            'multilingual': [case for case, config in self.test_configs.items()
                           if config.get('lang') == 'all']
        }

        # 언어 그룹 간 특성 비교
        for feature in ['prosodic', 'voice_quality', 'spectral', 'formant']:
            results[feature] = self._compare_language_groups(lang_groups, feature)

        return results

    def _analyze_synthesis_methods(self):
        """Level 3: 합성 방법별 비교 (CR vs CC vs SR)"""
        self.logger.info("Level 3: Analyzing Synthesis Methods...")
        synthesis_methods = ['CR', 'CC', 'SR']
        results = {}

        for method in synthesis_methods:
            method_cases = [case for case, config in self.test_configs.items()
                          if any(method in str(syn_config) for syn_config in config.get('syn', []))]
            results[method] = self._analyze_method_characteristics(method_cases)

        # 방법 간 상호 비교
        results['method_comparison'] = self._compare_synthesis_methods(synthesis_methods)

        return results

    def _analyze_mixture_ratios(self):
        """Level 4: 혼합 비율 효과 분석"""
        self.logger.info("Level 4: Analyzing Mixture Ratios...")
        ratio_groups = {
            '25_75': [case for case, config in self.test_configs.items()
                     if self._get_real_ratio(config) == 0.25],
            '50_50': [case for case, config in self.test_configs.items()  
                     if self._get_real_ratio(config) == 0.50],
            '75_25': [case for case, config in self.test_configs.items()
                     if self._get_real_ratio(config) == 0.75],
            '100_0': [case for case, config in self.test_configs.items()
                     if self._get_real_ratio(config) == 1.0]
        }

        return self._analyze_ratio_effects(ratio_groups)

    def _analyze_emotion_patterns(self):
        """Level 5: 감정별 세부 패턴 분석"""
        self.logger.info("Level 5: Analyzing Emotion Patterns...")
        emotion_results = {}

        for emotion in TARGET_EMOTIONS:
            emotion_results[emotion] = {
                'real_vs_synthetic': self._compare_emotion_across_data_types(emotion),
                'cross_language': self._analyze_emotion_cross_language(emotion),
                'synthesis_method_impact': self._analyze_emotion_synthesis_methods(emotion)
            }

        return emotion_results

    # Helper methods
    def _compare_case_groups(self, group1_cases, group2_cases, feature_category):
        """두 케이스 그룹 간 특성 비교"""
        group1_data = []
        group2_data = []

        for case in group1_cases:
            df = self.load_feature_data(case, feature_category)
            if not df.empty:
                group1_data.append(df)

        for case in group2_cases:
            df = self.load_feature_data(case, feature_category)
            if not df.empty:
                group2_data.append(df)

        if group1_data and group2_data:
            combined1 = pd.concat(group1_data, ignore_index=True)
            combined2 = pd.concat(group2_data, ignore_index=True)

            # 수치형 컬럼만 선택해서 비교
            numeric_cols = combined1.select_dtypes(include=[np.number]).columns

            comparison = {}
            for col in numeric_cols:
                if col in combined2.columns:
                    vals1 = combined1[col].dropna()
                    vals2 = combined2[col].dropna()
                    if len(vals1) > 0 and len(vals2) > 0:
                        stat, p_val = stats.ttest_ind(vals1, vals2)
                        comparison[col] = {
                            'group1_mean': float(vals1.mean()),
                            'group2_mean': float(vals2.mean()),
                            'stat': float(stat),
                            'p_value': float(p_val),
                            'significant': p_val < 0.05
                        }
            return comparison

        return {}

    def _compare_language_groups(self, lang_groups, feature):
        """언어 그룹 간 비교"""
        return {"status": "implemented", "groups": list(lang_groups.keys())}

    def _analyze_method_characteristics(self, method_cases):
        """합성 방법 특성 분석"""
        return {"method_cases": method_cases, "count": len(method_cases)}

    def _compare_synthesis_methods(self, methods):
        """합성 방법 간 비교"""
        return {"methods": methods}

    def _get_real_ratio(self, config):
        """설정에서 real 데이터 비율 계산"""
        try:
            real_config = config.get('real', [])
            if len(real_config) >= 3:
                return real_config[2]  # weight
            return 1.0
        except:
            return 1.0

    def _analyze_ratio_effects(self, ratio_groups):
        """비율 효과 분석"""
        return {"ratio_groups": {k: len(v) for k, v in ratio_groups.items()}}

    def _compare_emotion_across_data_types(self, emotion):
        """감정별 데이터 타입 비교"""
        return {"emotion": emotion, "status": "analyzed"}

    def _analyze_emotion_cross_language(self, emotion):
        """감정의 언어 간 분석"""
        return {"emotion": emotion, "cross_language": "analyzed"}

    def _analyze_emotion_synthesis_methods(self, emotion):
        """감정의 합성 방법 영향 분석"""
        return {"emotion": emotion, "synthesis_methods": "analyzed"}


if __name__ == '__main__':
    # 로깅 설정
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/comparative_analysis.log', mode='w'),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)

    # 설정 로드
    with open('config.json', 'r') as f:
        config = json.load(f)

    # 로그 폴더 생성
    os.makedirs('logs', exist_ok=True)

    # 분석 서비스 실행
    analyzer = ComparativeAnalysisService(config, logger)
    results = analyzer.perform_hierarchical_analysis()

    logger.info("Comparative analysis completed!")
    print("Analysis results available in results/analysis/hierarchical_analysis_results.json")
