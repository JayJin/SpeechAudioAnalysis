import os
from typing import Dict

from core.data_loader import DataLoader
from services.feature_service import FeatureExtractionService
from services.analysis_service import AnalysisService
from services.report_service import ReportService

class SpeechFeatureAnalyzer:
    """Speech Feature Analysis 메인 조정 클래스"""
    
    def __init__(self, config: Dict, logger):
        self.config = config
        self.logger = logger
        
        # 출력 디렉토리 생성
        os.makedirs(self.config['output']['output_dir'], exist_ok=True)
        
        # 서비스 초기화
        self.data_loader = DataLoader(config, logger)
        self.feature_service = FeatureExtractionService(config, logger)
        self.analysis_service = AnalysisService(config, logger)
        self.report_service = ReportService(config, logger)
    
    def extract_features_only(self):
        """특성 추출만 수행"""
        self.logger.info("Running feature extraction only...")
        
        # 메타데이터 로드
        real_metadata, synthetic_metadata = self.data_loader.load_metadata()
        
        # 특성 추출
        features = self.feature_service.extract_all_features(real_metadata, synthetic_metadata)
        
        self.logger.info("Feature extraction completed!")
        return features
    
    def analyze_only(self):
        """분석만 수행 (캐시된 특성 사용)"""
        self.logger.info("Running analysis with cached features...")
        
        # 캐시된 특성 로드
        features = self.feature_service.load_cached_features()
        
        # 분석 수행
        analysis_results = self.analysis_service.perform_statistical_analysis(
            features['real_combined'], features['synthetic_combined']
        )
        
        # 시각화 및 리포트 생성
        self.report_service.generate_visualizations(
            features['real_combined'], features['synthetic_combined']
        )
        
        report = self.report_service.generate_summary_report(
            analysis_results, features['real_combined'], features['synthetic_combined']
        )
        
        self.logger.info("Analysis completed!")
        return report
    
    def run_full_analysis(self, skip_extraction: bool = False):
        """전체 분석 파이프라인 실행"""
        try:
            if skip_extraction:
                # 캐시된 특성 사용
                features = self.feature_service.load_cached_features()
            else:
                # 메타데이터 로드 및 특성 추출
                real_metadata, synthetic_metadata = self.data_loader.load_metadata()
                features = self.feature_service.extract_all_features(real_metadata, synthetic_metadata)
            
            # 분석 수행
            analysis_results = self.analysis_service.perform_statistical_analysis(
                features['real_combined'], features['synthetic_combined']
            )
            
            # 시각화 및 리포트 생성
            self.report_service.generate_visualizations(
                features['real_combined'], features['synthetic_combined']
            )
            
            report = self.report_service.generate_summary_report(
                analysis_results, features['real_combined'], features['synthetic_combined']
            )
            
            self.logger.info("=== Full Analysis Pipeline Completed Successfully ===")
            return report
            
        except Exception as e:
            self.logger.error(f"Analysis pipeline failed: {str(e)}")
            raise
