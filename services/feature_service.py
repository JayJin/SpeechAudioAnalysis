import pandas as pd
import os
from typing import Dict, List, Callable
from pathlib import Path

from extract import (
    extract_prosodic_features,
    extract_voice_quality_features,
    extract_spectral_features,
    extract_formant_features
)

class FeatureExtractionService:
    """특성 추출 서비스 클래스"""
    
    def __init__(self, config: Dict, logger):
        self.config = config
        self.logger = logger
        self.feature_extractors = {
            'prosodic': extract_prosodic_features,
            'voice_quality': extract_voice_quality_features,
            'spectral': extract_spectral_features,
            'formant': extract_formant_features
        }
    
    def extract_all_features(self, real_metadata: pd.DataFrame, synthetic_metadata: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """모든 특성 추출"""
        self.logger.info("=== Starting Feature Extraction ===")
        
        results = {}
        
        # 활성화된 특성들만 추출
        for feature_type, extractor in self.feature_extractors.items():
            if self.config['features'].get(f'{feature_type}_features', True):
                self.logger.info(f"Extracting {feature_type} features...")
                
                # Real과 Synthetic 데이터에 대해 특성 추출
                real_features = self._extract_features_batch(
                    real_metadata, extractor, f"real_{feature_type}"
                )
                synthetic_features = self._extract_features_batch(
                    synthetic_metadata, extractor, f"synthetic_{feature_type}"
                )
                
                results[f'real_{feature_type}'] = real_features
                results[f'synthetic_{feature_type}'] = synthetic_features
        
        # 특성 결합
        combined_results = self._combine_features(results)
        return combined_results
    
    def _extract_features_batch(self, metadata: pd.DataFrame, extractor: Callable, feature_type: str) -> pd.DataFrame:
        """배치 단위 특성 추출"""
        features_list = []
        failed_files = []
        batch_size = self.config['processing']['batch_size']
        
        for idx, row in metadata.iterrows():
            try:
                audio_path = self._get_audio_path(row)
                
                if not os.path.exists(audio_path):
                    failed_files.append(audio_path)
                    continue
                
                features = extractor(audio_path)
                features['file_id'] = idx
                features['emotion'] = row.get('emotion_std', 'unknown')
                features['speaker'] = row.get('speaker', 'unknown')
                features_list.append(features)
                
                if (idx + 1) % batch_size == 0:
                    self.logger.info(f"Processed {idx + 1}/{len(metadata)} files for {feature_type}")
                    
            except Exception as e:
                self.logger.error(f"Error processing {audio_path}: {str(e)}")
                failed_files.append(audio_path)
                continue
        
        if failed_files:
            self.logger.warning(f"{len(failed_files)} files failed for {feature_type}")
        
        features_df = pd.DataFrame(features_list)
        
        # 캐시 저장
        if self.config['processing']['cache_features']:
            cache_path = os.path.join(self.config['output']['output_dir'], f"{feature_type}_features.csv")
            features_df.to_csv(cache_path, index=False)
            self.logger.info(f"Cached {feature_type} features to {cache_path}")
        
        return features_df
    
    def _get_audio_path(self, row: pd.Series) -> str:
        """오디오 파일 경로 추출"""
        if 'file_path' in row and pd.notna(row['file_path']):
            return row['file_path']
        elif 'path' in row and pd.notna(row['path']):
            return row['path']
        else:
            return os.path.join(self.config['data']['audio_base_path'], row['filename'])
    
    def _combine_features(self, feature_results: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        """특성들을 결합하여 최종 데이터셋 생성"""
        self.logger.info("Combining extracted features...")
        
        # Real features 결합
        real_features = []
        synthetic_features = []
        
        for key, df in feature_results.items():
            if key.startswith('real_'):
                real_features.append(df)
            elif key.startswith('synthetic_'):
                synthetic_features.append(df)
        
        # 특성 결합
        real_combined = self._merge_feature_dataframes(real_features)
        synthetic_combined = self._merge_feature_dataframes(synthetic_features)
        
        # 결합된 데이터 저장
        output_dir = self.config['output']['output_dir']
        real_combined.to_csv(os.path.join(output_dir, 'real_all_features.csv'), index=False)
        synthetic_combined.to_csv(os.path.join(output_dir, 'synthetic_all_features.csv'), index=False)
        
        self.logger.info(f"Combined real features: {real_combined.shape}")
        self.logger.info(f"Combined synthetic features: {synthetic_combined.shape}")
        
        return {
            'real_combined': real_combined,
            'synthetic_combined': synthetic_combined
        }
    
    def _merge_feature_dataframes(self, dataframes: List[pd.DataFrame]) -> pd.DataFrame:
        """여러 특성 DataFrame을 결합"""
        if not dataframes:
            return pd.DataFrame()
        
        combined = dataframes[0].copy()
        for df in dataframes[1:]:
            combined = pd.merge(combined, df, on=['file_id', 'emotion', 'speaker'], how='inner')
        
        return combined
    
    def load_cached_features(self) -> Dict[str, pd.DataFrame]:
        """캐시된 특성 로드"""
        output_dir = self.config['output']['output_dir']
        
        real_path = os.path.join(output_dir, 'real_all_features.csv')
        synthetic_path = os.path.join(output_dir, 'synthetic_all_features.csv')
        
        if os.path.exists(real_path) and os.path.exists(synthetic_path):
            self.logger.info("Loading cached features...")
            return {
                'real_combined': pd.read_csv(real_path),
                'synthetic_combined': pd.read_csv(synthetic_path)
            }
        else:
            raise FileNotFoundError("Cached features not found")
