import pandas as pd
import os
from typing import Tuple, Dict
from pathlib import Path

class DataLoader:
    """오디오 메타데이터 로딩 및 검증 클래스"""
    
    def __init__(self, config: Dict, logger):
        self.config = config
        self.logger = logger
        
    def load_metadata(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """메타데이터 로드 및 검증"""
        self.logger.info("Loading audio metadata...")
        
        # Real audio metadata
        real_path = self.config['data']['real_metadata_path']
        if not os.path.exists(real_path):
            raise FileNotFoundError(f"Real metadata file not found: {real_path}")
        real_metadata = pd.read_csv(real_path)
        self.logger.info(f"Loaded {len(real_metadata)} real audio files")
        
        # Synthetic audio metadata
        synthetic_path = self.config['data']['synthetic_metadata_path']
        if not os.path.exists(synthetic_path):
            raise FileNotFoundError(f"Synthetic metadata file not found: {synthetic_path}")
        synthetic_metadata = pd.read_csv(synthetic_path)
        self.logger.info(f"Loaded {len(synthetic_metadata)} synthetic audio files")
        
        # 감정 라벨 표준화
        real_metadata = self._standardize_emotions(real_metadata)
        synthetic_metadata = self._standardize_emotions(synthetic_metadata)
        
        return real_metadata, synthetic_metadata
    
    def _standardize_emotions(self, metadata: pd.DataFrame) -> pd.DataFrame:
        """감정 라벨 표준화"""
        emotion_mapping = {
            'angry': 'anger', 'ang': 'anger', 'a': 'anger',
            'happy': 'happiness', 'hap': 'happiness', 'h': 'happiness',
            'sad': 'sadness', 's': 'sadness',
            'neutral': 'neutral', 'neu': 'neutral', 'n': 'neutral',
            'fear': 'fear', 'f': 'fear',
            'disgust': 'disgust', 'd': 'disgust',
            'surprise': 'surprise', 'su': 'surprise'
        }
        
        if 'emotion' in metadata.columns:
            metadata = metadata.copy()
            metadata['emotion_std'] = metadata['emotion'].str.lower().map(emotion_mapping)
            metadata['emotion_std'] = metadata['emotion_std'].fillna(metadata['emotion'].str.lower())
            
        return metadata
    
    def validate_audio_files(self, metadata: pd.DataFrame) -> pd.DataFrame:
        """오디오 파일 존재 여부 검증"""
        valid_files = []
        missing_files = []
        
        for idx, row in metadata.iterrows():
            audio_path = self._get_audio_path(row)
            if os.path.exists(audio_path):
                valid_files.append(idx)
            else:
                missing_files.append(audio_path)
        
        if missing_files:
            self.logger.warning(f"Found {len(missing_files)} missing audio files")
            
        return metadata.loc[valid_files].reset_index(drop=True)
    
    def _get_audio_path(self, row: pd.Series) -> str:
        """행 데이터에서 오디오 파일 경로 추출"""
        if 'file_path' in row and pd.notna(row['file_path']):
            return row['file_path']
        elif 'path' in row and pd.notna(row['path']):
            return row['path']
        else:
            return os.path.join(self.config['data']['audio_base_path'], row['filename'])
